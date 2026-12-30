# SPDX-License-Identifier: Apache-2.0
"""Tests for validated <=256 MiB multi-chunk MAGKV02 framing and fail-closed checks."""

from __future__ import annotations

import json
import os
import socket
import struct
import threading
from typing import Any

import numpy as np
import pytest

from fabric.checksum import ChecksumMode, crc32c, crc32c_backend, crc32c_parts
from fabric.kv_codec import (
    DEFAULT_MAX_FRAME_BYTES,
    HEADER_LEN,
    SCHEMA_V1,
    CodecError,
    KvChunk,
    KvChunkAssembler,
    KvChunkMeta,
    KvEncoding,
    KvShape,
    KvTensors,
    ModelProfile,
    encode_kv_chunks,
    encode_kv_frame,
    plan_kv_chunks,
    validate_chunk_meta,
)
from fabric.prefill_worker import MockQwen3Model, PrefillWorker
from fabric.transport import (
    _DEFAULT_MAX_FRAME_BYTES,
    _FABCHK_HDR,
    _FABCHK_HDR_NO_CRC,
    FABCHK_MAGIC,
    FABTCP_MAGIC,
    IntegrityError,
    RoceConfig,
    RoceUnavailableError,
    RoceV2Transport,
    TcpZeroCopyTransport,
    make_loopback_pair,
)

MIB = 1024 * 1024
CAP_256_MIB = 256 * MIB


def _small_kv(
    num_layers: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    seq_len: int = 32,
    *,
    seed: int = 101,
) -> KvTensors:
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((num_layers, num_kv_heads, seq_len, head_dim), dtype=np.float32)
    v = rng.standard_normal(k.shape, dtype=np.float32) * 0.5
    if num_layers >= 2:
        k[:2, :, :, [0, head_dim // 2]] *= 16.0
    return KvTensors(
        keys=np.clip(k, -65504.0, 65504.0).astype(np.float16),
        values=np.clip(v, -65504.0, 65504.0).astype(np.float16),
    )


@pytest.fixture(scope="module")
def qwen17_s4096_fp16() -> KvTensors:
    """Deterministic 448.0 MiB FP16 KV cache matching Qwen3-1.7B at S=4096."""
    shape = ModelProfile.QWEN3_1_7B.shape(4096)
    assert shape.dense_bytes() == 448 * MIB
    rng = np.random.default_rng(2026)
    # Build deterministic pseudo-random uint16 patterns directly for fast, low-overhead setup.
    k_u16 = rng.integers(0x1000, 0x3C00, size=(28, 8, 4096, 128), dtype=np.uint16)
    v_u16 = rng.integers(0x1000, 0x3C00, size=(28, 8, 4096, 128), dtype=np.uint16)
    # Stamp distinct per-layer sentinels so layer swap/overlap/reorder bugs cannot hide.
    for layer in range(28):
        k_u16[layer, 0, 0, 0] = np.uint16(0x2000 + layer)
        v_u16[layer, -1, -1, -1] = np.uint16(0x2400 + layer)
    return KvTensors(keys=k_u16.view(np.float16), values=v_u16.view(np.float16))


def test_default_max_frame_bytes_cap_preserved_at_256_mib() -> None:
    assert DEFAULT_MAX_FRAME_BYTES == CAP_256_MIB
    assert _DEFAULT_MAX_FRAME_BYTES == CAP_256_MIB


def test_plan_single_frame_untouched_under_256_mib_and_balanced_above() -> None:
    qwen17_2k = ModelProfile.QWEN3_1_7B.shape(2048)
    assert qwen17_2k.layout(KvEncoding.DENSE_FP16).total_frame_len == 224 * MIB + HEADER_LEN
    assert plan_kv_chunks(qwen17_2k, KvEncoding.DENSE_FP16) == [(0, 28, 0)]

    qwen17_4k = ModelProfile.QWEN3_1_7B.shape(4096)
    assert qwen17_4k.layout(KvEncoding.AFFINE_K8V4).total_frame_len < CAP_256_MIB
    assert plan_kv_chunks(qwen17_4k, KvEncoding.AFFINE_K8V4) == [(0, 28, 0)]
    assert qwen17_4k.layout(KvEncoding.ROTATED_K4V4_L01_FP16).total_frame_len < CAP_256_MIB
    assert plan_kv_chunks(qwen17_4k, KvEncoding.ROTATED_K4V4_L01_FP16) == [(0, 28, 2)]

    # Raw FP16 S=4096 (448 MiB) splits into balanced 2 x 14 layers = 224 MiB + 192 B each.
    assert qwen17_4k.layout(KvEncoding.DENSE_FP16).total_frame_len == 448 * MIB + HEADER_LEN
    assert plan_kv_chunks(qwen17_4k, KvEncoding.DENSE_FP16) == [(0, 14, 0), (14, 14, 0)]


def _is_ci_env() -> bool:
    return os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")


@pytest.mark.skipif(
    crc32c_backend() == "python" and not _is_ci_env(),
    reason=(
        "pure-Python CRC32C fallback is too slow for 448 MiB roundtrip; "
        "run `make crc32c` first"
    ),
)
def test_448_mib_fp16_roundtrip_bit_exact_loopback_and_tcp(
    qwen17_s4096_fp16: KvTensors,
) -> None:
    chunks = encode_kv_chunks(
        qwen17_s4096_fp16.keys,
        qwen17_s4096_fp16.values,
        KvEncoding.DENSE_FP16,
        request_id="qwen17-4k-fp16",
        model_id="qwen3-1.7b",
        max_frame_bytes=CAP_256_MIB,
    )
    assert len(chunks) == 2
    assert [(c.meta.layer_start, c.meta.layer_count) for c in chunks] == [(0, 14), (14, 14)]
    assert all(len(c.frame) == 224 * MIB + HEADER_LEN for c in chunks)
    assert all(len(c.frame) <= CAP_256_MIB for c in chunks)

    # 1. Loopback transport round-trip (strict 256 MiB cap).
    tx_lb, rx_lb = make_loopback_pair(max_frame_bytes=CAP_256_MIB)
    with tx_lb, rx_lb:
        send_rec = tx_lb.send_chunks(chunks)
        req_id, summary, decoded_lb, _dec_ms, recv_rec = rx_lb.recv_snapshot()
    assert req_id == "qwen17-4k-fp16"
    assert summary.shape == ModelProfile.QWEN3_1_7B.shape(4096)
    assert send_rec.chunk_count == 2
    assert recv_rec.chunk_count == 2
    assert recv_rec.crc32c_ok is True
    assert recv_rec.crc32c_hex == send_rec.crc32c_hex
    assert recv_rec.chunk_crc32c_hexes == send_rec.chunk_crc32c_hexes
    assert recv_rec.wire_bytes == 448 * MIB + 2 * HEADER_LEN
    assert np.array_equal(decoded_lb.keys, qwen17_s4096_fp16.keys)
    assert np.array_equal(decoded_lb.values, qwen17_s4096_fp16.values)
    del decoded_lb

    # 2. TCP transport round-trip (strict 256 MiB cap).
    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    captured: dict[str, Any] = {}
    errors: list[BaseException] = []

    def _server() -> None:
        try:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(
                conn,
                max_frame_bytes=CAP_256_MIB,
                io_timeout_s=30.0,
            ) as srv:
                captured["res"] = srv.recv_snapshot()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_server, daemon=True)
    t.start()
    with TcpZeroCopyTransport.connect(
        "127.0.0.1",
        port,
        max_frame_bytes=CAP_256_MIB,
        io_timeout_s=30.0,
    ) as cli:
        tcp_send_rec = cli.send_chunks(chunks)
    t.join(timeout=60.0)
    assert not errors
    tcp_req_id, tcp_summary, decoded_tcp, _tcp_dec_ms, tcp_recv_rec = captured["res"]
    assert tcp_req_id == "qwen17-4k-fp16"
    assert tcp_summary.shape == ModelProfile.QWEN3_1_7B.shape(4096)
    assert tcp_send_rec.chunk_count == 2
    assert tcp_recv_rec.chunk_count == 2
    assert tcp_recv_rec.crc32c_ok is True
    assert tcp_recv_rec.crc32c_hex == tcp_send_rec.crc32c_hex
    assert tcp_recv_rec.chunk_crc32c_hexes == tcp_send_rec.chunk_crc32c_hexes
    assert np.array_equal(decoded_tcp.keys, qwen17_s4096_fp16.keys)
    assert np.array_equal(decoded_tcp.values, qwen17_s4096_fp16.values)


def test_single_frame_tcp_magic_preserved_for_payloads_within_cap() -> None:
    shape = ModelProfile.TINY.shape(16)
    model = MockQwen3Model(shape)
    kv, _ = model.prefill(list(range(16)))
    s_srv, s_cli = socket.socketpair()
    try:
        with TcpZeroCopyTransport(s_cli, max_frame_bytes=CAP_256_MIB) as cli:
            def _ack_once() -> None:
                with TcpZeroCopyTransport(s_srv, max_frame_bytes=CAP_256_MIB) as srv:
                    # Peek magic via raw MSG_PEEK before recv_frame consumes it.
                    magic = s_srv.recv(8, socket.MSG_PEEK)
                    assert magic == FABTCP_MAGIC
                    srv.recv_frame()

            t = threading.Thread(target=_ack_once, daemon=True)
            t.start()
            worker = PrefillWorker(cli, model_id="tiny", encoding=KvEncoding.AFFINE_K8V4)
            p_res = worker.export_and_send("single-ok", kv)
            t.join(timeout=5.0)
            assert p_res.chunk_count == 1
            assert p_res.receipt.chunk_count == 1
    finally:
        s_srv.close()


def test_rotated_k4v4_l01_chunking_preserves_exact_global_layers_01() -> None:
    ref = _small_kv(num_layers=6, num_kv_heads=2, head_dim=64, seq_len=32, seed=55)
    # Force multi-chunk split where layer 0/1 FP16 K sit in the first chunk(s) only.
    per_layer_k_fp16 = KvShape(1, 2, 64, 32).layout(
        KvEncoding.ROTATED_K4V4_L01_FP16, fp16_k_layers=1
    ).total_frame_len
    chunks = encode_kv_chunks(
        ref.keys,
        ref.values,
        KvEncoding.ROTATED_K4V4_L01_FP16,
        request_id="l01-chunked",
        fp16_k_layers=2,
        max_frame_bytes=per_layer_k_fp16 + 4096,
    )
    assert len(chunks) >= 3
    assert chunks[0].meta.global_fp16_k_layers == 2
    assert sum(c.meta.layer_count for c in chunks) == 6
    assert all(len(c.frame) <= per_layer_k_fp16 + 4096 for c in chunks)

    asm = KvChunkAssembler(max_frame_bytes=per_layer_k_fp16 + 4096)
    for chunk in chunks:
        asm.add_chunk(chunk.meta, chunk.frame)
    summary, out = asm.finalize()
    assert summary.fp16_k_layers == 2
    assert np.array_equal(out.keys[:2], ref.keys[:2])
    assert not np.array_equal(out.keys[2:], ref.keys[2:])


def test_chunk_assembler_negative_controls_fail_closed() -> None:
    ref = _small_kv(num_layers=6, num_kv_heads=2, head_dim=64, seq_len=32, seed=77)
    # Choose cap so exactly 3 chunks of 2 layers each are emitted.
    two_layer_len = KvShape(2, 2, 64, 32).layout(KvEncoding.DENSE_FP16).total_frame_len
    chunks = encode_kv_chunks(
        ref.keys,
        ref.values,
        KvEncoding.DENSE_FP16,
        request_id="neg-req",
        max_frame_bytes=two_layer_len,
    )
    assert len(chunks) == 3

    # 1. Out-of-order (chunk 1 before chunk 0).
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    with pytest.raises(CodecError, match="out-of-order or missing"):
        asm.add_chunk(chunks[1].meta, chunks[1].frame)

    # 2. Duplicate chunk 0.
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    with pytest.raises(CodecError, match="duplicate or regressed"):
        asm.add_chunk(chunks[0].meta, chunks[0].frame)

    # 3. Missing middle chunk (0 then 2).
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    with pytest.raises(CodecError, match="out-of-order or missing"):
        asm.add_chunk(chunks[2].meta, chunks[2].frame)

    # 4. Missing trailing chunk (finalize after 2 of 3).
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    asm.add_chunk(chunks[1].meta, chunks[1].frame)
    with pytest.raises(CodecError, match="incomplete chunk stream"):
        asm.finalize()

    # 5. Overlapping layers (chunk 1 claiming layer_start=1 instead of 2).
    overlap_meta = KvChunkMeta(**{**chunks[1].meta.__dict__, "layer_start": 1})
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    with pytest.raises(CodecError, match="non-contiguous or overlapping"):
        asm.add_chunk(overlap_meta, chunks[1].frame)

    # 6. Layer gap (chunk 1 claiming layer_start=3 instead of 2).
    gap_meta = KvChunkMeta(**{**chunks[1].meta.__dict__, "layer_start": 3})
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    with pytest.raises(CodecError, match="non-contiguous or overlapping"):
        asm.add_chunk(gap_meta, chunks[1].frame)

    # 7. Tampered chunk payload (1-bit flip).
    tampered = bytearray(chunks[1].frame)
    tampered[HEADER_LEN + 10] ^= 0x04
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    with pytest.raises(CodecError, match="CRC32C mismatch"):
        asm.add_chunk(chunks[1].meta, tampered)

    # 8. Mismatched request_id.
    bad_req_meta = KvChunkMeta(**{**chunks[1].meta.__dict__, "request_id": "other-req"})
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    with pytest.raises(CodecError, match="request_id mismatch"):
        asm.add_chunk(bad_req_meta, chunks[1].frame)

    # 9. Mismatched chunk_count.
    bad_cnt_meta = KvChunkMeta(**{**chunks[1].meta.__dict__, "chunk_count": 4})
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    asm.add_chunk(chunks[0].meta, chunks[0].frame)
    with pytest.raises(CodecError, match="inconsistent with chunk 0"):
        asm.add_chunk(bad_cnt_meta, chunks[1].frame)

    # 10. Reject MAGKV01 chunk frames.
    with pytest.raises(CodecError, match="requires MAGKV02"):
        encode_kv_chunks(
            ref.keys,
            ref.values,
            KvEncoding.DENSE_FP16,
            request_id="v1-bad",
            wire_version=SCHEMA_V1,
        )
    v1_frame = encode_kv_frame(ref.keys[:2], ref.values[:2], KvEncoding.DENSE_FP16, wire_version=1)
    v1_meta = KvChunkMeta(**{**chunks[0].meta.__dict__, "crc32c": crc32c(v1_frame)})
    asm = KvChunkAssembler(max_frame_bytes=two_layer_len)
    with pytest.raises(CodecError, match="must use MAGKV02"):
        asm.add_chunk(v1_meta, v1_frame)

    # 11. Single layer larger than max_frame_bytes cannot be encoded.
    one_layer_len = KvShape(1, 2, 64, 32).layout(KvEncoding.DENSE_FP16).total_frame_len
    with pytest.raises(CodecError, match="exceeds max_frame_bytes"):
        encode_kv_chunks(
            ref.keys,
            ref.values,
            KvEncoding.DENSE_FP16,
            request_id="too-big-layer",
            max_frame_bytes=one_layer_len - 64,
        )

    # 12. validate_chunk_meta and assembler reject > max_frame_bytes chunk.
    with pytest.raises(CodecError, match="exceeds max_frame_bytes"):
        validate_chunk_meta(chunks[0].meta, max_frame_bytes=two_layer_len - 64)

    # 13. max_decoded_bytes enforced before allocating full decoded snapshot.
    asm_small = KvChunkAssembler(max_frame_bytes=two_layer_len, max_decoded_bytes=1024)
    with pytest.raises(CodecError, match="max_decoded_bytes"):
        asm_small.add_chunk(chunks[0].meta, chunks[0].frame)


def test_loopback_and_tcp_chunk_negative_controls_and_hmac() -> None:
    ref = _small_kv(num_layers=4, num_kv_heads=2, head_dim=64, seq_len=32, seed=88)
    two_layer_len = KvShape(2, 2, 64, 32).layout(KvEncoding.DENSE_FP16).total_frame_len
    chunks = encode_kv_chunks(
        ref.keys,
        ref.values,
        KvEncoding.DENSE_FP16,
        request_id="wire-neg",
        max_frame_bytes=two_layer_len,
    )
    assert len(chunks) == 2

    # 1. Loopback corruption rejected.
    def _flip(buf: bytearray) -> None:
        buf[-5] ^= 0x20

    tx_bad, rx_bad = make_loopback_pair(max_frame_bytes=two_layer_len, corrupt_fn=_flip)
    with tx_bad, rx_bad:
        tx_bad.send_chunks(chunks)
        with pytest.raises(IntegrityError, match="CRC32C mismatch"):
            rx_bad.recv_snapshot()

    # 2. Loopback out-of-order rejected.
    tx_ooo, rx_ooo = make_loopback_pair(max_frame_bytes=two_layer_len)
    with tx_ooo, rx_ooo:
        tx_ooo.send_chunk(chunks[1])
        tx_ooo.send_chunk(chunks[0])
        with pytest.raises(IntegrityError, match="out-of-order or missing"):
            rx_ooo.recv_snapshot()

    # 3. TCP oversized chunk (>256 MiB) rejected BEFORE payload allocation.
    s_srv, s_cli = socket.socketpair()
    try:
        with TcpZeroCopyTransport(s_srv, max_frame_bytes=CAP_256_MIB, io_timeout_s=1.0) as srv:
            oversized = CAP_256_MIB + 64
            req = b"oversized-chunk"
            hdr_no_crc = _FABCHK_HDR_NO_CRC.pack(
                FABCHK_MAGIC, oversized, len(req), 0, 0, 1, 0, 1, 1, 0
            )
            hcrc = crc32c_parts((hdr_no_crc, req))
            hdr = _FABCHK_HDR.pack(
                FABCHK_MAGIC, oversized, len(req), 0, 0, 1, 0, 1, 1, 0, hcrc
            )
            s_cli.sendall(hdr + req)
            with pytest.raises(IntegrityError, match="invalid chunk frame length"):
                srv.recv_snapshot()
    finally:
        s_cli.close()

    # 4. TCP tampered chunk header CRC32C rejected.
    s_srv2, s_cli2 = socket.socketpair()
    try:
        with TcpZeroCopyTransport(s_srv2, max_frame_bytes=two_layer_len, io_timeout_s=1.0) as srv2:
            req = b"bad-hcrc"
            hdr = _FABCHK_HDR.pack(
                FABCHK_MAGIC, two_layer_len, len(req), 0, 0, 2, 0, 2, 4, 0, 0xDEADBEEF
            )
            s_cli2.sendall(hdr + req)
            with pytest.raises(IntegrityError, match="header CRC32C mismatch"):
                srv2.recv_snapshot()
    finally:
        s_cli2.close()

    # 5. TCP out-of-order / duplicate / tampered chunk receives FAIL receipt.
    def _send_and_expect_fail(bad_chunks: list[KvChunk], match: str) -> None:
        listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
        srv_err: list[BaseException] = []

        def _srv() -> None:
            try:
                conn, _ = listener.accept()
                with TcpZeroCopyTransport(
                    conn, max_frame_bytes=two_layer_len, io_timeout_s=2.0
                ) as tr:
                    tr.recv_snapshot()
            except BaseException as exc:
                srv_err.append(exc)
            finally:
                listener.close()

        t = threading.Thread(target=_srv, daemon=True)
        t.start()
        with (
            TcpZeroCopyTransport.connect(
                "127.0.0.1", port, max_frame_bytes=two_layer_len, io_timeout_s=2.0
            ) as cli,
            pytest.raises(IntegrityError, match=match),
        ):
            cli.send_chunks(bad_chunks)
        t.join(timeout=5.0)
        assert srv_err and isinstance(srv_err[0], IntegrityError)

    _send_and_expect_fail([chunks[1], chunks[0]], "out-of-order or missing")
    _send_and_expect_fail([chunks[0], chunks[0]], "duplicate or regressed")

    bad_payload = bytearray(chunks[1].frame)
    bad_payload[HEADER_LEN + 3] ^= 0x10
    bad_chunk_1 = KvChunk(meta=chunks[1].meta, frame=bytes(bad_payload))
    _send_and_expect_fail([chunks[0], bad_chunk_1], "CRC32C mismatch")

    # 6. TCP chunk HMAC authentication (FABCHK1H) positive + wrong-key negative control.
    good_key = os.urandom(32)
    bad_key = os.urandom(32)
    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    got: dict[str, Any] = {}
    errs: list[BaseException] = []

    def _hmac_srv() -> None:
        try:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(
                conn,
                max_frame_bytes=two_layer_len,
                auth_key=good_key,
                io_timeout_s=2.0,
            ) as tr:
                got["res"] = tr.recv_snapshot(async_digest="sha256")
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_hmac_srv, daemon=True)
    t.start()
    with TcpZeroCopyTransport.connect(
        "127.0.0.1", port, max_frame_bytes=two_layer_len, auth_key=good_key, io_timeout_s=2.0
    ) as cli:
        srec = cli.send_chunks(chunks, async_digest="sha256")
    t.join(timeout=5.0)
    assert not errs
    assert got["res"][4].async_digest_hex == srec.async_digest_hex
    assert np.array_equal(got["res"][2].keys, ref.keys)

    listener2, port2 = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    bad_srv_err: list[BaseException] = []

    def _hmac_bad_srv() -> None:
        try:
            conn, _ = listener2.accept()
            with TcpZeroCopyTransport(
                conn,
                max_frame_bytes=two_layer_len,
                auth_key=good_key,
                io_timeout_s=2.0,
            ) as tr:
                tr.recv_snapshot()
        except BaseException as exc:
            bad_srv_err.append(exc)
        finally:
            listener2.close()

    t2 = threading.Thread(target=_hmac_bad_srv, daemon=True)
    t2.start()
    with (
        TcpZeroCopyTransport.connect(
            "127.0.0.1", port2, max_frame_bytes=two_layer_len, auth_key=bad_key, io_timeout_s=2.0
        ) as cli2,
        pytest.raises(IntegrityError, match="HMAC authentication failed"),
    ):
        cli2.send_chunks(chunks)
    t2.join(timeout=5.0)
    assert bad_srv_err and isinstance(bad_srv_err[0], IntegrityError)

    # 7. Check receipt FAIL payload JSON on direct socket corruption.
    s_raw_srv, s_raw_cli = socket.socketpair()
    err_holder: list[BaseException] = []

    def _raw_srv() -> None:
        try:
            with TcpZeroCopyTransport(
                s_raw_srv, max_frame_bytes=two_layer_len, io_timeout_s=1.0
            ) as tr:
                tr.recv_snapshot()
        except BaseException as exc:
            err_holder.append(exc)

    t3 = threading.Thread(target=_raw_srv, daemon=True)
    t3.start()
    try:
        req = chunks[0].meta.request_id.encode("utf-8")
        c0 = chunks[0]
        hdr_no_crc = _FABCHK_HDR_NO_CRC.pack(
            FABCHK_MAGIC, len(c0.frame), len(req), c0.meta.crc32c, 0, 2, 0, 2, 4, 0
        )
        hcrc = crc32c_parts((hdr_no_crc, req))
        hdr = _FABCHK_HDR.pack(
            FABCHK_MAGIC, len(c0.frame), len(req), c0.meta.crc32c, 0, 2, 0, 2, 4, 0, hcrc
        )
        bad = bytearray(c0.frame)
        bad[HEADER_LEN + 1] ^= 0x01
        s_raw_cli.sendall(hdr + req + bad)
        rlen = struct.unpack(">I", s_raw_cli.recv(4))[0]
        rec_obj = json.loads(s_raw_cli.recv(rlen).decode("utf-8"))
        assert rec_obj["status"] == "FAIL"
    finally:
        t3.join(timeout=5.0)
        s_raw_cli.close()
    assert err_holder and isinstance(err_holder[0], IntegrityError)

    # 8. RoceV2Transport chunk methods fail closed without silent TCP fallback.
    roce = object.__new__(RoceV2Transport)
    roce.config = RoceConfig(ib_dev="nonexistent_roce0")
    with pytest.raises(RoceUnavailableError, match="aborted without TCP fallback"):
        roce.send_chunk(chunks[0])
    with pytest.raises(RoceUnavailableError, match="aborted without TCP fallback"):
        roce.send_chunks(chunks)
    with pytest.raises(RoceUnavailableError, match="aborted without TCP fallback"):
        roce.recv_snapshot()


def test_chunk_checksum_mode_none_still_disallowed_by_default() -> None:
    ref = _small_kv(num_layers=4, num_kv_heads=2, head_dim=64, seq_len=16, seed=9)
    with pytest.raises(CodecError, match="NONE is disallowed by default"):
        encode_kv_chunks(
            ref.keys,
            ref.values,
            KvEncoding.DENSE_FP16,
            request_id="no-crc",
            checksum_mode=ChecksumMode.NONE,
        )
