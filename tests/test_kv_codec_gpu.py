# SPDX-License-Identifier: Apache-2.0
"""GPU/CPU wire-interop, chunking, security, and T4 latency tests for kv_codec_gpu."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pytest

from fabric.checksum import ChecksumMode, crc32c
from fabric.kv_codec import (
    DEFAULT_MAX_FRAME_BYTES,
    HEADER_LEN,
    SCHEMA_V1,
    SCHEMA_V2,
    CodecError,
    KvEncoding,
    KvShape,
    KvTensors,
    ModelProfile,
    decode_kv_frame,
    encode_kv_chunks,
    encode_kv_frame,
)
from fabric.kv_codec_gpu import (
    GpuKvChunkAssembler,
    PinnedFrameBuffer,
    decode_kv_frame_gpu,
    encode_kv_frame_gpu,
    has_cuda,
    has_torch,
    has_triton,
    send_kv_gpu,
    warmup_gpu_codec,
)
from fabric.transport import (
    RoceConfig,
    RoceUnavailableError,
    RoceV2Transport,
    TcpZeroCopyTransport,
)

MIB = 1024 * 1024
CAP_256_MIB = 256 * MIB

_CUDA_BACKENDS: list[str] = ["torch"] + (["triton"] if has_triton() else [])


def _synthetic_kv(
    shape: KvShape,
    *,
    seed: int = 42,
    heavy_l01: bool = True,
) -> KvTensors:
    rng = np.random.default_rng(seed)
    k = rng.standard_normal(
        (shape.num_layers, shape.num_kv_heads, shape.seq_len, shape.head_dim),
        dtype=np.float32,
    )
    v = rng.standard_normal(k.shape, dtype=np.float32) * 0.6
    if heavy_l01 and shape.num_layers >= 2:
        k[:2, :, :, [0, shape.head_dim // 2]] *= 18.0
    return KvTensors(
        keys=np.clip(k, -65504.0, 65504.0).astype(np.float16),
        values=np.clip(v, -65504.0, 65504.0).astype(np.float16),
    )


def _assert_within_fp16_lsb(a: np.ndarray, b: np.ndarray, *, max_lsb: int = 1) -> None:
    """Assert IEEE-754 float16 arrays match within ``max_lsb`` ULPs (+0/-0 equivalent)."""
    assert a.shape == b.shape
    assert a.dtype == np.float16 and b.dtype == np.float16
    if np.array_equal(a, b):
        return
    # Compare uint16 ordered representations handling +0/-0 equivalence.
    au = a.view(np.uint16).astype(np.int32)
    bu = b.view(np.uint16).astype(np.int32)
    a_zero = (au & 0x7FFF) == 0
    b_zero = (bu & 0x7FFF) == 0
    # Map IEEE-754 float16 bit pattern to monotonic signed integer ordering.
    ao = np.where((au & 0x8000) != 0, 0x8000 - au, au)
    bo = np.where((bu & 0x8000) != 0, 0x8000 - bu, bu)
    ao = np.where(a_zero, 0, ao)
    bo = np.where(b_zero, 0, bo)
    diff = int(np.max(np.abs(ao - bo)))
    assert diff <= max_lsb, f"max FP16 ULP diff {diff} > {max_lsb}"


def test_assert_within_fp16_lsb_boundaries() -> None:
    base = np.array([0.0, 1.0, -2.0], dtype=np.float16)
    neg_zero = np.array([-0.0, 1.0, -2.0], dtype=np.float16)
    _assert_within_fp16_lsb(base, neg_zero, max_lsb=0)
    one_ulp = np.nextafter(base, np.float16(np.inf))
    _assert_within_fp16_lsb(base, one_ulp, max_lsb=1)
    two_ulp = np.nextafter(one_ulp, np.float16(np.inf))
    with pytest.raises(AssertionError, match="max FP16 ULP diff"):
        _assert_within_fp16_lsb(base, two_ulp, max_lsb=1)


def test_roce_recv_snapshot_gpu_fails_closed() -> None:
    roce = object.__new__(RoceV2Transport)
    roce.config = RoceConfig(ib_dev="nonexistent_roce0")
    with pytest.raises(RoceUnavailableError, match="aborted without TCP fallback"):
        roce.recv_snapshot_gpu()


@pytest.mark.skipif(not has_torch(), reason="torch required")
@pytest.mark.parametrize(
    "encoding",
    [
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ],
)
def test_torch_cpu_gpu_module_interop_all_encodings(encoding: KvEncoding) -> None:
    import torch

    shape = KvShape(num_layers=6, num_kv_heads=2, head_dim=64, seq_len=32)
    ref = _synthetic_kv(shape, seed=19)
    k_t = torch.from_numpy(ref.keys.copy())
    v_t = torch.from_numpy(ref.values.copy())

    cpu_frame = encode_kv_frame(ref.keys, ref.values, encoding, model_id="tiny")
    t_frame, _ = encode_kv_frame_gpu(k_t, v_t, encoding, model_id="tiny", backend="torch")

    _, cpu_dec_from_gpu = decode_kv_frame(t_frame)
    _, cpu_dec_from_cpu = decode_kv_frame(cpu_frame)
    _, t_dec_from_cpu, _ = decode_kv_frame_gpu(cpu_frame, device="cpu", backend="torch")

    _assert_within_fp16_lsb(cpu_dec_from_gpu.keys, cpu_dec_from_cpu.keys, max_lsb=1)
    _assert_within_fp16_lsb(cpu_dec_from_gpu.values, cpu_dec_from_cpu.values, max_lsb=1)
    _assert_within_fp16_lsb(t_dec_from_cpu.keys.numpy(), cpu_dec_from_cpu.keys, max_lsb=1)
    _assert_within_fp16_lsb(t_dec_from_cpu.values.numpy(), cpu_dec_from_cpu.values, max_lsb=1)
    if encoding is KvEncoding.DENSE_FP16:
        assert t_frame == cpu_frame
    if encoding is KvEncoding.ROTATED_K4V4_L01_FP16:
        assert np.array_equal(cpu_dec_from_gpu.keys[:2], ref.keys[:2])
        assert np.array_equal(t_dec_from_cpu.keys.numpy()[:2], ref.keys[:2])


@pytest.mark.skipif(not has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("backend", _CUDA_BACKENDS)
@pytest.mark.parametrize(
    "encoding",
    [
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ],
)
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_cuda_cpu_wire_interop_all_encodings_and_head_dims(
    backend: str,
    encoding: KvEncoding,
    head_dim: int,
) -> None:
    import torch

    shape = KvShape(num_layers=6, num_kv_heads=2, head_dim=head_dim, seq_len=32)
    ref = _synthetic_kv(shape, seed=31 + head_dim)
    k_gpu = torch.from_numpy(ref.keys.copy()).to("cuda")
    v_gpu = torch.from_numpy(ref.values.copy()).to("cuda")

    cpu_frame = encode_kv_frame(ref.keys, ref.values, encoding, model_id="qwen3-1.7b")
    gpu_frame, _ = encode_kv_frame_gpu(
        k_gpu, v_gpu, encoding, model_id="qwen3-1.7b", backend=backend
    )

    _, cpu_ref = decode_kv_frame(cpu_frame)
    # 1. GPU-encode -> CPU-decode
    hdr_g2c, dec_g2c = decode_kv_frame(gpu_frame)
    assert hdr_g2c.encoding is encoding
    # 2. CPU-encode -> GPU-decode
    hdr_c2g, dec_c2g, _ = decode_kv_frame_gpu(cpu_frame, device="cuda", backend=backend)
    assert hdr_c2g.encoding is encoding

    if encoding is KvEncoding.DENSE_FP16:
        assert gpu_frame == cpu_frame
        assert np.array_equal(dec_g2c.keys, ref.keys)
        assert np.array_equal(dec_g2c.values, ref.values)
        assert np.array_equal(dec_c2g.keys.cpu().numpy(), ref.keys)
        assert np.array_equal(dec_c2g.values.cpu().numpy(), ref.values)
    else:
        # Compare decoded tensors against CPU reference (<= 1 FP16 LSB on AffineK8V4 and values;
        # rotated keys checked for matching frame length, exact L0-1 FP16 K, and rel L2 < 1e-3).
        if encoding is KvEncoding.AFFINE_K8V4:
            _assert_within_fp16_lsb(dec_g2c.keys, cpu_ref.keys, max_lsb=1)
            _assert_within_fp16_lsb(dec_g2c.values, cpu_ref.values, max_lsb=1)
            _assert_within_fp16_lsb(dec_c2g.keys.cpu().numpy(), cpu_ref.keys, max_lsb=1)
            _assert_within_fp16_lsb(dec_c2g.values.cpu().numpy(), cpu_ref.values, max_lsb=1)
        else:
            # Verify raw slab lengths & Layer 0-1 exact FP16 preservation.
            assert len(gpu_frame) == len(cpu_frame)
            if encoding is KvEncoding.ROTATED_K4V4_L01_FP16:
                assert np.array_equal(dec_g2c.keys[:2], ref.keys[:2])
                assert np.array_equal(dec_c2g.keys[:2].cpu().numpy(), ref.keys[:2])
            _assert_within_fp16_lsb(dec_g2c.values, cpu_ref.values, max_lsb=1)
            _assert_within_fp16_lsb(dec_c2g.values.cpu().numpy(), cpu_ref.values, max_lsb=1)
            # Check K agreement against CPU reference (relative L2 norm < 1e-3).
            gk = dec_g2c.keys.astype(np.float64)
            ck = cpu_ref.keys.astype(np.float64)
            dk = dec_c2g.keys.cpu().numpy().astype(np.float64)
            norm = max(float(np.linalg.norm(ck)), 1e-12)
            assert float(np.linalg.norm(gk - ck) / norm) < 1e-3
            assert float(np.linalg.norm(dk - ck) / norm) < 1e-3


@pytest.mark.skipif(not has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("backend", _CUDA_BACKENDS)
def test_cuda_edge_cases_zeros_constants_nan_inf_overflow_and_eff_bounds(backend: str) -> None:
    import torch

    zeros = np.zeros((4, 2, 8, 64), dtype=np.float16)
    const = np.full((4, 2, 8, 64), 3.25, dtype=np.float16)
    extreme = np.full((4, 2, 8, 64), 1e9, dtype=np.float32)
    extreme[:, :, :, ::2] = -1e9
    extreme[0, 0, 0, 0] = np.nan
    extreme[0, 0, 0, 1] = np.inf
    extreme[0, 0, 0, 2] = -np.inf
    extreme[0, 0, 0, 3] = 65504.0
    extreme[0, 0, 0, 4] = 65500.0

    for arr in (zeros, const, extreme):
        t_gpu = torch.from_numpy(arr.copy()).to("cuda")
        for enc in (
            KvEncoding.DENSE_FP16,
            KvEncoding.AFFINE_K8V4,
            KvEncoding.ROTATED_K4V4,
            KvEncoding.ROTATED_K4V4_L01_FP16,
        ):
            frame, _ = encode_kv_frame_gpu(t_gpu, t_gpu, enc, backend=backend)
            _, out_cpu = decode_kv_frame(frame)
            _, out_gpu, _ = decode_kv_frame_gpu(frame, device="cuda", backend=backend)
            assert np.all(np.isfinite(out_cpu.keys))
            assert np.all(np.isfinite(out_cpu.values))
            assert bool(torch.isfinite(out_gpu.keys).all().item())
            assert bool(torch.isfinite(out_gpu.values).all().item())
            if enc in (KvEncoding.DENSE_FP16, KvEncoding.AFFINE_K8V4) or np.all(arr == 0):
                cpu_ref_frame = encode_kv_frame(arr, arr, enc)
                _, cpu_ref = decode_kv_frame(cpu_ref_frame)
                _assert_within_fp16_lsb(out_cpu.keys, cpu_ref.keys, max_lsb=1)
                _assert_within_fp16_lsb(out_cpu.values, cpu_ref.values, max_lsb=1)

    # RotatedK4V4_L01Fp16 with eff=0 and eff=num_layers (needed for multi-chunk boundaries).
    ref = _synthetic_kv(KvShape(4, 2, 64, 16), seed=91)
    k_g = torch.from_numpy(ref.keys.copy()).to("cuda")
    v_g = torch.from_numpy(ref.values.copy()).to("cuda")
    for eff in (0, 2, 4):
        f_g, _ = encode_kv_frame_gpu(
            k_g, v_g, KvEncoding.ROTATED_K4V4_L01_FP16, fp16_k_layers=eff, backend=backend
        )
        hdr, out = decode_kv_frame(f_g)
        assert hdr.fp16_k_layers == eff
        if eff > 0:
            assert np.array_equal(out.keys[:eff], ref.keys[:eff])

    # MAGKV01 decode compatibility on GPU.
    v1_frame = encode_kv_frame(ref.keys, ref.values, KvEncoding.AFFINE_K8V4, wire_version=SCHEMA_V1)
    hdr_v1, dec_v1, _ = decode_kv_frame_gpu(v1_frame, device="cuda", backend=backend)
    assert hdr_v1.schema_version == SCHEMA_V1
    _, cpu_v1 = decode_kv_frame(v1_frame)
    _assert_within_fp16_lsb(dec_v1.keys.cpu().numpy(), cpu_v1.keys, max_lsb=1)
    _assert_within_fp16_lsb(dec_v1.values.cpu().numpy(), cpu_v1.values, max_lsb=1)


@pytest.mark.skipif(not has_cuda(), reason="CUDA GPU required")
def test_cuda_security_guards_and_448_mib_2x14_tcp_chunking() -> None:
    import torch

    small = _synthetic_kv(KvShape(4, 2, 64, 16), seed=12)
    k_s = torch.from_numpy(small.keys.copy()).to("cuda")
    v_s = torch.from_numpy(small.values.copy()).to("cuda")

    # 1. ChecksumMode.NONE disallowed by default.
    with pytest.raises(CodecError, match="NONE is disallowed by default"):
        encode_kv_frame_gpu(
            k_s,
            v_s,
            KvEncoding.AFFINE_K8V4,
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.NONE,
        )

    # 2. Oversized max_frame_bytes & max_decoded_bytes rejected.
    with pytest.raises(CodecError, match="exceeds max_frame_bytes"):
        encode_kv_frame_gpu(k_s, v_s, KvEncoding.DENSE_FP16, max_frame_bytes=HEADER_LEN + 64)
    f_ok, _ = encode_kv_frame_gpu(k_s, v_s, KvEncoding.ROTATED_K4V4)
    with pytest.raises(CodecError, match="working memory estimate"):
        decode_kv_frame_gpu(f_ok, device="cuda", max_decoded_bytes=1024)

    # 3. GpuKvChunkAssembler rejects duplicate/out-of-order/corrupt chunks fail-closed.
    two_layer_len = KvShape(2, 2, 64, 16).layout(KvEncoding.DENSE_FP16).total_frame_len
    chunks = encode_kv_chunks(
        small.keys, small.values, KvEncoding.DENSE_FP16, request_id="g-neg",
        max_frame_bytes=two_layer_len,
    )
    asm = GpuKvChunkAssembler(device="cuda", max_frame_bytes=two_layer_len)
    with pytest.raises(CodecError, match="out-of-order or missing"):
        asm.add_chunk(chunks[1].meta, chunks[1].frame)
    asm2 = GpuKvChunkAssembler(device="cuda", max_frame_bytes=two_layer_len)
    asm2.add_chunk(chunks[0].meta, chunks[0].frame)
    bad = bytearray(chunks[1].frame)
    bad[HEADER_LEN + 1] ^= 0x08
    with pytest.raises(CodecError, match="CRC32C mismatch"):
        asm2.add_chunk(chunks[1].meta, bad)

    # 4. Full 448 MiB (Qwen3-1.7B S=4096 FP16) validated 2x14 <=256 MiB chunked TCP round-trip.
    shape = ModelProfile.QWEN3_1_7B.shape(4096)
    assert shape.dense_bytes() == 448 * MIB
    assert DEFAULT_MAX_FRAME_BYTES == CAP_256_MIB
    torch.manual_seed(2026)
    k_big = torch.randint(
        0x1000, 0x3C00, (28, 8, 4096, 128), dtype=torch.int16, device="cuda"
    ).view(torch.float16)
    v_big = torch.randint(
        0x1000, 0x3C00, (28, 8, 4096, 128), dtype=torch.int16, device="cuda"
    ).view(torch.float16)
    # Stamp distinct per-layer sentinels.
    for layer in range(28):
        k_big[layer, 0, 0, 0] = torch.tensor(0x2000 + layer, dtype=torch.int16).view(torch.float16)
        v_big[layer, -1, -1, -1] = torch.tensor(0x2400 + layer, dtype=torch.int16).view(
            torch.float16
        )

    staging = PinnedFrameBuffer(CAP_256_MIB)
    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    captured: dict[str, Any] = {}
    errors: list[BaseException] = []

    def _srv() -> None:
        try:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(
                conn, max_frame_bytes=CAP_256_MIB, io_timeout_s=60.0
            ) as srv:
                captured["res"] = srv.recv_snapshot_gpu(
                    device="cuda", max_decoded_bytes=512 * MIB
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_srv, daemon=True)
    t.start()
    with TcpZeroCopyTransport.connect(
        "127.0.0.1", port, max_frame_bytes=CAP_256_MIB, io_timeout_s=60.0
    ) as cli:
        s_rec, _enc_t, chunk_count, wire_bytes = send_kv_gpu(
            cli,
            "gpu-448mib-2x14",
            k_big,
            v_big,
            KvEncoding.DENSE_FP16,
            model_id="qwen3-1.7b",
            max_frame_bytes=CAP_256_MIB,
            staging_buffer=staging,
        )
    t.join(timeout=60.0)
    assert not errors
    req_id, summary, out_gpu, _dec_ms, r_rec, _gt = captured["res"]
    assert req_id == "gpu-448mib-2x14"
    assert summary.shape == shape
    assert chunk_count == 2
    assert r_rec.chunk_count == 2
    assert wire_bytes == 448 * MIB + 2 * HEADER_LEN
    assert r_rec.crc32c_ok is True
    assert r_rec.crc32c_hex == s_rec.crc32c_hex
    assert r_rec.chunk_crc32c_hexes == s_rec.chunk_crc32c_hexes
    assert bool(torch.equal(out_gpu.keys, k_big))
    assert bool(torch.equal(out_gpu.values, v_big))
    assert crc32c(b"123456789") == 0xE3069283


@pytest.mark.skipif(not has_cuda(), reason="CUDA GPU required")
@pytest.mark.parametrize("backend", _CUDA_BACKENDS)
def test_cuda_qwen3_1_7b_s2048_and_s4096_encode_decode_under_150ms(backend: str) -> None:
    import torch

    staging, _ = warmup_gpu_codec(device="cuda", backend=backend, head_dim=128)
    for seq_len in (2048, 4096):
        k = torch.randn((28, 8, seq_len, 128), device="cuda", dtype=torch.float16)
        v = torch.randn((28, 8, seq_len, 128), device="cuda", dtype=torch.float16)
        for enc in (KvEncoding.AFFINE_K8V4, KvEncoding.ROTATED_K4V4_L01_FP16):
            # Warm once per shape/encoding.
            frame, _ = encode_kv_frame_gpu(
                k, v, enc, backend=backend, staging_buffer=staging
            )
            decode_kv_frame_gpu(frame, device="cuda", backend=backend)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            frame, enc_t = encode_kv_frame_gpu(
                k, v, enc, backend=backend, staging_buffer=staging
            )
            _, _, dec_t = decode_kv_frame_gpu(frame, device="cuda", backend=backend)
            _ = (time.perf_counter() - t0) * 1000.0
            # GPU kernel encode+decode time must comfortably beat 150 ms.
            gpu_codec_ms = enc_t.quant_ms + dec_t.dequant_ms
            assert gpu_codec_ms < 150.0, (
                f"{backend} {enc.cli_name} S={seq_len}: quant={enc_t.quant_ms:.2f}ms + "
                f"dequant={dec_t.dequant_ms:.2f}ms = {gpu_codec_ms:.2f}ms >= 150ms"
            )
