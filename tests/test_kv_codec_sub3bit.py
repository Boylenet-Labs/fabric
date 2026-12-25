# SPDX-License-Identifier: Apache-2.0
"""Tests for the sub-3-bit Unbiased-IP ``MAGKV02\\0`` encodings (ids 4, 5, 6)."""

from __future__ import annotations

import hashlib
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from fabric.checksum import ChecksumMode, crc32c_parts
from fabric.decode_worker import run_disaggregated_loopback
from fabric.kv_codec import (
    HEADER_LEN,
    LLOYD_MAX_2BIT_N01,
    LLOYD_MAX_3BIT_N01,
    MAGIC_V1,
    SCHEMA_V1,
    SCHEMA_V2,
    CodecError,
    KvChunkAssembler,
    KvEncoding,
    KvShape,
    KvTensors,
    ModelProfile,
    _center_keys,
    _lloyd_max_rotated_dequantize,
    _lloyd_max_rotated_quantize,
    _pack_sub3bit_codes,
    _unpack_sub3bit_codes,
    decode_kv_frame,
    decode_slabs,
    decode_view,
    encode_kv_chunks,
    encode_kv_frame,
    encode_slabs,
    pack_frame_from_slabs,
    parse_header,
    plan_kv_chunks,
)
from fabric.kv_codec_gpu import (
    GpuKvChunkAssembler,
    decode_kv_frame_gpu,
    decode_slabs_gpu,
    encode_kv_frame_gpu,
    has_torch,
)
from fabric.observatory_emitter import _ALLOWED_ENCODINGS
from fabric.transport import make_loopback_pair

SUB3 = (
    KvEncoding.ROTATED_UNBIASED_K3V2,
    KvEncoding.ROTATED_UNBIASED_K2V3,
    KvEncoding.ROTATED_UNBIASED_K2V2,
)
BYTES_PER_KV_D128 = {SUB3[0]: 84, SUB3[1]: 84, SUB3[2]: 68}
REPO_ROOT = Path(__file__).resolve().parent.parent


def _kv(shape: KvShape, *, seed: int = 5) -> KvTensors:
    rng = np.random.default_rng(seed)
    dims = (shape.num_layers, shape.num_kv_heads, shape.seq_len, shape.head_dim)
    return KvTensors(
        keys=rng.standard_normal(dims).astype(np.float16),
        values=(rng.standard_normal(dims) * 0.6).astype(np.float16),
    )


def _reseal_crc(frame: bytearray) -> bytearray:
    """Recompute the v2 CRC so tampered fields reach the checks behind it."""
    mv = memoryview(frame)
    crc = crc32c_parts((mv[:128], mv[160:HEADER_LEN], mv[HEADER_LEN:]))
    struct.pack_into("<I", frame, 128, crc)
    return frame


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    z = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def _attention_stats(
    queries: NDArray[np.float64],
    ref_keys: NDArray[np.float64],
    approx_keys: NDArray[np.float64],
) -> tuple[float, float, float]:
    """Return ``(mean cosine, mean KL, logit RMSE after removing the softmax constant)``."""
    scale = np.sqrt(ref_keys.shape[-1])
    ref_logits = queries @ ref_keys.T / scale
    got_logits = queries @ approx_keys.T / scale
    p, q = _softmax(ref_logits), _softmax(got_logits)
    cos = np.sum(p * q, axis=-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1))
    kl = np.sum(p * (np.log(p + 1e-300) - np.log(q + 1e-300)), axis=-1)
    diff = got_logits - ref_logits
    diff -= diff.mean(axis=-1, keepdims=True)
    return float(cos.mean()), float(kl.mean()), float(np.sqrt(np.mean(diff**2)))


@pytest.mark.parametrize("enc", SUB3)
def test_exact_wire_sizes_and_shrink(enc: KvEncoding) -> None:
    shape = KvShape(num_layers=2, num_kv_heads=3, head_dim=128, seq_len=17)
    vecs = 2 * 3 * 17
    mu_k_bytes = 2 * 3 * 128 * 2
    key_len, value_len, meta_len, eff = shape.slab_sizes(enc)
    # Exact metadata = per-vector FP16 K/V scales (4 B/vec) + per-(layer, kv_head) FP16 mu_k.
    assert meta_len == vecs * 4 + mu_k_bytes
    assert key_len + value_len + vecs * 4 == vecs * BYTES_PER_KV_D128[enc]
    assert key_len + value_len + meta_len == vecs * BYTES_PER_KV_D128[enc] + mu_k_bytes
    assert eff == 0

    # Asymptotic per-token-head payload is 84 / 84 / 68 B/kv; mu_k adds 2*D = 256 B/(L,H)
    # (0.125 B/kv at S=2048, ~0.0005 B/kv at S=512K).
    for seq_len, max_overhead in ((2048, 0.125), (512 * 1024, 0.0005)):
        long_shape = KvShape(num_layers=2, num_kv_heads=8, head_dim=128, seq_len=seq_len)
        lk, lv, lm, _ = long_shape.slab_sizes(enc)
        long_vecs = long_shape.num_layers * long_shape.num_kv_heads * seq_len
        b_per_kv = (lk + lv + lm) / long_vecs
        assert b_per_kv == pytest.approx(BYTES_PER_KV_D128[enc] + 256.0 / seq_len)
        assert b_per_kv - BYTES_PER_KV_D128[enc] <= max_overhead
        shrink = long_shape.dense_bytes() / (lk + lv + lm)
        assert shrink > (7.5 if enc is KvEncoding.ROTATED_UNBIASED_K2V2 else 6.0)

    ref = _kv(shape)
    frame = encode_kv_frame(ref.keys, ref.values, enc)
    assert len(frame) == shape.layout(enc).total_frame_len
    hdr = parse_header(frame)
    assert (hdr.key_len, hdr.value_len, hdr.meta_len) == (key_len, value_len, meta_len)
    assert hdr.group_size == 128
    assert hdr.schema_version == SCHEMA_V2


def test_wire_ids_names_and_parse_aliases() -> None:
    assert [int(e) for e in SUB3] == [4, 5, 6]
    assert [e.cli_name for e in SUB3] == ["k3v2", "k2v3", "k2v2"]
    for enc in SUB3:
        assert KvEncoding.parse(enc.cli_name) is enc
        assert KvEncoding.parse(f"Rotated-Unbiased-{enc.cli_name}") is enc
        assert enc.identity.startswith("rotated_unbiased_")
        assert enc.requires_schema_v2
        assert enc.cli_name in _ALLOWED_ENCODINGS


def test_bit_packing_layout_is_exact() -> None:
    codes = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.uint8)
    # Low two bits LSB-first (0,1,2,3 | 0,1,2,3), then the MSB plane (elements 4..7 set).
    assert _pack_sub3bit_codes(codes, 3) == bytes([0xE4, 0xE4, 0xF0])
    assert _pack_sub3bit_codes(codes & 3, 2) == bytes([0xE4, 0xE4])
    rng = np.random.default_rng(1)
    for head_dim in (8, 16, 128, 512):
        for bits in (2, 3):
            ref = rng.integers(0, 2**bits, size=(7, head_dim), dtype=np.uint8)
            packed = _pack_sub3bit_codes(ref, bits)
            assert len(packed) == 7 * head_dim * bits // 8
            assert np.array_equal(_unpack_sub3bit_codes(packed, 7, head_dim, bits), ref)


def test_lloyd_max_centroids_are_symmetric_fixed_points() -> None:
    samples = np.random.default_rng(2).standard_normal(1_000_000)
    for centroids, mse in ((LLOYD_MAX_2BIT_N01, 0.117482), (LLOYD_MAX_3BIT_N01, 0.034548)):
        assert np.array_equal(centroids, -centroids[::-1])
        codes = np.searchsorted((centroids[:-1] + centroids[1:]) * 0.5, samples)
        cell_means = np.array([samples[codes == i].mean() for i in range(centroids.size)])
        np.testing.assert_allclose(cell_means, centroids, atol=1e-2)
        assert np.mean((samples - centroids[codes]) ** 2) == pytest.approx(mse, rel=1e-2)


@pytest.mark.parametrize("enc", SUB3)
@pytest.mark.parametrize("head_dim", [8, 64, 512])
def test_roundtrip_crc_and_quality(enc: KvEncoding, head_dim: int) -> None:
    ref = _kv(KvShape(num_layers=2, num_kv_heads=2, head_dim=head_dim, seq_len=64))
    # Add a distinct non-zero per-(layer, head) offset to confirm original frame restoration.
    offset = np.array([[[[12.0]], [[-7.5]]], [[[-18.0]], [[9.25]]]], dtype=np.float16)
    biased_keys = (ref.keys + offset).astype(np.float16)
    frame = encode_kv_frame(biased_keys, ref.values, enc)
    hdr, got = decode_kv_frame(frame)
    assert hdr.encoding is enc
    assert got.keys.shape == biased_keys.shape and got.keys.dtype == np.float16
    for want, have in (
        (biased_keys.astype(np.float64), got.keys),
        (ref.values.astype(np.float64), got.values),
    ):
        have64 = have.astype(np.float64)
        cos = np.sum(want * have64) / (np.linalg.norm(want) * np.linalg.norm(have64))
        assert cos > (0.80 if head_dim == 8 else 0.90)
    # Centered residuals also preserve high cosine similarity (mean restoration did not mask error).
    want_c = biased_keys.astype(np.float64) - biased_keys.astype(np.float64).mean(
        axis=2, keepdims=True
    )
    have_c = got.keys.astype(np.float64) - got.keys.astype(np.float64).mean(axis=2, keepdims=True)
    cos_c = np.sum(want_c * have_c) / (np.linalg.norm(want_c) * np.linalg.norm(have_c))
    assert cos_c > (0.80 if head_dim == 8 else 0.90)
    assert encode_kv_frame(biased_keys, ref.values, enc) == frame


@pytest.mark.parametrize("enc", SUB3)
def test_sha256_async_digest_roundtrip(enc: KvEncoding) -> None:
    ref = _kv(KvShape(num_layers=2, num_kv_heads=2, head_dim=32, seq_len=8))
    frame = encode_kv_frame(
        ref.keys, ref.values, enc, checksum_mode=ChecksumMode.CRC32C_ASYNC_SHA256
    )
    decode_view(frame, expected_digest_hex=hashlib.sha256(frame).hexdigest())
    with pytest.raises(CodecError, match="digest mismatch"):
        decode_view(frame, expected_digest_hex="0" * 64)


@pytest.mark.parametrize("enc", SUB3)
def test_chunked_roundtrip_matches_single_frame(enc: KvEncoding) -> None:
    shape = KvShape(num_layers=6, num_kv_heads=2, head_dim=64, seq_len=32)
    ref = _kv(shape)
    cap = KvShape(2, 2, 64, 32).layout(enc).total_frame_len
    assert len(plan_kv_chunks(shape, enc, max_frame_bytes=cap)) == 3
    chunks = encode_kv_chunks(ref.keys, ref.values, enc, request_id="r", max_frame_bytes=cap)
    assembler = KvChunkAssembler(max_frame_bytes=cap)
    for chunk in chunks:
        assembler.add_chunk(chunk.meta, chunk.frame)
    hdr, got = assembler.finalize()
    _, whole = decode_kv_frame(encode_kv_frame(ref.keys, ref.values, enc))
    assert hdr.encoding is enc
    assert np.array_equal(got.keys, whole.keys)
    assert np.array_equal(got.values, whole.values)


@pytest.mark.parametrize("enc", SUB3)
def test_loopback_transport_carries_new_encodings(enc: KvEncoding) -> None:
    ref = _kv(KvShape(num_layers=2, num_kv_heads=2, head_dim=32, seq_len=8))
    tx, rx = make_loopback_pair()
    tx.send_frame("req", encode_kv_frame(ref.keys, ref.values, enc))
    _, hdr, tensors, _, receipt = rx.recv_snapshot()
    assert hdr.encoding is enc and receipt.crc32c_ok
    assert tensors.keys.shape == ref.keys.shape


@pytest.mark.parametrize("enc", SUB3)
def test_disaggregated_loopback_generation_supports_sub3bit(enc: KvEncoding) -> None:
    p_res, d_res = run_disaggregated_loopback(
        profile=ModelProfile.TINY,
        seq_len=32,
        encoding=enc,
        wire_version=SCHEMA_V2,
        max_new_tokens=6,
    )
    assert p_res.encoding == enc.cli_name
    assert d_res.encoding == enc.cli_name
    assert d_res.crc32c_ok
    assert len(d_res.tokens_generated) == 6


@pytest.mark.parametrize("enc", SUB3)
def test_bench_runner_accepts_sub3bit_encoding(enc: KvEncoding) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO_ROOT / "scripts" / "run_live_dual_t4_fabric_bench.py"),
            "--dry-run",
            "--encoding",
            enc.cli_name,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_softmax_is_invariant_to_key_mean_centering() -> None:
    rng = np.random.default_rng(3)
    bias = rng.standard_normal(128)
    bias *= 250.0 / np.linalg.norm(bias)
    keys = rng.standard_normal((200, 128)) + bias
    queries = rng.standard_normal((32, 128)) * 2.0
    mu = keys.mean(axis=0)
    full = _softmax(queries @ keys.T / np.sqrt(128))
    centered = _softmax(queries @ (keys - mu).T / np.sqrt(128))
    np.testing.assert_allclose(centered, full, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("enc", SUB3)
def test_autoregressive_decode_append_mixing(enc: KvEncoding) -> None:
    """Decoded prefill keys with wire mu_k seamlessly mix with uncentered decode keys.

    Constructs massive-bias prefill keys (||bias|| = 250, S_prefill = 64), roundtrips
    them through encodings 4/5/6, appends 8 brand-new uncentered autoregressive decode
    keys from the same ||bias|| = 250 distribution, and checks concatenated softmax
    attention against exact FP16 — plus a negative control with wire mu_k zeroed out.
    """
    rng = np.random.default_rng(42)
    head_dim = 128
    s_prefill = 64
    s_decode = 8
    bias = np.zeros(head_dim, dtype=np.float64)
    bias[[3, 41, 77, 110]] = 125.0
    assert np.linalg.norm(bias) == pytest.approx(250.0)

    k_prefill = (rng.standard_normal((1, 1, s_prefill, head_dim)) + bias).astype(np.float16)
    v_prefill = rng.standard_normal((1, 1, s_prefill, head_dim)).astype(np.float16)
    k_decode_new = (rng.standard_normal((1, 1, s_decode, head_dim)) + bias).astype(np.float16)
    queries = rng.standard_normal((64, head_dim)) * 2.0

    frame = encode_kv_frame(k_prefill, v_prefill, enc)
    hdr, got = decode_kv_frame(frame)
    k_concat_exact = np.concatenate([k_prefill, k_decode_new], axis=2)[0, 0].astype(np.float64)
    k_concat_hat = np.concatenate([got.keys, k_decode_new], axis=2)[0, 0].astype(np.float64)
    cos_ok, kl_ok, _ = _attention_stats(queries, k_concat_exact, k_concat_hat)

    # Negative control: zero out the FP16 mu_k tail in the wire metadata slab and reseal CRC.
    scales_bytes = hdr.shape.num_layers * hdr.shape.num_kv_heads * hdr.shape.seq_len * 4
    mu_start = hdr.meta_offset + scales_bytes
    mu_end = hdr.meta_offset + hdr.meta_len
    assert mu_end - mu_start == hdr.shape.num_layers * hdr.shape.num_kv_heads * head_dim * 2
    zeroed = bytearray(frame)
    zeroed[mu_start:mu_end] = bytes(mu_end - mu_start)
    _, got_no_mu = decode_kv_frame(_reseal_crc(zeroed))
    k_concat_no_mu = np.concatenate([got_no_mu.keys, k_decode_new], axis=2)[0, 0].astype(
        np.float64
    )
    cos_bad, kl_bad, _ = _attention_stats(queries, k_concat_exact, k_concat_no_mu)

    # Also verify attention mass allocated to the 8 newly appended autoregressive decode keys.
    scale = np.sqrt(head_dim)
    decode_mass_ref = _softmax(queries @ k_concat_exact.T / scale)[:, s_prefill:].sum(axis=-1)
    decode_mass_ok = _softmax(queries @ k_concat_hat.T / scale)[:, s_prefill:].sum(axis=-1)
    decode_mass_bad = _softmax(queries @ k_concat_no_mu.T / scale)[:, s_prefill:].sum(axis=-1)
    assert float(np.abs(decode_mass_ok - decode_mass_ref).mean()) < 0.03
    assert float(np.abs(decode_mass_bad - decode_mass_ref).mean()) > 0.50

    if enc is KvEncoding.ROTATED_UNBIASED_K3V2:
        assert cos_ok > 0.96
        assert kl_ok < 0.06
    else:
        assert cos_ok > 0.88
        assert kl_ok < 0.20

    # Without wire mu_k restoration, concatenated [prefill_hat, decode_new] attention collapses.
    assert cos_bad < 0.50
    assert kl_bad > 20.0
    assert kl_bad > 100.0 * kl_ok


def test_massive_bias_rescued_by_centering() -> None:
    """Bias norm 250 (Layer-0 style, concentrated in a few dims) under 3-bit keys."""
    rng = np.random.default_rng(6)
    bias = np.zeros(128)
    bias[[3, 41, 77, 110]] = 125.0
    assert np.linalg.norm(bias) == pytest.approx(250.0)
    keys = (rng.standard_normal((256, 128)) + bias).astype(np.float16)
    queries = rng.standard_normal((64, 128)) * 3.0
    exact = keys.astype(np.float64)

    _, got = decode_kv_frame(
        encode_kv_frame(keys[None, None], np.zeros_like(keys)[None, None], SUB3[0])
    )
    cos_c, kl_c, _ = _attention_stats(queries, exact, got.keys[0, 0].astype(np.float64))

    packed, scales = _lloyd_max_rotated_quantize(keys.astype(np.float32), bits=3, unbiased=True)
    raw = _lloyd_max_rotated_dequantize(
        packed, np.frombuffer(scales, dtype=np.float16), head_dim=128, bits=3
    )
    cos_u, kl_u, _ = _attention_stats(queries, exact, raw.astype(np.float64))

    assert cos_c > 0.93
    assert kl_c < 0.15
    assert cos_u < 0.5
    assert kl_u > 10.0 * kl_c


def test_unbiased_ip_scale_removes_mmse_shrinkage() -> None:
    """K2V2 applies Unbiased-IP to K and L2/MMSE to V, so identical input contrasts them."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((1, 1, 4000, 128))
    x -= x.mean(axis=2, keepdims=True)
    x = x.astype(np.float16)
    _, got = decode_kv_frame(encode_kv_frame(x, x, KvEncoding.ROTATED_UNBIASED_K2V2))
    ref = x[0, 0].astype(np.float64)
    ref -= ref.mean(axis=0)
    # Queries correlated with their key, so the true inner product is far from zero.
    queries = ref + rng.standard_normal(ref.shape)
    true_ip = np.sum(queries * ref, axis=-1)
    uip = np.sum(np.sum(queries * got.keys[0, 0].astype(np.float64), axis=-1)) / true_ip.sum()
    mmse = np.sum(np.sum(queries * got.values[0, 0].astype(np.float64), axis=-1)) / true_ip.sum()
    rho2 = 1.0 - 0.117482
    assert uip == pytest.approx(1.0, abs=0.01)
    assert mmse == pytest.approx(rho2, abs=0.01)

    # The price of unbiasedness: norm inflation 1/rho and more squared error than MMSE.
    k_hat = got.keys[0, 0].astype(np.float64)
    v_hat = got.values[0, 0].astype(np.float64)
    norms = np.linalg.norm(ref, axis=-1)
    assert np.mean(np.linalg.norm(k_hat, axis=-1) / norms) == pytest.approx(
        1.0 / np.sqrt(rho2), abs=0.01
    )
    np.testing.assert_allclose(np.sum(k_hat * ref, axis=-1), norms**2, rtol=5e-3)
    assert np.sum((k_hat - ref) ** 2) > np.sum((v_hat - ref) ** 2)


@pytest.mark.parametrize("seed", [8, 9, 10])
def test_k3v2_beats_byte_iso_k2v3_on_attention(seed: int) -> None:
    rng = np.random.default_rng(seed + 100)
    shape = KvShape(num_layers=1, num_kv_heads=1, head_dim=128, seq_len=256)
    assert shape.layout(SUB3[0]).total_frame_len == shape.layout(SUB3[1]).total_frame_len
    ref = _kv(shape, seed=seed)
    exact = ref.keys[0, 0].astype(np.float64)
    queries = rng.standard_normal((64, 128)) * 3.0
    stats = []
    for enc in SUB3[:2]:
        _, got = decode_kv_frame(encode_kv_frame(ref.keys, ref.values, enc))
        stats.append(_attention_stats(queries, exact, got.keys[0, 0].astype(np.float64)))
    (cos3, kl3, rmse3), (cos2, kl2, rmse2) = stats
    assert rmse3 < 0.7 * rmse2
    assert kl3 < 0.6 * kl2
    assert cos3 > cos2


@pytest.mark.parametrize("enc", SUB3)
def test_schema_v1_rejects_new_encodings(enc: KvEncoding) -> None:
    shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=32, seq_len=8)
    ref = _kv(shape)
    with pytest.raises(ValueError, match="MAGKV01 does not support"):
        encode_kv_frame(ref.keys, ref.values, enc, wire_version=SCHEMA_V1)
    _, k, v, m, _ = encode_slabs(ref.keys, ref.values, enc)
    with pytest.raises(ValueError, match="MAGKV01 does not support"):
        pack_frame_from_slabs(enc, bytes(32), shape, k, v, m, wire_version=SCHEMA_V1)

    forged = bytearray(encode_kv_frame(ref.keys, ref.values, enc))
    forged[:8] = MAGIC_V1
    struct.pack_into("<I", forged, 8, SCHEMA_V1)
    with pytest.raises(ValueError, match=f"does not permit encoding id {int(enc)}"):
        parse_header(forged)


@pytest.mark.parametrize("enc", SUB3)
@pytest.mark.parametrize("head_dim", [1, 2, 4, 12, 96, 1024])
def test_invalid_head_dim_rejected(enc: KvEncoding, head_dim: int) -> None:
    x = np.ones((1, 1, 2, head_dim), dtype=np.float16)
    with pytest.raises(CodecError, match="head_dim"):
        encode_kv_frame(x, x, enc)


@pytest.mark.parametrize("enc", SUB3)
def test_truncated_and_corrupted_frames_rejected(enc: KvEncoding) -> None:
    ref = _kv(KvShape(num_layers=2, num_kv_heads=2, head_dim=32, seq_len=8))
    frame = encode_kv_frame(ref.keys, ref.values, enc)
    hdr = parse_header(frame)
    with pytest.raises(CodecError, match="length mismatch"):
        decode_kv_frame(frame[:-1])
    with pytest.raises(CodecError, match="frame too short"):
        decode_kv_frame(frame[: HEADER_LEN - 1])
    for offset in (hdr.key_offset, hdr.value_offset, hdr.meta_offset, 128):
        bad = bytearray(frame)
        bad[offset] ^= 0x01
        with pytest.raises(CodecError, match="CRC32C mismatch"):
            decode_kv_frame(bad)
    bad = bytearray(frame)
    struct.pack_into("<Q", bad, 72, hdr.key_len - 1)
    with pytest.raises(CodecError, match="canonical"):
        decode_kv_frame(_reseal_crc(bad))
    bad_meta = bytearray(frame)
    # Old meta_len without mu_k (vecs * 4 only) must be rejected fail-closed.
    vecs = hdr.shape.num_layers * hdr.shape.num_kv_heads * hdr.shape.seq_len
    struct.pack_into("<Q", bad_meta, 104, vecs * 4)
    with pytest.raises(CodecError, match="canonical"):
        decode_kv_frame(_reseal_crc(bad_meta))
    with pytest.raises(CodecError, match="slab lengths"):
        decode_slabs(hdr, bytes(hdr.key_len - 1), bytes(hdr.value_len), bytes(hdr.meta_len))
    with pytest.raises(CodecError, match="slab lengths"):
        decode_slabs(hdr, bytes(hdr.key_len), bytes(hdr.value_len), bytes(vecs * 4))
    with pytest.raises(CodecError, match="slab lengths"):
        decode_slabs_gpu(hdr, bytes(hdr.key_len), bytes(hdr.value_len), bytes(vecs * 4))


@pytest.mark.parametrize("bad_scale", [np.nan, np.inf, -1.0])
def test_hostile_scale_with_valid_crc_rejected(bad_scale: float) -> None:
    ref = _kv(KvShape(num_layers=1, num_kv_heads=1, head_dim=16, seq_len=4))
    frame = bytearray(encode_kv_frame(ref.keys, ref.values, SUB3[0]))
    offset = parse_header(frame).meta_offset
    frame[offset : offset + 2] = np.float16(bad_scale).tobytes()
    with pytest.raises(CodecError, match="non-finite or negative scale"):
        decode_kv_frame(_reseal_crc(frame))


@pytest.mark.parametrize("bad_mu", [np.nan, np.inf, -np.inf])
def test_hostile_mu_k_with_valid_crc_rejected(bad_mu: float) -> None:
    ref = _kv(KvShape(num_layers=1, num_kv_heads=1, head_dim=16, seq_len=4))
    frame = bytearray(encode_kv_frame(ref.keys, ref.values, SUB3[0]))
    hdr = parse_header(frame)
    scales_bytes = hdr.shape.num_layers * hdr.shape.num_kv_heads * hdr.shape.seq_len * 4
    offset = hdr.meta_offset + scales_bytes
    frame[offset : offset + 2] = np.float16(bad_mu).tobytes()
    with pytest.raises(CodecError, match="non-finite key mean"):
        decode_kv_frame(_reseal_crc(frame))


@pytest.mark.parametrize("enc", SUB3)
def test_oversized_header_and_decode_caps_fail_before_allocation(
    enc: KvEncoding, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = _kv(KvShape(num_layers=1, num_kv_heads=1, head_dim=32, seq_len=4))
    frame = encode_kv_frame(ref.keys, ref.values, enc)
    huge = bytearray(frame)
    struct.pack_into("<IIII", huge, 48, 256, 256, 512, 1_048_576)
    view = decode_view(frame)

    def _no_alloc(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("allocated before the cap check")

    monkeypatch.setattr(np, "empty", _no_alloc)
    monkeypatch.setattr(np, "frombuffer", _no_alloc)
    with pytest.raises(CodecError, match="exceeds max_frame_bytes"):
        decode_kv_frame(huge)
    with pytest.raises(CodecError, match="exceeds cap"):
        decode_slabs(
            view.header, view.key_slab, view.value_slab, view.meta_slab, max_decoded_bytes=64
        )


@pytest.mark.parametrize("enc", SUB3)
def test_zero_nan_inf_and_extreme_inputs(enc: KvEncoding) -> None:
    zeros = np.zeros((1, 2, 4, 16), dtype=np.float16)
    _, got = decode_kv_frame(encode_kv_frame(zeros, zeros, enc))
    assert not got.keys.any() and not got.values.any()

    x = np.ones((1, 2, 4, 16), dtype=np.float32)
    x[0, 0, 0, 0], x[0, 0, 1, 1], x[0, 0, 2, 2] = np.nan, np.inf, -np.inf
    x[0, 1] = 1e30
    x[0, 1, 0, :] = -1e30
    with np.errstate(all="raise", under="ignore"):
        frame = encode_kv_frame(x, x, enc)
        _, got = decode_kv_frame(frame)
    assert np.isfinite(got.keys).all() and np.isfinite(got.values).all()
    view = decode_view(frame)
    scales_bytes = 1 * 2 * 4 * 4
    scales = np.frombuffer(view.meta_slab[:scales_bytes], dtype=np.float16)
    mu_k = np.frombuffer(view.meta_slab[scales_bytes:], dtype=np.float16)
    assert np.isfinite(scales).all() and (scales >= 0).all()
    assert np.isfinite(mu_k).all()

    # One token: K_centered is 0 and mu_k_fp16 == K, so K reconstructs bit-for-bit identically.
    one = np.full((1, 1, 1, 16), -3.0, dtype=np.float16)
    _, got = decode_kv_frame(encode_kv_frame(one, one, enc))
    assert np.array_equal(got.keys, one)
    values = got.values.astype(np.float64).ravel()
    assert (-values).sum() / (np.linalg.norm(values) * 4.0) > 0.8


def test_centering_is_per_layer_and_per_head() -> None:
    x = np.random.default_rng(11).standard_normal((3, 5, 16)).astype(np.float16)
    x[1] += 100.0
    x[2] -= 250.0
    centered, mu = _center_keys(x)
    assert mu.dtype == np.float16 and mu.shape == (3, 16)
    # Exact FP16 mean subtracted from K so wire decode restores the exact original frame.
    np.testing.assert_array_equal(
        centered + mu[:, None, :].astype(np.float32), x.astype(np.float32)
    )
    # Residual mean per head is bounded by <= 0.5 FP16 ULP of mu.
    ulp = np.abs(np.nextafter(mu, np.float16(np.inf)) - mu).astype(np.float32)
    assert np.all(np.abs(centered.mean(axis=1)) <= 0.5 * ulp + 1e-4)


@pytest.mark.parametrize("enc", SUB3)
def test_gpu_wrapper_numpy_fallback_is_byte_identical(enc: KvEncoding) -> None:
    ref = _kv(KvShape(num_layers=2, num_kv_heads=2, head_dim=32, seq_len=8))
    frame = encode_kv_frame(ref.keys, ref.values, enc)
    got, timing = encode_kv_frame_gpu(ref.keys, ref.values, enc)
    assert got == frame and timing.backend == "numpy"
    with pytest.raises(CodecError, match="no Triton kernel"):
        encode_kv_frame_gpu(ref.keys, ref.values, enc, backend="triton")
    with pytest.raises(CodecError, match="MAGKV01 does not support"):
        encode_kv_frame_gpu(ref.keys, ref.values, enc, wire_version=SCHEMA_V1)
    with pytest.raises(CodecError, match="exceeds max_frame_bytes"):
        encode_kv_frame_gpu(ref.keys, ref.values, enc, max_frame_bytes=HEADER_LEN + 64)

    _, want = decode_kv_frame(frame)
    _, decoded, dec_timing = decode_kv_frame_gpu(frame)  # default device="cuda"
    assert dec_timing.backend == "numpy"
    keys = decoded.keys.cpu().numpy() if has_torch() else decoded.keys
    assert np.array_equal(keys, want.keys)


@pytest.mark.skipif(not has_torch(), reason="torch required")
@pytest.mark.parametrize("enc", SUB3)
def test_gpu_wrapper_torch_tensors_and_chunk_assembler(enc: KvEncoding) -> None:
    import torch

    ref = _kv(KvShape(num_layers=4, num_kv_heads=2, head_dim=32, seq_len=8))
    frame = encode_kv_frame(ref.keys, ref.values, enc)
    got, timing = encode_kv_frame_gpu(
        torch.from_numpy(ref.keys.copy()), torch.from_numpy(ref.values.copy()), enc
    )
    assert got == frame and timing.backend == "numpy"

    cap = KvShape(2, 2, 32, 8).layout(enc).total_frame_len
    assembler = GpuKvChunkAssembler(max_frame_bytes=cap)  # default device="cuda"
    for chunk in encode_kv_chunks(
        ref.keys, ref.values, enc, request_id="g", max_frame_bytes=cap
    ):
        assembler.add_chunk(chunk.meta, chunk.frame)
    _, tensors = assembler.finalize()
    _, want = decode_kv_frame(frame)
    assert np.array_equal(tensors.keys.cpu().numpy(), want.keys)
    assert np.array_equal(tensors.values.cpu().numpy(), want.values)


def test_rust_discriminants_and_python_enum_agree() -> None:
    source = (REPO_ROOT / "rust" / "kv_v2_compat.rs").read_text(encoding="utf-8")
    block = source.split("pub enum KvEncodingV2 {", 1)[1].split("}", 1)[0]
    rust = {name.lower(): int(num) for name, num in re.findall(r"(\w+) = (\d+),", block)}
    python = {e.name.replace("_", "").lower(): int(e) for e in KvEncoding}
    assert rust == python

