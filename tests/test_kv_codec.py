# SPDX-License-Identifier: Apache-2.0
"""Tests for KV codecs, Layer 0-1 FP16 rescue, MAGKV01/02 framing, and corruption rejection."""

from __future__ import annotations

import hashlib
import struct

import numpy as np
import pytest

from fabric.checksum import ChecksumMode, has_blake3
from fabric.kv_codec import (
    HEADER_LEN,
    MAGIC_V1,
    MAGIC_V2,
    MAX_ROTATED_HEAD_DIM,
    SCHEMA_V1,
    SCHEMA_V2,
    SLAB_ALIGN,
    CodecError,
    KvEncoding,
    KvShape,
    KvSnapshotHeader,
    KvTensors,
    ModelProfile,
    decode_kv_frame,
    decode_slabs,
    decode_view,
    encode_kv_frame,
    hadamard_matrix,
    kv_quality_metrics,
    model_hash_for,
    pack_frame_from_slabs,
    parse_header,
    splitmix64_signs,
)


def _synthetic_kv(shape: KvShape, *, seed: int = 11, heavy_l01: bool = False) -> KvTensors:
    rng = np.random.default_rng(seed)
    k = rng.standard_normal(
        (shape.num_layers, shape.num_kv_heads, shape.seq_len, shape.head_dim),
        dtype=np.float32,
    )
    v = rng.standard_normal(k.shape, dtype=np.float32) * 0.6
    if heavy_l01 and shape.num_layers >= 2:
        k[:2, :, :, [0, shape.head_dim // 2]] *= 22.0
    return KvTensors(
        keys=np.clip(k, -65504.0, 65504.0).astype(np.float16),
        values=np.clip(v, -65504.0, 65504.0).astype(np.float16),
    )


def test_qwen3_32b_4k_exact_wire_sizing() -> None:
    qwen32 = ModelProfile.QWEN4_32B.shape(4096)
    assert qwen32.dense_bytes() == 1024 * 1024 * 1024

    lay_fp16 = qwen32.layout(KvEncoding.DENSE_FP16)
    assert lay_fp16.key_len + lay_fp16.value_len + lay_fp16.meta_len == 1024 * 1024 * 1024
    assert lay_fp16.total_frame_len == 1024 * 1024 * 1024 + HEADER_LEN

    lay_k8v4 = qwen32.layout(KvEncoding.AFFINE_K8V4)
    assert lay_k8v4.key_len + lay_k8v4.value_len + lay_k8v4.meta_len == 448 * 1024 * 1024
    assert lay_k8v4.total_frame_len == 448 * 1024 * 1024 + HEADER_LEN

    lay_k4v4 = qwen32.layout(KvEncoding.ROTATED_K4V4)
    assert lay_k4v4.key_len + lay_k4v4.value_len + lay_k4v4.meta_len == 268 * 1024 * 1024
    assert lay_k4v4.total_frame_len == 268 * 1024 * 1024 + HEADER_LEN

    lay_l01 = qwen32.layout(KvEncoding.ROTATED_K4V4_L01_FP16, fp16_k_layers=2)
    assert lay_l01.key_len == 140 * 1024 * 1024
    assert lay_l01.value_len == 128 * 1024 * 1024
    assert lay_l01.meta_len == int(11.875 * 1024 * 1024)
    assert lay_l01.total_frame_len == int(279.875 * 1024 * 1024) + HEADER_LEN
    assert qwen32.dense_bytes() / lay_l01.total_frame_len == pytest.approx(3.6588, abs=1e-3)

    qwen17 = ModelProfile.QWEN3_1_7B.shape(4096)
    lay_17_l01 = qwen17.layout(KvEncoding.ROTATED_K4V4_L01_FP16, fp16_k_layers=2)
    ratio_17 = qwen17.dense_bytes() / lay_17_l01.total_frame_len
    assert 3.45 < ratio_17 < 3.60


@pytest.mark.parametrize(
    "encoding",
    [
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ],
)
def test_roundtrip_fidelity_v2(encoding: KvEncoding) -> None:
    shape = KvShape(num_layers=6, num_kv_heads=2, head_dim=128, seq_len=32)
    ref = _synthetic_kv(shape, seed=5)
    frame = encode_kv_frame(
        ref.keys,
        ref.values,
        encoding,
        model_id="qwen3-1.7b",
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C,
    )
    assert len(frame) % SLAB_ALIGN == 0
    hdr, decoded = decode_kv_frame(frame)
    assert hdr.magic == MAGIC_V2
    assert hdr.schema_version == SCHEMA_V2
    assert hdr.encoding is encoding
    assert hdr.checksum_mode is ChecksumMode.CRC32C

    metrics = kv_quality_metrics(ref, decoded)
    assert metrics["k_cosine_sim"] <= 1.0 + 1e-6
    assert metrics["v_cosine_sim"] <= 1.0 + 1e-6
    if encoding is KvEncoding.DENSE_FP16:
        assert np.array_equal(decoded.keys, ref.keys)
        assert np.array_equal(decoded.values, ref.values)
        assert metrics["k_cosine_sim"] == pytest.approx(1.0, abs=1e-9)
        assert metrics["v_cosine_sim"] == pytest.approx(1.0, abs=1e-9)
    elif encoding is KvEncoding.AFFINE_K8V4:
        assert metrics["k_cosine_sim"] > 0.9999
        assert metrics["v_cosine_sim"] > 0.994
    else:
        # Theoretical N(0,1) Lloyd-Max 4-bit cosine ~0.99528.
        assert metrics["k_cosine_sim"] > 0.994
        assert metrics["v_cosine_sim"] > 0.990


def test_rotated_k4v4_l01_exact_layer01_preservation_and_rescue() -> None:
    shape = KvShape(num_layers=6, num_kv_heads=4, head_dim=128, seq_len=32)
    ref = _synthetic_kv(shape, seed=21, heavy_l01=True)

    raw_k4_frame = encode_kv_frame(ref.keys, ref.values, KvEncoding.ROTATED_K4V4)
    l01_frame = encode_kv_frame(ref.keys, ref.values, KvEncoding.ROTATED_K4V4_L01_FP16)

    _, raw_k4 = decode_kv_frame(raw_k4_frame)
    hdr_l01, l01 = decode_kv_frame(l01_frame)

    assert hdr_l01.fp16_k_layers == 2
    # Exact bit-for-bit FP16 Key preservation for layers 0 and 1.
    assert np.array_equal(l01.keys[:2], ref.keys[:2])
    # Positive control: layers 2+ MUST be quantized (not equal to raw FP16),
    # and raw RotatedK4V4 does NOT preserve layers 0-1.
    assert not np.array_equal(l01.keys[2:], ref.keys[2:])
    assert not np.array_equal(raw_k4.keys[:2], ref.keys[:2])
    # Values remain identical to RotatedK4V4 (both use per-vector 4-bit affine V).
    assert np.array_equal(l01.values, raw_k4.values)

    m_raw = kv_quality_metrics(ref, raw_k4)
    m_l01 = kv_quality_metrics(ref, l01)
    assert m_l01["k_l01_max_abs_err"] == 0.0
    assert m_raw["k_l01_max_abs_err"] > 0.5
    assert m_l01["k_rel_l2_rmse"] < m_raw["k_rel_l2_rmse"]
    assert m_l01["k_cosine_sim"] > m_raw["k_cosine_sim"]


def test_fp16_overflow_guard_and_zero_constant_exactness() -> None:
    # Zero and constant groups must round-trip exactly.
    zeros = np.zeros((4, 2, 8, 64), dtype=np.float16)
    const = np.full((4, 2, 8, 64), 3.25, dtype=np.float16)
    for arr in (zeros, const):
        for enc in (
            KvEncoding.AFFINE_K8V4,
            KvEncoding.ROTATED_K4V4,
            KvEncoding.ROTATED_K4V4_L01_FP16,
        ):
            frame = encode_kv_frame(arr, arr, enc)
            _, out = decode_kv_frame(frame)
            if enc is KvEncoding.AFFINE_K8V4 or np.all(arr == 0):
                assert np.array_equal(out.keys, arr)
                assert np.array_equal(out.values, arr)
            assert np.all(np.isfinite(out.keys))
            assert np.all(np.isfinite(out.values))

    # Extreme out-of-range values must remain finite after clamp + 1-ULP guard.
    extreme = np.full((4, 2, 8, 64), 1e9, dtype=np.float32)
    extreme[:, :, :, ::2] = -1e9
    extreme[0, 0, 0, 0] = 65504.0
    extreme[0, 0, 0, 1] = 65500.0
    for enc in (
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ):
        frame = encode_kv_frame(extreme, extreme, enc)
        _, out = decode_kv_frame(frame)
        assert np.all(np.isfinite(out.keys))
        assert np.all(np.isfinite(out.values))


def test_magkv01_compatibility_and_l01_rejection() -> None:
    shape = ModelProfile.TINY.shape(16)
    ref = _synthetic_kv(shape, seed=3)
    for enc in (KvEncoding.DENSE_FP16, KvEncoding.AFFINE_K8V4, KvEncoding.ROTATED_K4V4):
        frame = encode_kv_frame(ref.keys, ref.values, enc, wire_version=SCHEMA_V1)
        hdr = parse_header(frame)
        assert hdr.magic == MAGIC_V1
        assert hdr.schema_version == SCHEMA_V1
        assert hdr.flags == 0
        view = decode_view(frame, verify_checksum=True)
        assert view.header.encoding is enc

    with pytest.raises(CodecError, match="does not support RotatedK4V4_L01Fp16"):
        encode_kv_frame(
            ref.keys,
            ref.values,
            KvEncoding.ROTATED_K4V4_L01_FP16,
            wire_version=SCHEMA_V1,
        )


def test_wire_corruption_and_invalid_headers_rejected() -> None:
    shape = KvShape(num_layers=1, num_kv_heads=1, head_dim=32, seq_len=1)
    ref = _synthetic_kv(shape, seed=9)
    frame = encode_kv_frame(
        ref.keys,
        ref.values,
        KvEncoding.AFFINE_K8V4,
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C,
    )
    hdr = parse_header(frame)

    # Truncation & trailing byte
    with pytest.raises(CodecError, match="too short"):
        decode_view(frame[:12])
    with pytest.raises(CodecError, match="length mismatch"):
        decode_view(frame[:-1])
    with pytest.raises(CodecError, match="length mismatch"):
        decode_view(frame + b"\x00")

    # Bad magic
    bad_magic = bytearray(frame)
    bad_magic[0] ^= 0xFF
    with pytest.raises(CodecError, match="bad MAGKV magic"):
        decode_view(bad_magic)

    # Unsupported version
    bad_ver = bytearray(frame)
    struct.pack_into("<I", bad_ver, 8, 9)
    with pytest.raises(CodecError, match="unsupported version"):
        decode_view(bad_ver)

    # Reserved flags set
    bad_flags = bytearray(frame)
    struct.pack_into("<I", bad_flags, 124, 1 << 12)
    with pytest.raises(CodecError, match="reserved flag"):
        decode_view(bad_flags)

    # Non-zero reserved tail bytes
    bad_res = bytearray(frame)
    bad_res[170] = 1
    with pytest.raises(CodecError, match="reserved bytes"):
        decode_view(bad_res)

    # Non-zero alignment padding between key and value slabs
    assert hdr.key_offset + hdr.key_len < hdr.value_offset
    bad_pad = bytearray(frame)
    bad_pad[hdr.key_offset + hdr.key_len] = 0xAA
    with pytest.raises(CodecError, match="non-zero padding"):
        decode_view(bad_pad)

    # Single bit flips in key slab, value slab, meta slab, and CRC field fail CRC32C
    for off in (
        hdr.key_offset + 1,
        hdr.value_offset + 2,
        hdr.meta_offset + 3,
        128,
    ):
        flipped = bytearray(frame)
        flipped[off] ^= 0x01
        with pytest.raises(CodecError, match="CRC32C mismatch"):
            decode_view(flipped)


def test_hardened_header_and_shape_rejections() -> None:
    shape = KvShape(num_layers=4, num_kv_heads=2, head_dim=64, seq_len=8)
    ref = _synthetic_kv(shape, seed=13)

    # Forged MAGKV01 header declaring encoding=3 (RotatedK4V4_L01Fp16) must fail closed.
    v1_frame = bytearray(
        encode_kv_frame(ref.keys, ref.values, KvEncoding.ROTATED_K4V4, wire_version=SCHEMA_V1)
    )
    struct.pack_into("<I", v1_frame, 12, int(KvEncoding.ROTATED_K4V4_L01_FP16))
    with pytest.raises(CodecError, match="does not permit encoding id 3"):
        parse_header(v1_frame)

    # MAGKV02 ChecksumMode.NONE with non-zero bytes in [128..132) must fail closed
    # even when allow_unverified=True.
    v2_none = bytearray(
        encode_kv_frame(
            ref.keys,
            ref.values,
            KvEncoding.AFFINE_K8V4,
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.NONE,
            allow_unverified=True,
        )
    )
    struct.pack_into("<I", v2_none, 128, 0xDEADBEEF)
    with pytest.raises(CodecError, match="must be zero when checksum_mode=NONE"):
        parse_header(v2_none, allow_unverified=True)

    # Non-power-of-2 even head_dim (e.g. 96) must be rejected for RotatedK4V4*.
    bad_shape = KvShape(num_layers=4, num_kv_heads=2, head_dim=96, seq_len=8)
    for enc in (KvEncoding.ROTATED_K4V4, KvEncoding.ROTATED_K4V4_L01_FP16):
        with pytest.raises(CodecError, match="power-of-2"):
            bad_shape.validate(enc)


def test_rotated_hadamard_alloc_dos_rejected_before_allocation() -> None:
    # Direct Hadamard / sign-vector bounds prevent quadratic/huge allocations.
    for huge_dim in (MAX_ROTATED_HEAD_DIM * 2, 4096, 65536):
        with pytest.raises(CodecError, match="max rotated head_dim"):
            hadamard_matrix(huge_dim)
    with pytest.raises(CodecError, match="splitmix64_signs head_dim"):
        splitmix64_signs(65536)

    # Compact forged MAGKV02 rotated frame declaring head_dim=65536 (tiny wire size,
    # would allocate a 16 GiB Hadamard matrix if unbounded) must fail closed immediately.
    d = 65536
    key_len = d // 2
    val_len = d // 2
    meta_len = 6
    key_off = HEADER_LEN
    val_off = ((key_off + key_len) + 63) & ~63
    meta_off = ((val_off + val_len) + 63) & ~63
    total_len = ((meta_off + meta_len) + 63) & ~63
    forged = bytearray(total_len)
    forged[0:8] = MAGIC_V2
    struct.pack_into("<II", forged, 8, SCHEMA_V2, int(KvEncoding.ROTATED_K4V4))
    forged[16:48] = model_hash_for("qwen3-1.7b")
    struct.pack_into(
        "<IIIIQQQQQQQII",
        forged,
        48,
        1,
        1,
        d,
        1,
        key_off,
        key_len,
        val_off,
        val_len,
        meta_off,
        meta_len,
        total_len,
        d,
        int(ChecksumMode.CRC32C),
    )
    with pytest.raises(CodecError, match="exceeds max allowed|max rotated head_dim"):
        parse_header(forged)
    with pytest.raises(CodecError, match="exceeds max allowed|max rotated head_dim"):
        decode_view(forged)

    # Specifically verify rotated head_dim cap triggers for MAX_HEAD_DIM (1024 > 512).
    with pytest.raises(CodecError, match="max rotated head_dim"):
        KvShape(num_layers=1, num_kv_heads=1, head_dim=1024, seq_len=1).validate(
            KvEncoding.ROTATED_K4V4
        )

    # Direct decode_slabs with forged KvSnapshotHeader also fails closed before allocation.
    forged_hdr = KvSnapshotHeader(
        magic=MAGIC_V2,
        schema_version=SCHEMA_V2,
        encoding=KvEncoding.ROTATED_K4V4,
        model_hash=model_hash_for("qwen3-1.7b"),
        shape=KvShape(num_layers=1, num_kv_heads=1, head_dim=d, seq_len=1),
        key_offset=key_off,
        key_len=key_len,
        value_offset=val_off,
        value_len=val_len,
        meta_offset=meta_off,
        meta_len=meta_len,
        total_frame_len=total_len,
        group_size=d,
        flags=int(ChecksumMode.CRC32C),
        checksum_mode=ChecksumMode.CRC32C,
        fp16_k_layers=0,
        crc32c=0,
        sha256=b"",
    )
    with pytest.raises(CodecError, match="exceeds max allowed|max rotated head_dim"):
        decode_slabs(forged_hdr, b"\x00" * key_len, b"\x00" * val_len, b"\x00" * meta_len)

    # decode_slabs also enforces max_decoded_bytes before allocating tensors.
    ok_shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=64, seq_len=16)
    ref = _synthetic_kv(ok_shape, seed=7)
    valid_frame = encode_kv_frame(ref.keys, ref.values, KvEncoding.ROTATED_K4V4)
    with pytest.raises(CodecError, match="working memory estimate"):
        decode_kv_frame(valid_frame, max_decoded_bytes=1024)


def test_v2_checksum_modes_enforced_fail_closed() -> None:
    shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=64, seq_len=8)
    ref = _synthetic_kv(shape, seed=19)

    # 1. ChecksumMode.NONE disallowed by default on encode, pack, parse, and decode.
    with pytest.raises(CodecError, match="NONE is disallowed by default"):
        encode_kv_frame(
            ref.keys,
            ref.values,
            KvEncoding.AFFINE_K8V4,
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.NONE,
        )
    lay = shape.layout(KvEncoding.DENSE_FP16)
    with pytest.raises(CodecError, match="NONE is disallowed by default"):
        pack_frame_from_slabs(
            KvEncoding.DENSE_FP16,
            model_hash_for("tiny"),
            shape,
            b"\x00" * lay.key_len,
            b"\x00" * lay.value_len,
            b"",
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.NONE,
        )
    none_frame = encode_kv_frame(
        ref.keys,
        ref.values,
        KvEncoding.AFFINE_K8V4,
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.NONE,
        allow_unverified=True,
    )
    with pytest.raises(CodecError, match="NONE is disallowed by default"):
        parse_header(none_frame)
    with pytest.raises(CodecError, match="NONE is disallowed by default"):
        decode_view(none_frame)
    with pytest.raises(CodecError, match="NONE is disallowed by default"):
        decode_kv_frame(none_frame)
    # Explicit opt-in succeeds cleanly.
    hdr_none, _ = decode_kv_frame(none_frame, allow_unverified=True)
    assert hdr_none.checksum_mode is ChecksumMode.NONE

    # 2. CRC32C rejects unexpected expected_digest_hex.
    crc_frame = encode_kv_frame(
        ref.keys,
        ref.values,
        KvEncoding.AFFINE_K8V4,
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C,
    )
    with pytest.raises(CodecError, match="only supported for MAGKV02 async"):
        decode_view(crc_frame, expected_digest_hex="0" * 64)

    # 3. CRC32C_ASYNC_SHA256 requires out-of-band SHA-256 verification by default.
    async_sha_frame = encode_kv_frame(
        ref.keys,
        ref.values,
        KvEncoding.AFFINE_K8V4,
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C_ASYNC_SHA256,
    )
    sha_hex = hashlib.sha256(async_sha_frame).hexdigest()
    with pytest.raises(CodecError, match="out-of-band sha256 verification"):
        decode_view(async_sha_frame)
    with pytest.raises(CodecError, match="digest mismatch"):
        decode_view(async_sha_frame, expected_digest_hex="0" * 64)
    with pytest.raises(CodecError, match="64 hex chars"):
        decode_view(async_sha_frame, expected_digest_hex="not-hex")
    assert (
        decode_view(async_sha_frame, expected_digest_hex=sha_hex).header.checksum_mode
        is ChecksumMode.CRC32C_ASYNC_SHA256
    )
    assert (
        decode_view(async_sha_frame, allow_unverified_async_digest=True).header.checksum_mode
        is ChecksumMode.CRC32C_ASYNC_SHA256
    )

    # 4. CRC32C_ASYNC_BLAKE3 requires out-of-band BLAKE3 verification and never downgrades.
    async_b3_frame = encode_kv_frame(
        ref.keys,
        ref.values,
        KvEncoding.AFFINE_K8V4,
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C_ASYNC_BLAKE3,
    )
    with pytest.raises(CodecError, match="out-of-band blake3 verification"):
        decode_view(async_b3_frame)
    if not has_blake3():
        with pytest.raises(CodecError, match="blake3 verification unavailable"):
            decode_view(
                async_b3_frame,
                expected_digest_hex=hashlib.sha256(async_b3_frame).hexdigest(),
            )
    else:
        with pytest.raises(CodecError, match="digest mismatch"):
            decode_view(
                async_b3_frame,
                expected_digest_hex=hashlib.sha256(async_b3_frame).hexdigest(),
            )
    assert (
        decode_view(async_b3_frame, allow_unverified_async_digest=True).header.checksum_mode
        is ChecksumMode.CRC32C_ASYNC_BLAKE3
    )
