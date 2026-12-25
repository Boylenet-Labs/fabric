# SPDX-License-Identifier: Apache-2.0
"""KV-cache quantization codecs and ``MAGKV01\\0`` / ``MAGKV02\\0`` wire framing.

Wire compatibility:
- ``MAGKV01\\0`` (schema v1, 192-byte header): byte-for-byte compatible with the
  Rust ``mag-roce-kv`` prototype (SHA-256 over header without digest + payload;
  encodings ``0=DenseFp16``, ``1=AffineK8V4``, ``2=RotatedK4V4``).
- ``MAGKV02\\0`` (schema v2, 192-byte header): preserves offsets ``0..128`` and
  adds fast Castagnoli CRC32C verification, optional async BLAKE3/SHA-256 mode
  flags, and encoding ``3=RotatedK4V4_L01Fp16`` (keeps layers 0..N-1 Keys in
  exact FP16 to eliminate platykurtic Layer-0 rotated-K4 degradation).
  It also adds the sub-3-bit encodings ``4=RotatedUnbiasedK3V2``,
  ``5=RotatedUnbiasedK2V3`` and ``6=RotatedUnbiasedK2V2`` (rejected under v1).

Sub-3-bit encodings (``4``/``5``/``6``)
---------------------------------------
Every vector is rotated by ``x_rot = H_D (signs * x) / sqrt(D)`` (SplitMix64
signs, seed 42, then the orthonormal Sylvester Walsh-Hadamard transform),
divided by its RMS, and mapped to the nearest 4-level (2-bit) or 8-level
(3-bit) Lloyd-Max centroid ``c`` of ``N(0, 1)``. One FP16 scale ``s`` is
stored per vector and ``x_hat = s * R^T c``.

* **Keys** are first centered per ``(layer, kv_head)`` using the FP16 per-head
  token mean ``mu_k_fp16 = mean_t(k_t).astype(float16)``,
  ``k_centered = k_t - mu_k_fp16`` (in FP32, so the exact FP16 mean carried on
  the wire is what was subtracted), then rotated and quantized with the
  Unbiased-IP scale ``s_uip = ||k_centered||^2 / <k_rot, c>``.
* **Values** are *not* centered and use the L2/MMSE scale
  ``s_l2 = <v_rot, c> / ||c||^2``.

**``mu_k_fp16`` is carried in the ``MAGKV02\\0`` metadata slab** right after the
per-vector FP16 K/V scales: ``2 * num_layers * num_kv_heads * head_dim`` bytes
(``256 B`` per ``(layer, kv_head)`` at ``D=128`` — ``0.125 B/kv`` at ``S=2048``
and ``0.0005 B/kv`` at ``512K`` — on top of the ``84 / 84 / 68 B/kv`` per-token
payload). On decode, ``k_hat = k_centered_hat + mu_k_fp16`` restores the exact
original uncentered coordinate frame so decoded prefill keys work end-to-end
for both attention and autoregressive decode generation (newly appended
uncentered keys share the same frame). Large ``k_proj`` biases or DC offsets
still consume zero quantization bits.

**Neither scale is lossless.** With ``rho = cos(k_rot, c)`` (about
``rho^2 = 0.88`` at 2 bits and ``0.97`` at 3 bits for Gaussian coordinates):

* ``s_uip`` preserves ``<k, k_hat> = ||k||^2`` (up to FP16 scale rounding) and
  removes the systematic inner-product shrinkage, at the cost of norm
  inflation: ``||k_hat|| = ||k|| / rho`` (second moment ``1 / rho^2``) and
  squared error ``||k||^2 (1 / rho^2 - 1)``.
* ``s_l2`` minimizes squared error, ``||v||^2 (1 - rho^2)``, but shrinks
  inner products along ``v`` by ``rho^2``.

Unbiasedness of ``<q, k_hat>`` for arbitrary ``q`` is a statement in
expectation over a *uniformly random* rotation (see EDEN and RaBitQ below).
The fixed sign-Hadamard rotation used here approximates that; a single vector
pair still carries quantization error.

Prior art (none of the estimator theory is original to this module):

* EDEN: Vargaftik et al., ICML 2022 (arXiv:2108.08842), building on DRIVE.
  Random rotation, scalar quantization and a per-vector unbiasing scale.
* RaBitQ: Gao and Long, SIGMOD 2024 (arXiv:2405.12497). Randomly rotated
  quantization with an unbiased inner-product estimator and error bounds.
* RaBitQCache: Li et al., ICML 2026 (arXiv:2606.31519). Rotated binary
  quantization of the KV cache, used as a sparse-attention proxy score.
* TurboQuant: Zandieh et al., ICLR 2026 (arXiv:2504.19874). Random rotation
  plus per-coordinate scalar quantizers, including for KV-cache compression.

Empirical quality notes (Qwen3-1.7B FP16, S_ctx=2048, S_eval=512):
- ``DenseFp16``:          1.00x shrink,  0.00% dPPL, 128/128 greedy match
- ``AffineK8V4``:         2.29x shrink, -0.07% dPPL, 128/128 greedy match (recommended default)
- ``RotatedK4V4``:        3.82x shrink, +14.97% dPPL, 43/128 greedy match
- ``RotatedK4V4_L01Fp16``: ~3.47x-3.66x shrink (model-depth dependent), +1.35% dPPL
  (11x lower dPPL and 8.8x lower KL than raw ``RotatedK4V4``).
- ``RotatedUnbiasedK3V2`` / ``K2V3`` / ``K2V2``: model-level dPPL and greedy match
  have not yet been measured in ``fabric``; ``fabric.kv_codec_gpu`` uses this
  NumPy host reference for encodings ``4``-``6``.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fabric.checksum import ChecksumMode, DigestAlgo, compute_digest_hex, crc32c, crc32c_parts

MAGIC_V1 = b"MAGKV01\x00"
MAGIC_V2 = b"MAGKV02\x00"
SCHEMA_V1 = 1
SCHEMA_V2 = 2
HEADER_LEN = 192
SLAB_ALIGN = 64
AFFINE_GROUP_SIZE = 32
DEFAULT_FP16_K_LAYERS = 2
RHT_SIGN_SEED = 42
FP16_MAX = np.float32(65504.0)

# Hard safety bounds enforced before allocating Hadamard matrices, sign vectors,
# wire buffers, or decoded FP16/FP32 working tensors.
MAX_NUM_LAYERS = 256
MAX_NUM_KV_HEADS = 256
MAX_SEQ_LEN = 1_048_576
MAX_HEAD_DIM = 1024
MAX_ROTATED_HEAD_DIM = 512
MAX_HADAMARD_MATRIX_BYTES = MAX_ROTATED_HEAD_DIM * MAX_ROTATED_HEAD_DIM * 4  # 1 MiB
DEFAULT_MAX_FRAME_BYTES = 256 * 1024 * 1024  # 256 MiB
DEFAULT_MAX_DECODED_BYTES = 512 * 1024 * 1024  # 512 MiB
MAX_CHUNKS_PER_SNAPSHOT = MAX_NUM_LAYERS
_MAX_CHUNK_REQUEST_ID_BYTES = 256

# Exact header field offsets (little-endian, 3 x 64-byte cache lines).
_OFF_MAGIC = 0
_OFF_VERSION = 8
_OFF_ENCODING = 12
_OFF_MODEL_HASH = 16
_OFF_NUM_LAYERS = 48
_OFF_NUM_KV_HEADS = 52
_OFF_HEAD_DIM = 56
_OFF_SEQ_LEN = 60
_OFF_KEY_OFFSET = 64
_OFF_KEY_LEN = 72
_OFF_VALUE_OFFSET = 80
_OFF_VALUE_LEN = 88
_OFF_META_OFFSET = 96
_OFF_META_LEN = 104
_OFF_TOTAL_LEN = 112
_OFF_GROUP_SIZE = 120
_OFF_FLAGS = 124
_OFF_DIGEST = 128
_OFF_RESERVED = 160

# MAGKV02 flags layout:
#   bits 0..1  -> ChecksumMode (0=none, 1=crc32c, 2=crc32c+async_sha256, 3=crc32c+async_blake3)
#   bits 2..10 -> fp16_k_layers (0..255, used by RotatedK4V4_L01Fp16)
#   bits 10..32 -> reserved (must be 0)
_V2_CHECKSUM_MASK = 0x3
_V2_FP16_LAYERS_SHIFT = 2
_V2_FP16_LAYERS_MASK = 0xFF
_V2_RESERVED_FLAG_MASK = ~0x3FF & 0xFFFFFFFF

# Quadrature-converged (1e-12) 16-level N(0, 1) Lloyd-Max centroids (MSE = 0.00950104).
LLOYD_MAX_4BIT_N01 = np.array(
    [
        -2.73367449,
        -2.07023334,
        -1.61929340,
        -1.25745395,
        -0.94345651,
        -0.65766877,
        -0.38867647,
        -0.12863022,
        0.12863022,
        0.38867647,
        0.65766877,
        0.94345651,
        1.25745395,
        1.61929340,
        2.07023334,
        2.73367449,
    ],
    dtype=np.float32,
)
_LLOYD_MAX_MIDPOINTS = (LLOYD_MAX_4BIT_N01[:-1] + LLOYD_MAX_4BIT_N01[1:]) * np.float32(0.5)

# Symmetric N(0, 1) Lloyd-Max centroids: 4 levels (MSE = 0.117482) and
# 8 levels (MSE = 0.034548).
LLOYD_MAX_2BIT_N01 = np.array(
    [-1.51041761, -0.45278003, 0.45278003, 1.51041761],
    dtype=np.float32,
)
LLOYD_MAX_3BIT_N01 = np.array(
    [
        -2.15194570,
        -1.34390928,
        -0.75600528,
        -0.24509418,
        0.24509418,
        0.75600528,
        1.34390928,
        2.15194570,
    ],
    dtype=np.float32,
)
_LLOYD_MAX_BY_BITS = {2: LLOYD_MAX_2BIT_N01, 3: LLOYD_MAX_3BIT_N01}
# Smallest head_dim whose 3-bit MSB plane is a whole number of bytes.
MIN_SUB3BIT_HEAD_DIM = 8


class CodecError(ValueError):
    """Raised on invalid shapes, headers, layouts, padding, or checksum failures."""


class KvEncoding(IntEnum):
    """KV-cache wire encoding identifiers."""

    DENSE_FP16 = 0
    AFFINE_K8V4 = 1
    ROTATED_K4V4 = 2
    ROTATED_K4V4_L01_FP16 = 3
    ROTATED_UNBIASED_K3V2 = 4
    ROTATED_UNBIASED_K2V3 = 5
    ROTATED_UNBIASED_K2V2 = 6

    @property
    def requires_schema_v2(self) -> bool:
        """True when the encoding only exists in ``MAGKV02\\0`` framing."""
        return self is KvEncoding.ROTATED_K4V4_L01_FP16 or self in _SUB3BIT_KV_BITS

    @property
    def cli_name(self) -> str:
        return {
            KvEncoding.DENSE_FP16: "fp16",
            KvEncoding.AFFINE_K8V4: "k8v4",
            KvEncoding.ROTATED_K4V4: "k4v4",
            KvEncoding.ROTATED_K4V4_L01_FP16: "k4v4_l01",
            KvEncoding.ROTATED_UNBIASED_K3V2: "k3v2",
            KvEncoding.ROTATED_UNBIASED_K2V3: "k2v3",
            KvEncoding.ROTATED_UNBIASED_K2V2: "k2v2",
        }[self]

    @property
    def identity(self) -> str:
        return {
            KvEncoding.DENSE_FP16: "dense",
            KvEncoding.AFFINE_K8V4: "affine_k8_uniform_v4",
            KvEncoding.ROTATED_K4V4: "rotated_k4_uniform_v4",
            KvEncoding.ROTATED_K4V4_L01_FP16: "rotated_k4_l01_fp16_uniform_v4",
            KvEncoding.ROTATED_UNBIASED_K3V2: "rotated_unbiased_k3_v2",
            KvEncoding.ROTATED_UNBIASED_K2V3: "rotated_unbiased_k2_v3",
            KvEncoding.ROTATED_UNBIASED_K2V2: "rotated_unbiased_k2_v2",
        }[self]

    def group_size_for(self, head_dim: int) -> int:
        if self is KvEncoding.DENSE_FP16:
            return 0
        if self is KvEncoding.AFFINE_K8V4:
            return AFFINE_GROUP_SIZE
        return head_dim

    @classmethod
    def parse(cls, value: str | KvEncoding) -> KvEncoding:
        if isinstance(value, KvEncoding):
            return value
        norm = value.strip().lower().replace("-", "_")
        mapping = {
            "fp16": cls.DENSE_FP16,
            "dense": cls.DENSE_FP16,
            "dense_fp16": cls.DENSE_FP16,
            "k8v4": cls.AFFINE_K8V4,
            "affine_k8v4": cls.AFFINE_K8V4,
            "k4v4": cls.ROTATED_K4V4,
            "rotated_k4v4": cls.ROTATED_K4V4,
            "k4v4_l01": cls.ROTATED_K4V4_L01_FP16,
            "k4v4_l01_fp16": cls.ROTATED_K4V4_L01_FP16,
            "rotated_k4v4_l01": cls.ROTATED_K4V4_L01_FP16,
            "rotated_k4v4_l01_fp16": cls.ROTATED_K4V4_L01_FP16,
            "k3v2": cls.ROTATED_UNBIASED_K3V2,
            "rotated_unbiased_k3v2": cls.ROTATED_UNBIASED_K3V2,
            "k2v3": cls.ROTATED_UNBIASED_K2V3,
            "rotated_unbiased_k2v3": cls.ROTATED_UNBIASED_K2V3,
            "k2v2": cls.ROTATED_UNBIASED_K2V2,
            "rotated_unbiased_k2v2": cls.ROTATED_UNBIASED_K2V2,
        }
        if norm not in mapping:
            raise CodecError(
                f"invalid KV encoding '{value}' "
                "(expected fp16, k8v4, k4v4, k4v4_l01, k3v2, k2v3, or k2v2)"
            )
        return mapping[norm]


# ``encoding -> (key bits, value bits)`` for the sub-3-bit Unbiased-IP family.
_SUB3BIT_KV_BITS: dict[KvEncoding, tuple[int, int]] = {
    KvEncoding.ROTATED_UNBIASED_K3V2: (3, 2),
    KvEncoding.ROTATED_UNBIASED_K2V3: (2, 3),
    KvEncoding.ROTATED_UNBIASED_K2V2: (2, 2),
}


class ModelProfile(StrEnum):
    """Built-in KV-cache geometry presets."""

    TINY = "tiny"
    QWEN3_1_7B = "qwen3-1.7b"
    LLAMA3_8B = "llama-8b"
    GEMMA4_27B = "gemma4-27b"
    QWEN4_32B = "qwen4-32b"

    def shape(self, seq_len: int) -> KvShape:
        if self is ModelProfile.TINY:
            return KvShape(num_layers=4, num_kv_heads=2, head_dim=64, seq_len=seq_len)
        if self is ModelProfile.QWEN3_1_7B:
            return KvShape(num_layers=28, num_kv_heads=8, head_dim=128, seq_len=seq_len)
        if self is ModelProfile.LLAMA3_8B:
            return KvShape(num_layers=32, num_kv_heads=8, head_dim=128, seq_len=seq_len)
        if self is ModelProfile.GEMMA4_27B:
            return KvShape(num_layers=46, num_kv_heads=8, head_dim=128, seq_len=seq_len)
        return KvShape(num_layers=64, num_kv_heads=8, head_dim=128, seq_len=seq_len)

    def model_hash(self) -> bytes:
        return model_hash_for(self.value)

    @classmethod
    def parse(cls, value: str) -> ModelProfile:
        norm = value.strip().lower()
        aliases = {
            "tiny": cls.TINY,
            "qwen3-1.7b": cls.QWEN3_1_7B,
            "qwen3_1_7b": cls.QWEN3_1_7B,
            "llama-8b": cls.LLAMA3_8B,
            "llama3-8b": cls.LLAMA3_8B,
            "gemma4-27b": cls.GEMMA4_27B,
            "qwen4-32b": cls.QWEN4_32B,
            "qwen3-32b": cls.QWEN4_32B,
            "qwen-32b": cls.QWEN4_32B,
        }
        if norm not in aliases:
            raise CodecError(f"unknown model profile '{value}'")
        return aliases[norm]


def model_hash_for(model_name: str) -> bytes:
    """Deterministic SHA-256 fingerprint matching Rust ``ModelProfile::model_hash``."""
    return hashlib.sha256(b"magnitude-kv-model-v1:" + model_name.encode("utf-8")).digest()


def _align_up(value: int, align: int = SLAB_ALIGN) -> int:
    rem = value % align
    return value if rem == 0 else value + (align - rem)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@dataclass(frozen=True)
class KvShape:
    """Dimensions of a full KV-cache snapshot ``(L, H_kv, S, D)``."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    seq_len: int

    def validate(
        self,
        encoding: KvEncoding,
        *,
        fp16_k_layers: int | None = None,
    ) -> int:
        if (
            self.num_layers <= 0
            or self.num_kv_heads <= 0
            or self.head_dim <= 0
            or self.seq_len <= 0
        ):
            raise CodecError("num_layers, num_kv_heads, head_dim, and seq_len must all be > 0")
        if self.num_layers > MAX_NUM_LAYERS:
            raise CodecError(
                f"num_layers ({self.num_layers}) exceeds max allowed {MAX_NUM_LAYERS}"
            )
        if self.num_kv_heads > MAX_NUM_KV_HEADS:
            raise CodecError(
                f"num_kv_heads ({self.num_kv_heads}) exceeds max allowed {MAX_NUM_KV_HEADS}"
            )
        if self.seq_len > MAX_SEQ_LEN:
            raise CodecError(f"seq_len ({self.seq_len}) exceeds max allowed {MAX_SEQ_LEN}")
        if self.head_dim > MAX_HEAD_DIM:
            raise CodecError(f"head_dim ({self.head_dim}) exceeds max allowed {MAX_HEAD_DIM}")
        eff_fp16_layers = 0
        if encoding is KvEncoding.AFFINE_K8V4:
            if self.head_dim % AFFINE_GROUP_SIZE != 0:
                raise CodecError(
                    f"AffineK8V4 requires head_dim divisible by {AFFINE_GROUP_SIZE}, "
                    f"got {self.head_dim}"
                )
        elif encoding in (KvEncoding.ROTATED_K4V4, KvEncoding.ROTATED_K4V4_L01_FP16):
            if self.head_dim % 2 != 0 or not _is_power_of_two(self.head_dim):
                raise CodecError(
                    f"{encoding.cli_name} requires even power-of-2 head_dim, got {self.head_dim}"
                )
            if (
                self.head_dim > MAX_ROTATED_HEAD_DIM
                or self.head_dim * self.head_dim * 4 > MAX_HADAMARD_MATRIX_BYTES
            ):
                raise CodecError(
                    f"{encoding.cli_name} head_dim ({self.head_dim}) exceeds max rotated "
                    f"head_dim {MAX_ROTATED_HEAD_DIM} (Hadamard matrix cap "
                    f"{MAX_HADAMARD_MATRIX_BYTES} bytes)"
                )
            if encoding is KvEncoding.ROTATED_K4V4_L01_FP16:
                eff_fp16_layers = (
                    DEFAULT_FP16_K_LAYERS if fp16_k_layers is None else fp16_k_layers
                )
                if eff_fp16_layers < 0 or eff_fp16_layers > 255:
                    raise CodecError(f"fp16_k_layers must be in 0..255, got {eff_fp16_layers}")
                if eff_fp16_layers > self.num_layers:
                    raise CodecError(
                        f"fp16_k_layers ({eff_fp16_layers}) exceeds num_layers ({self.num_layers})"
                    )
        elif encoding in _SUB3BIT_KV_BITS:
            if self.head_dim < MIN_SUB3BIT_HEAD_DIM or not _is_power_of_two(self.head_dim):
                raise CodecError(
                    f"{encoding.cli_name} requires power-of-2 head_dim >= "
                    f"{MIN_SUB3BIT_HEAD_DIM}, got {self.head_dim}"
                )
            if self.head_dim > MAX_ROTATED_HEAD_DIM:
                raise CodecError(
                    f"{encoding.cli_name} head_dim ({self.head_dim}) exceeds max rotated "
                    f"head_dim {MAX_ROTATED_HEAD_DIM}"
                )
        return eff_fp16_layers

    def dense_bytes(self) -> int:
        """Dense FP16 K+V payload size in bytes (excluding frame header)."""
        return 2 * self.num_layers * self.num_kv_heads * self.seq_len * self.head_dim * 2

    def slab_sizes(
        self,
        encoding: KvEncoding,
        *,
        fp16_k_layers: int | None = None,
    ) -> tuple[int, int, int, int]:
        """Return ``(key_len, value_len, meta_len, effective_fp16_k_layers)``."""
        eff = self.validate(encoding, fp16_k_layers=fp16_k_layers)
        vecs = self.num_layers * self.num_kv_heads * self.seq_len
        d = self.head_dim

        if encoding is KvEncoding.DENSE_FP16:
            plane = vecs * d * 2
            return plane, plane, 0, 0
        if encoding is KvEncoding.AFFINE_K8V4:
            groups = d // AFFINE_GROUP_SIZE
            return vecs * d, vecs * (d // 2), vecs * groups * 8, 0
        if encoding is KvEncoding.ROTATED_K4V4:
            half = vecs * (d // 2)
            return half, half, vecs * 6, 0
        if encoding in _SUB3BIT_KV_BITS:
            k_bits, v_bits = _SUB3BIT_KV_BITS[encoding]
            # Per-vector FP16 scales for K and V (4 B/vec) plus FP16 per-(layer, kv_head) mu_k.
            mu_k_bytes = self.num_layers * self.num_kv_heads * d * 2
            return vecs * (d * k_bits // 8), vecs * (d * v_bits // 8), vecs * 4 + mu_k_bytes, 0

        # RotatedK4V4_L01Fp16: first `eff` layers K in raw FP16, remaining K rotated 4-bit.
        k_fp16_vecs = eff * self.num_kv_heads * self.seq_len
        k_rot4_vecs = (self.num_layers - eff) * self.num_kv_heads * self.seq_len
        key_len = k_fp16_vecs * d * 2 + k_rot4_vecs * (d // 2)
        value_len = vecs * (d // 2)
        meta_len = k_rot4_vecs * 2 + vecs * 4
        return key_len, value_len, meta_len, eff

    def layout(
        self,
        encoding: KvEncoding,
        *,
        fp16_k_layers: int | None = None,
    ) -> SlabLayout:
        key_len, value_len, meta_len, eff = self.slab_sizes(encoding, fp16_k_layers=fp16_k_layers)
        key_offset = HEADER_LEN
        value_offset = _align_up(key_offset + key_len)
        meta_offset = _align_up(value_offset + value_len)
        total_frame_len = _align_up(meta_offset + meta_len)
        return SlabLayout(
            key_offset=key_offset,
            key_len=key_len,
            value_offset=value_offset,
            value_len=value_len,
            meta_offset=meta_offset,
            meta_len=meta_len,
            total_frame_len=total_frame_len,
            fp16_k_layers=eff,
        )


@dataclass(frozen=True)
class SlabLayout:
    """64-byte aligned offsets and sizes inside a ``MAGKV01\\0`` or ``MAGKV02\\0`` frame."""

    key_offset: int
    key_len: int
    value_offset: int
    value_len: int
    meta_offset: int
    meta_len: int
    total_frame_len: int
    fp16_k_layers: int = 0


@dataclass(frozen=True)
class KvSnapshotHeader:
    """Parsed wire header for either ``MAGKV01\\0`` or ``MAGKV02\\0``."""

    magic: bytes
    schema_version: int
    encoding: KvEncoding
    model_hash: bytes
    shape: KvShape
    key_offset: int
    key_len: int
    value_offset: int
    value_len: int
    meta_offset: int
    meta_len: int
    total_frame_len: int
    group_size: int
    flags: int
    checksum_mode: ChecksumMode
    fp16_k_layers: int
    crc32c: int
    sha256: bytes

    @property
    def payload_bytes(self) -> int:
        return self.key_len + self.value_len + self.meta_len

    @property
    def compression_ratio(self) -> float:
        return self.shape.dense_bytes() / self.total_frame_len

    @property
    def sha256_hex(self) -> str:
        return self.sha256.hex()


@dataclass(frozen=True)
class KvSnapshotView:
    """Zero-copy validated view over an encoded snapshot frame."""

    header: KvSnapshotHeader
    raw: memoryview
    key_slab: memoryview
    value_slab: memoryview
    meta_slab: memoryview


@dataclass(frozen=True)
class KvTensors:
    """Decoded KV cache with shape ``(num_layers, num_kv_heads, seq_len, head_dim)``."""

    keys: NDArray[np.float16]
    values: NDArray[np.float16]

    @property
    def shape(self) -> KvShape:
        if self.keys.ndim != 4 or self.values.shape != self.keys.shape:
            raise CodecError(
                f"expected matching 4D (L, H_kv, S, D) K/V arrays, got "
                f"{self.keys.shape} and {self.values.shape}"
            )
        layers, heads, seq_len, head_dim = self.keys.shape
        return KvShape(num_layers=layers, num_kv_heads=heads, head_dim=head_dim, seq_len=seq_len)

    def to_layer_tuples(self) -> list[tuple[NDArray[np.float16], NDArray[np.float16]]]:
        return [(self.keys[i], self.values[i]) for i in range(self.keys.shape[0])]


@dataclass(frozen=True)
class KvChunkMeta:
    """Validated metadata describing one layer-group ``MAGKV02\\0`` chunk frame."""

    request_id: str
    chunk_index: int
    chunk_count: int
    layer_start: int
    layer_count: int
    total_num_layers: int
    total_seq_len: int
    num_kv_heads: int
    head_dim: int
    encoding: KvEncoding
    model_hash: bytes
    global_fp16_k_layers: int
    crc32c: int


@dataclass(frozen=True)
class KvChunk:
    """One self-contained ``MAGKV02\\0`` layer-group chunk frame with metadata."""

    meta: KvChunkMeta
    frame: bytes


@functools.lru_cache(maxsize=16)
def splitmix64_signs(head_dim: int, seed: int = RHT_SIGN_SEED) -> NDArray[np.float32]:
    """Deterministic SplitMix64 ``{+1, -1}`` sign vector matching ``rht.rs``."""
    if head_dim <= 0 or head_dim > MAX_HEAD_DIM:
        raise CodecError(
            f"splitmix64_signs head_dim must be in 1..{MAX_HEAD_DIM}, got {head_dim}"
        )
    state = seed & 0xFFFFFFFFFFFFFFFF
    out = np.empty(head_dim, dtype=np.float32)
    mask = 0xFFFFFFFFFFFFFFFF
    for i in range(head_dim):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = z ^ (z >> 31)
        out[i] = 1.0 if (z & 1) == 0 else -1.0
    return out


@functools.lru_cache(maxsize=8)
def hadamard_matrix(head_dim: int) -> NDArray[np.float32]:
    """Normalized symmetric Sylvester Walsh-Hadamard matrix ``H_D / sqrt(D)``."""
    if not _is_power_of_two(head_dim):
        raise CodecError(f"RotatedK4V4 requires power-of-2 head_dim, got {head_dim}")
    if (
        head_dim > MAX_ROTATED_HEAD_DIM
        or head_dim * head_dim * 4 > MAX_HADAMARD_MATRIX_BYTES
    ):
        raise CodecError(
            f"RotatedK4V4 head_dim ({head_dim}) exceeds max rotated head_dim "
            f"{MAX_ROTATED_HEAD_DIM} (Hadamard matrix cap {MAX_HADAMARD_MATRIX_BYTES} bytes)"
        )
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < head_dim:
        top = np.concatenate([h, h], axis=1)
        bot = np.concatenate([h, -h], axis=1)
        h = np.concatenate([top, bot], axis=0)
    return h / np.float32(math.sqrt(head_dim))


def _estimate_decode_working_bytes(
    shape: KvShape,
    encoding: KvEncoding,
    fp16_k_layers: int,
) -> int:
    """Upper-bound decoded FP16 outputs plus worst-case Hadamard matrix allocation."""
    dense = shape.dense_bytes()
    if encoding in (KvEncoding.ROTATED_K4V4, KvEncoding.ROTATED_K4V4_L01_FP16):
        k_rot_layers = (
            shape.num_layers
            if encoding is KvEncoding.ROTATED_K4V4
            else max(0, shape.num_layers - fp16_k_layers)
        )
        # Include D x D float32 Hadamard matrix when rotated layers are present.
        hadamard_bytes = shape.head_dim * shape.head_dim * 4 if k_rot_layers > 0 else 0
        return dense + hadamard_bytes
    if encoding in _SUB3BIT_KV_BITS:
        return dense + shape.head_dim * shape.head_dim * 4
    return dense


def _clamp_fp16_f32(arr: NDArray[Any]) -> NDArray[np.float32]:
    f32 = np.asarray(arr, dtype=np.float32)
    f32 = np.nan_to_num(f32, nan=0.0, posinf=float(FP16_MAX), neginf=-float(FP16_MAX))
    return np.clip(f32, -FP16_MAX, FP16_MAX)


def _pack_u4(codes: NDArray[np.uint8]) -> bytes:
    flat = codes.reshape(-1, 2)
    packed = (flat[:, 0] & np.uint8(0x0F)) | ((flat[:, 1] & np.uint8(0x0F)) << np.uint8(4))
    return packed.tobytes()


def _unpack_u4(buf: bytes | memoryview, count: int) -> NDArray[np.uint8]:
    raw = np.frombuffer(buf, dtype=np.uint8)
    out = np.empty((raw.size, 2), dtype=np.uint8)
    out[:, 0] = raw & np.uint8(0x0F)
    out[:, 1] = (raw >> np.uint8(4)) & np.uint8(0x0F)
    return out.reshape(-1)[:count]


def _affine_quantize(
    arr: NDArray[Any],
    *,
    group_size: int,
    levels: int,
) -> tuple[NDArray[np.uint8], NDArray[np.float16]]:
    """Per-group affine quantization with FP16 ``+-65504`` clamp & 1-ULP overflow guard.

    Returns ``(codes_uint8, meta_f16)`` where ``meta_f16`` packs ``(scale, zero)``
    as the last dimension of size 2.
    """
    f32 = _clamp_fp16_f32(arr)
    grouped = f32.reshape(*f32.shape[:-1], f32.shape[-1] // group_size, group_size)
    vmin = grouped.min(axis=-1, keepdims=True)
    vmax = grouped.max(axis=-1, keepdims=True)
    span = vmax - vmin

    zero_f16 = np.clip(vmin, -FP16_MAX, FP16_MAX).astype(np.float16)
    zero_f32 = zero_f16.astype(np.float32)

    raw_scale = np.where(span > 0.0, span / np.float32(levels), np.float32(0.0))
    scale_f16 = raw_scale.astype(np.float16)

    # 1-ULP overflow guard: ensure zero_f16 + levels * scale_f16 remains finite within FP16 range.
    for _ in range(4):
        recon_hi = zero_f32 + np.float32(levels) * scale_f16.astype(np.float32)
        overflow = (~np.isfinite(recon_hi)) | (recon_hi > FP16_MAX)
        if not np.any(overflow):
            break
        stepped = np.nextafter(scale_f16, np.float16(0.0))
        scale_f16 = np.where(overflow, stepped, scale_f16)

    # If a group is still constant or scale underflowed to 0, encode codes=0 cleanly.
    scale_f32 = scale_f16.astype(np.float32)
    active = (span > 0.0) & (scale_f32 > 0.0)
    safe_scale = np.where(active, scale_f32, np.float32(1.0))
    q = np.where(active, np.rint((grouped - zero_f32) / safe_scale), np.float32(0.0))
    codes = np.clip(q, 0.0, float(levels)).astype(np.uint8).reshape(f32.shape)
    meta = np.stack([scale_f16[..., 0], zero_f16[..., 0]], axis=-1).astype(np.float16)
    return codes, meta


def _affine_dequantize(
    codes: NDArray[np.uint8],
    meta_f16: NDArray[np.float16],
    *,
    group_size: int,
) -> NDArray[np.float16]:
    orig_shape = codes.shape
    c_grp = codes.astype(np.float32).reshape(
        *orig_shape[:-1], orig_shape[-1] // group_size, group_size
    )
    scale = meta_f16[..., 0:1].astype(np.float32)
    zero = meta_f16[..., 1:2].astype(np.float32)
    out = zero + c_grp * scale
    return np.clip(out, -FP16_MAX, FP16_MAX).reshape(orig_shape).astype(np.float16)


def _rotated_k4_quantize(
    keys: NDArray[Any],
    *,
    seed: int = RHT_SIGN_SEED,
) -> tuple[bytes, bytes]:
    """Rotate K via SplitMix64 RHT + Sylvester H_D/sqrt(D), quantize with 16-level Lloyd-Max."""
    head_dim = keys.shape[-1]
    signs = splitmix64_signs(head_dim, seed)
    h = hadamard_matrix(head_dim)
    x = _clamp_fp16_f32(keys)
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True))
    rms_f16 = np.clip(rms, 0.0, FP16_MAX).astype(np.float16)
    rms_f32 = rms_f16.astype(np.float32)

    active = rms_f32 > 0.0
    safe_rms = np.where(active, rms_f32, np.float32(1.0))
    rotated = (x * signs) @ h
    z = np.where(active, rotated / safe_rms, np.float32(0.0))
    codes = np.searchsorted(_LLOYD_MAX_MIDPOINTS, z, side="right").astype(np.uint8)
    return _pack_u4(codes), rms_f16.reshape(-1).tobytes()


def _rotated_k4_dequantize(
    packed_k: bytes | memoryview,
    rms_bytes: bytes | memoryview,
    shape: tuple[int, int, int, int],
    *,
    seed: int = RHT_SIGN_SEED,
) -> NDArray[np.float16]:
    layers, heads, seq_len, head_dim = shape
    count = layers * heads * seq_len * head_dim
    if count == 0:
        return np.empty(shape, dtype=np.float16)
    signs = splitmix64_signs(head_dim, seed)
    h = hadamard_matrix(head_dim)
    codes = _unpack_u4(packed_k, count).reshape(shape)
    rms = np.frombuffer(rms_bytes, dtype=np.float16).reshape(layers, heads, seq_len, 1)
    z_hat = LLOYD_MAX_4BIT_N01[codes]
    x_rot = z_hat * rms.astype(np.float32)
    x_hat = (x_rot @ h) * signs
    return np.clip(x_hat, -FP16_MAX, FP16_MAX).astype(np.float16)


def _pack_sub3bit_codes(codes: NDArray[np.uint8], bits: int) -> bytes:
    """Pack ``(n, D)`` 2- or 3-bit codes, one contiguous record per vector.

    Record layout: ``D/4`` bytes holding code bits 0..1 (element ``i`` in byte
    ``i // 4`` at bit ``2 * (i % 4)``), followed for 3-bit codes by ``D/8``
    bytes holding code bit 2 (element ``i`` in byte ``i // 8`` at bit ``i % 8``).
    """
    n, head_dim = codes.shape
    low = (codes & np.uint8(3)).reshape(n, head_dim // 4, 4)
    plane2 = (
        low[..., 0]
        | (low[..., 1] << np.uint8(2))
        | (low[..., 2] << np.uint8(4))
        | (low[..., 3] << np.uint8(6))
    )
    if bits == 2:
        return plane2.tobytes()
    plane1 = np.packbits(codes >> np.uint8(2), axis=-1, bitorder="little")
    return np.concatenate([plane2, plane1], axis=-1).tobytes()


def _unpack_sub3bit_codes(
    buf: bytes | memoryview,
    n: int,
    head_dim: int,
    bits: int,
) -> NDArray[np.uint8]:
    """Inverse of :func:`_pack_sub3bit_codes`; returns ``(n, D)`` code indices."""
    raw = np.frombuffer(buf, dtype=np.uint8).reshape(n, head_dim * bits // 8)
    plane2 = raw[:, : head_dim // 4]
    codes = np.empty((n, head_dim), dtype=np.uint8)
    for lane in range(4):
        codes[:, lane::4] = (plane2 >> np.uint8(2 * lane)) & np.uint8(3)
    if bits == 3:
        msb = np.unpackbits(raw[:, head_dim // 4 :], axis=-1, bitorder="little")
        codes |= msb << np.uint8(2)
    return codes


def _center_keys(layer_keys: NDArray[Any]) -> tuple[NDArray[np.float32], NDArray[np.float16]]:
    """Center one layer ``(H_kv, S, D)`` by its FP16 per-head token mean ``mu_k``.

    Returns ``(k_centered_f32, mu_k_fp16)`` where ``mu_k_fp16`` has shape
    ``(H_kv, D)`` and ``k_centered_f32 = K - mu_k_fp16`` in float32, so the
    exact FP16 mean carried on the wire is what was subtracted before rotation.
    """
    f32 = _clamp_fp16_f32(layer_keys)
    mu_f64 = f32.mean(axis=1, dtype=np.float64)
    mu_fp16 = np.clip(mu_f64, -float(FP16_MAX), float(FP16_MAX)).astype(np.float16)
    centered = f32 - mu_fp16[:, None, :].astype(np.float32)
    return centered, mu_fp16


def _lloyd_max_rotated_quantize(
    x: NDArray[np.float32],
    *,
    bits: int,
    unbiased: bool,
) -> tuple[bytes, bytes]:
    """Rotate and quantize finite ``(..., D)`` vectors to ``(packed_codes, fp16_scales)``.

    ``unbiased=True`` selects ``||x||^2 / <x_rot, c>``; otherwise the L2
    scale ``<x_rot, c> / ||c||^2``. Zero-norm vectors get scale ``0``.
    """
    head_dim = x.shape[-1]
    centroids = _LLOYD_MAX_BY_BITS[bits]
    midpoints = (centroids[:-1] + centroids[1:]) * np.float32(0.5)
    flat = x.reshape(-1, head_dim)
    rot = ((flat * splitmix64_signs(head_dim)) @ hadamard_matrix(head_dim)).astype(np.float64)
    rms = np.sqrt(np.mean(rot * rot, axis=-1))
    nonzero = rms > 0.0
    z = rot / np.where(nonzero, rms, 1.0)[:, None]
    codes = np.searchsorted(midpoints, z, side="right").astype(np.uint8)
    c = centroids.astype(np.float64)[codes]
    zc = np.sum(z * c, axis=-1)
    num = np.sum(z * z, axis=-1) if unbiased else zc
    den = zc if unbiased else np.sum(c * c, axis=-1)
    active = nonzero & (den > np.finfo(np.float32).eps)
    scale = np.where(active, rms * num / np.where(active, den, 1.0), 0.0)
    scale_f16 = np.clip(scale, 0.0, float(FP16_MAX)).astype(np.float16)
    return _pack_sub3bit_codes(codes, bits), scale_f16.tobytes()


def _lloyd_max_rotated_dequantize(
    packed: bytes | memoryview,
    scales: NDArray[np.float16],
    *,
    head_dim: int,
    bits: int,
    clip: bool = True,
) -> NDArray[np.float32]:
    """Reconstruct ``(n, D)`` vectors from packed codes and validated FP16 scales."""
    codes = _unpack_sub3bit_codes(packed, scales.size, head_dim, bits)
    x_rot = _LLOYD_MAX_BY_BITS[bits][codes] * scales.astype(np.float32)[:, None]
    out: NDArray[np.float32] = np.asarray(
        (x_rot @ hadamard_matrix(head_dim)) * splitmix64_signs(head_dim), dtype=np.float32
    )
    return np.clip(out, -FP16_MAX, FP16_MAX) if clip else out


def _encode_sub3bit_slabs(
    keys: NDArray[Any],
    values: NDArray[Any],
    encoding: KvEncoding,
) -> tuple[bytes, bytes, bytes]:
    """Encode layer by layer so float temporaries stay bounded to one layer.

    Metadata slab layout (little-endian FP16):
    1. ``k_scales``: ``(L, H_kv, S)`` per-vector key scales (``2 * L * H_kv * S`` B)
    2. ``v_scales``: ``(L, H_kv, S)`` per-vector value scales (``2 * L * H_kv * S`` B)
    3. ``mu_k``: ``(L, H_kv, D)`` per-layer, per-head key means (``2 * L * H_kv * D`` B)
    """
    k_bits, v_bits = _SUB3BIT_KV_BITS[encoding]
    k_codes: list[bytes] = []
    v_codes: list[bytes] = []
    k_scales: list[bytes] = []
    v_scales: list[bytes] = []
    mu_ks: list[bytes] = []
    for layer in range(keys.shape[0]):
        k_centered, mu_k_f16 = _center_keys(keys[layer])
        kc, ks = _lloyd_max_rotated_quantize(k_centered, bits=k_bits, unbiased=True)
        vc, vs = _lloyd_max_rotated_quantize(
            _clamp_fp16_f32(values[layer]), bits=v_bits, unbiased=False
        )
        k_codes.append(kc)
        k_scales.append(ks)
        v_codes.append(vc)
        v_scales.append(vs)
        mu_ks.append(np.ascontiguousarray(mu_k_f16, dtype=np.float16).tobytes())
    return b"".join(k_codes), b"".join(v_codes), b"".join(k_scales + v_scales + mu_ks)


def _decode_sub3bit_slabs(
    encoding: KvEncoding,
    shape: KvShape,
    key_slab: bytes | memoryview,
    value_slab: bytes | memoryview,
    meta_slab: bytes | memoryview,
) -> KvTensors:
    k_bits, v_bits = _SUB3BIT_KV_BITS[encoding]
    per_layer = shape.num_kv_heads * shape.seq_len
    total_vecs = shape.num_layers * per_layer
    scales_bytes = total_vecs * 4
    mu_bytes = shape.num_layers * shape.num_kv_heads * shape.head_dim * 2
    if len(meta_slab) != scales_bytes + mu_bytes:
        raise CodecError(
            f"{encoding.cli_name} meta slab length mismatch: "
            f"expected {scales_bytes + mu_bytes}, got {len(meta_slab)}"
        )
    scales = np.frombuffer(meta_slab[:scales_bytes], dtype=np.float16)
    if not np.all(np.isfinite(scales)) or np.any(scales < 0):
        raise CodecError(f"{encoding.cli_name} meta slab holds a non-finite or negative scale")
    mu_k = np.frombuffer(meta_slab[scales_bytes:], dtype=np.float16).reshape(
        shape.num_layers, shape.num_kv_heads, 1, shape.head_dim
    )
    if not np.all(np.isfinite(mu_k)):
        raise CodecError(f"{encoding.cli_name} meta slab holds a non-finite key mean (mu_k)")
    layer_shape = (shape.num_kv_heads, shape.seq_len, shape.head_dim)
    k_scales = scales[:total_vecs]
    v_scales = scales[total_vecs:]
    k_stride = per_layer * (shape.head_dim * k_bits // 8)
    v_stride = per_layer * (shape.head_dim * v_bits // 8)
    keys = np.empty((shape.num_layers, *layer_shape), dtype=np.float16)
    values = np.empty_like(keys)
    for layer in range(shape.num_layers):
        vec = slice(layer * per_layer, (layer + 1) * per_layer)
        k_centered_hat = _lloyd_max_rotated_dequantize(
            key_slab[layer * k_stride : (layer + 1) * k_stride],
            k_scales[vec],
            head_dim=shape.head_dim,
            bits=k_bits,
            clip=False,
        ).reshape(layer_shape)
        keys[layer] = np.clip(
            k_centered_hat + mu_k[layer].astype(np.float32),
            -FP16_MAX,
            FP16_MAX,
        )
        values[layer] = _lloyd_max_rotated_dequantize(
            value_slab[layer * v_stride : (layer + 1) * v_stride],
            v_scales[vec],
            head_dim=shape.head_dim,
            bits=v_bits,
        ).reshape(layer_shape)
    return KvTensors(keys=keys, values=values)


def encode_slabs(
    keys: NDArray[Any],
    values: NDArray[Any],
    encoding: KvEncoding,
    *,
    fp16_k_layers: int | None = None,
) -> tuple[KvShape, bytes, bytes, bytes, int]:
    """Quantize K/V arrays into raw ``(shape, key_slab, value_slab, meta_slab, fp16_k_layers)``."""
    k_arr = np.asarray(keys)
    v_arr = np.asarray(values)
    if k_arr.ndim != 4 or v_arr.shape != k_arr.shape:
        raise CodecError(
            f"expected matching 4D (L, H_kv, S, D) arrays, got {k_arr.shape} and {v_arr.shape}"
        )
    layers, heads, seq_len, head_dim = k_arr.shape
    shape = KvShape(num_layers=layers, num_kv_heads=heads, head_dim=head_dim, seq_len=seq_len)
    eff = shape.validate(encoding, fp16_k_layers=fp16_k_layers)

    if encoding is KvEncoding.DENSE_FP16:
        k_fp16 = np.ascontiguousarray(_clamp_fp16_f32(k_arr), dtype=np.float16)
        v_fp16 = np.ascontiguousarray(_clamp_fp16_f32(v_arr), dtype=np.float16)
        return shape, k_fp16.tobytes(), v_fp16.tobytes(), b"", 0

    if encoding is KvEncoding.AFFINE_K8V4:
        k_codes, k_meta = _affine_quantize(k_arr, group_size=AFFINE_GROUP_SIZE, levels=255)
        v_codes, v_meta = _affine_quantize(v_arr, group_size=AFFINE_GROUP_SIZE, levels=15)
        k_meta_b = np.ascontiguousarray(k_meta, dtype=np.float16).tobytes()
        v_meta_b = np.ascontiguousarray(v_meta, dtype=np.float16).tobytes()
        meta_bytes = k_meta_b + v_meta_b
        return shape, k_codes.tobytes(), _pack_u4(v_codes), meta_bytes, 0

    if encoding is KvEncoding.ROTATED_K4V4:
        k_bytes, k_rms_bytes = _rotated_k4_quantize(k_arr)
        v_codes, v_meta = _affine_quantize(v_arr, group_size=head_dim, levels=15)
        meta_bytes = k_rms_bytes + np.ascontiguousarray(v_meta, dtype=np.float16).tobytes()
        return shape, k_bytes, _pack_u4(v_codes), meta_bytes, 0

    if encoding in _SUB3BIT_KV_BITS:
        k_bytes, v_bytes, meta_bytes = _encode_sub3bit_slabs(k_arr, v_arr, encoding)
        return shape, k_bytes, v_bytes, meta_bytes, 0

    # RotatedK4V4_L01Fp16: exact lossless FP16 K for layers [0..eff), rotated K4 for [eff..L).
    k_fp16_part = np.ascontiguousarray(_clamp_fp16_f32(k_arr[:eff]), dtype=np.float16).tobytes()
    k_rot_bytes, k_rms_bytes = (
        _rotated_k4_quantize(k_arr[eff:]) if eff < layers else (b"", b"")
    )
    v_codes, v_meta = _affine_quantize(v_arr, group_size=head_dim, levels=15)
    meta_bytes = k_rms_bytes + np.ascontiguousarray(v_meta, dtype=np.float16).tobytes()
    return shape, k_fp16_part + k_rot_bytes, _pack_u4(v_codes), meta_bytes, eff


def decode_slabs(
    header: KvSnapshotHeader,
    key_slab: bytes | memoryview,
    value_slab: bytes | memoryview,
    meta_slab: bytes | memoryview,
    *,
    max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
) -> KvTensors:
    """Reconstruct FP16 K/V tensors ``(L, H_kv, S, D)`` from validated wire slabs."""
    if max_decoded_bytes <= 0:
        raise CodecError(f"max_decoded_bytes must be > 0, got {max_decoded_bytes}")
    s = header.shape
    eff_arg = (
        header.fp16_k_layers if header.encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else None
    )
    expected_layout = s.layout(header.encoding, fp16_k_layers=eff_arg)
    if (
        len(key_slab) != expected_layout.key_len
        or len(value_slab) != expected_layout.value_len
        or len(meta_slab) != expected_layout.meta_len
    ):
        raise CodecError("slab lengths do not match validated header geometry")
    est_bytes = _estimate_decode_working_bytes(
        s, header.encoding, expected_layout.fp16_k_layers
    )
    if est_bytes > max_decoded_bytes:
        raise CodecError(
            f"decoded working memory estimate ({est_bytes} bytes) exceeds cap "
            f"({max_decoded_bytes} bytes)"
        )
    full_shape = (s.num_layers, s.num_kv_heads, s.seq_len, s.head_dim)
    vecs = s.num_layers * s.num_kv_heads * s.seq_len
    elem_count = vecs * s.head_dim

    if header.encoding is KvEncoding.DENSE_FP16:
        keys = np.frombuffer(key_slab, dtype=np.float16).reshape(full_shape).copy()
        values = np.frombuffer(value_slab, dtype=np.float16).reshape(full_shape).copy()
        return KvTensors(keys=keys, values=values)

    if header.encoding is KvEncoding.AFFINE_K8V4:
        groups = s.head_dim // AFFINE_GROUP_SIZE
        half_meta = vecs * groups * 4
        k_meta = np.frombuffer(meta_slab[:half_meta], dtype=np.float16).reshape(
            s.num_layers, s.num_kv_heads, s.seq_len, groups, 2
        )
        v_meta = np.frombuffer(meta_slab[half_meta:], dtype=np.float16).reshape(
            s.num_layers, s.num_kv_heads, s.seq_len, groups, 2
        )
        k_codes = np.frombuffer(key_slab, dtype=np.uint8).reshape(full_shape)
        v_codes = _unpack_u4(value_slab, elem_count).reshape(full_shape)
        keys = _affine_dequantize(k_codes, k_meta, group_size=AFFINE_GROUP_SIZE)
        values = _affine_dequantize(v_codes, v_meta, group_size=AFFINE_GROUP_SIZE)
        return KvTensors(keys=keys, values=values)

    if header.encoding is KvEncoding.ROTATED_K4V4:
        k_rms_len = vecs * 2
        keys = _rotated_k4_dequantize(key_slab, meta_slab[:k_rms_len], full_shape)
        v_meta = np.frombuffer(meta_slab[k_rms_len:], dtype=np.float16).reshape(
            s.num_layers, s.num_kv_heads, s.seq_len, 1, 2
        )
        v_codes = _unpack_u4(value_slab, elem_count).reshape(full_shape)
        values = _affine_dequantize(v_codes, v_meta, group_size=s.head_dim)
        return KvTensors(keys=keys, values=values)

    if header.encoding in _SUB3BIT_KV_BITS:
        return _decode_sub3bit_slabs(header.encoding, s, key_slab, value_slab, meta_slab)

    # RotatedK4V4_L01Fp16
    eff = header.fp16_k_layers
    k_fp16_bytes = eff * s.num_kv_heads * s.seq_len * s.head_dim * 2
    k_rot_layers = s.num_layers - eff
    k_rms_len = k_rot_layers * s.num_kv_heads * s.seq_len * 2

    k_parts: list[NDArray[np.float16]] = []
    if eff > 0:
        k_exact = (
            np.frombuffer(key_slab[:k_fp16_bytes], dtype=np.float16)
            .reshape(eff, s.num_kv_heads, s.seq_len, s.head_dim)
            .copy()
        )
        k_parts.append(k_exact)
    if k_rot_layers > 0:
        k_rot = _rotated_k4_dequantize(
            key_slab[k_fp16_bytes:],
            meta_slab[:k_rms_len],
            (k_rot_layers, s.num_kv_heads, s.seq_len, s.head_dim),
        )
        k_parts.append(k_rot)
    keys = np.concatenate(k_parts, axis=0) if len(k_parts) > 1 else k_parts[0]

    v_meta = np.frombuffer(meta_slab[k_rms_len:], dtype=np.float16).reshape(
        s.num_layers, s.num_kv_heads, s.seq_len, 1, 2
    )
    v_codes = _unpack_u4(value_slab, elem_count).reshape(full_shape)
    values = _affine_dequantize(v_codes, v_meta, group_size=s.head_dim)
    return KvTensors(keys=keys, values=values)


def _compute_v1_sha256(frame: bytes | bytearray | memoryview) -> bytes:
    mv = memoryview(frame)
    h = hashlib.sha256()
    h.update(mv[:_OFF_DIGEST])
    h.update(mv[_OFF_RESERVED:HEADER_LEN])
    h.update(mv[HEADER_LEN:])
    return h.digest()


def _compute_v2_crc32c(frame: bytes | bytearray | memoryview) -> int:
    mv = memoryview(frame)
    return crc32c_parts((mv[:_OFF_DIGEST], mv[_OFF_RESERVED:HEADER_LEN], mv[HEADER_LEN:]))


def _require_schema_for(encoding: KvEncoding, wire_version: int) -> None:
    if wire_version == SCHEMA_V1 and encoding.requires_schema_v2:
        name = (
            "RotatedK4V4_L01Fp16"
            if encoding is KvEncoding.ROTATED_K4V4_L01_FP16
            else encoding.cli_name
        )
        raise CodecError(f"MAGKV01 does not support {name}; use wire_version=2")


def pack_frame_from_slabs(
    encoding: KvEncoding,
    model_hash: bytes,
    shape: KvShape,
    key_slab: bytes,
    value_slab: bytes,
    meta_slab: bytes,
    *,
    wire_version: int = SCHEMA_V2,
    checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
    fp16_k_layers: int | None = None,
    allow_unverified: bool = False,
) -> bytes:
    """Pack raw slabs into a 64-byte-aligned ``MAGKV01\\0`` or ``MAGKV02\\0`` frame."""
    if len(model_hash) != 32:
        raise CodecError(f"model_hash must be 32 bytes, got {len(model_hash)}")
    if wire_version == SCHEMA_V1 and encoding is KvEncoding.ROTATED_K4V4_L01_FP16:
        raise CodecError("MAGKV01 does not support RotatedK4V4_L01Fp16; use wire_version=2")
    if wire_version not in (SCHEMA_V1, SCHEMA_V2):
        raise CodecError(f"unsupported wire_version: {wire_version}")
    _require_schema_for(encoding, wire_version)
    if wire_version == SCHEMA_V2 and checksum_mode is ChecksumMode.NONE and not allow_unverified:
        raise CodecError(
            "MAGKV02 ChecksumMode.NONE is disallowed by default; "
            "pass allow_unverified=True to opt in"
        )

    layout = shape.layout(encoding, fp16_k_layers=fp16_k_layers)
    if len(key_slab) != layout.key_len:
        raise CodecError(
            f"key slab length mismatch: expected {layout.key_len}, got {len(key_slab)}"
        )
    if len(value_slab) != layout.value_len:
        raise CodecError(
            f"value slab length mismatch: expected {layout.value_len}, got {len(value_slab)}"
        )
    if len(meta_slab) != layout.meta_len:
        raise CodecError(
            f"meta slab length mismatch: expected {layout.meta_len}, got {len(meta_slab)}"
        )

    buf = bytearray(layout.total_frame_len)
    magic = MAGIC_V1 if wire_version == SCHEMA_V1 else MAGIC_V2
    if wire_version == SCHEMA_V1:
        flags = 0
    else:
        flags = (int(checksum_mode) & _V2_CHECKSUM_MASK) | (
            (layout.fp16_k_layers & _V2_FP16_LAYERS_MASK) << _V2_FP16_LAYERS_SHIFT
        )

    buf[_OFF_MAGIC : _OFF_MAGIC + 8] = magic
    struct.pack_into("<II", buf, _OFF_VERSION, wire_version, int(encoding))
    buf[_OFF_MODEL_HASH : _OFF_MODEL_HASH + 32] = model_hash
    struct.pack_into(
        "<IIIIQQQQQQQII",
        buf,
        _OFF_NUM_LAYERS,
        shape.num_layers,
        shape.num_kv_heads,
        shape.head_dim,
        shape.seq_len,
        layout.key_offset,
        layout.key_len,
        layout.value_offset,
        layout.value_len,
        layout.meta_offset,
        layout.meta_len,
        layout.total_frame_len,
        encoding.group_size_for(shape.head_dim),
        flags,
    )

    k0 = layout.key_offset
    v0 = layout.value_offset
    m0 = layout.meta_offset
    buf[k0 : k0 + len(key_slab)] = key_slab
    buf[v0 : v0 + len(value_slab)] = value_slab
    if meta_slab:
        buf[m0 : m0 + len(meta_slab)] = meta_slab

    if wire_version == SCHEMA_V1:
        digest = _compute_v1_sha256(buf)
        buf[_OFF_DIGEST : _OFF_DIGEST + 32] = digest
    elif checksum_mode is not ChecksumMode.NONE:
        crc = _compute_v2_crc32c(buf)
        struct.pack_into("<I", buf, _OFF_DIGEST, crc)

    return bytes(buf)


def encode_kv_frame(
    keys: NDArray[Any],
    values: NDArray[Any],
    encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
    *,
    model_id: str = "qwen3-1.7b",
    wire_version: int = SCHEMA_V2,
    checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
    fp16_k_layers: int | None = None,
    allow_unverified: bool = False,
) -> bytes:
    """Encode K/V tensors into a complete ``MAGKV01\\0`` or ``MAGKV02\\0`` wire frame."""
    enc = KvEncoding.parse(encoding)
    _require_schema_for(enc, wire_version)
    if wire_version == SCHEMA_V2 and checksum_mode is ChecksumMode.NONE and not allow_unverified:
        raise CodecError(
            "MAGKV02 ChecksumMode.NONE is disallowed by default; "
            "pass allow_unverified=True to opt in"
        )
    shape, k_slab, v_slab, m_slab, eff = encode_slabs(
        keys, values, enc, fp16_k_layers=fp16_k_layers
    )
    return pack_frame_from_slabs(
        enc,
        model_hash_for(model_id),
        shape,
        k_slab,
        v_slab,
        m_slab,
        wire_version=wire_version,
        checksum_mode=checksum_mode,
        fp16_k_layers=eff if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
        allow_unverified=allow_unverified,
    )


def _validate_digest_hex(digest_hex: str) -> str:
    norm = digest_hex.strip().lower()
    if len(norm) != 64:
        raise CodecError(f"expected_digest_hex must be 64 hex chars, got length {len(norm)}")
    try:
        bytes.fromhex(norm)
    except ValueError as exc:
        raise CodecError("expected_digest_hex contains non-hex characters") from exc
    return norm


def parse_header(
    frame: bytes | bytearray | memoryview,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    allow_unverified: bool = False,
) -> KvSnapshotHeader:
    """Parse and strictly validate a ``MAGKV01\\0`` or ``MAGKV02\\0`` header."""
    if max_frame_bytes <= 0:
        raise CodecError(f"max_frame_bytes must be > 0, got {max_frame_bytes}")
    mv = memoryview(frame)
    if mv.nbytes < HEADER_LEN:
        raise CodecError(f"frame too short: got {mv.nbytes} bytes, need at least {HEADER_LEN}")
    magic = bytes(mv[_OFF_MAGIC : _OFF_MAGIC + 8])
    if magic not in (MAGIC_V1, MAGIC_V2):
        raise CodecError(f"bad MAGKV magic bytes: {magic!r}")

    schema_version, raw_enc = struct.unpack_from("<II", mv, _OFF_VERSION)
    if magic == MAGIC_V1 and schema_version != SCHEMA_V1:
        raise CodecError(f"MAGKV01 magic with unsupported version {schema_version}")
    if magic == MAGIC_V2 and schema_version != SCHEMA_V2:
        raise CodecError(f"MAGKV02 magic with unsupported version {schema_version}")

    try:
        encoding = KvEncoding(raw_enc)
    except ValueError as exc:
        raise CodecError(f"unknown KV encoding id: {raw_enc}") from exc

    if schema_version == SCHEMA_V1 and encoding is KvEncoding.ROTATED_K4V4_L01_FP16:
        raise CodecError("MAGKV01 does not permit encoding id 3 (RotatedK4V4_L01Fp16)")
    if schema_version == SCHEMA_V1 and encoding.requires_schema_v2:
        raise CodecError(f"MAGKV01 does not permit encoding id {raw_enc} ({encoding.cli_name})")

    model_hash = bytes(mv[_OFF_MODEL_HASH : _OFF_MODEL_HASH + 32])
    (
        num_layers,
        num_kv_heads,
        head_dim,
        seq_len,
        key_offset,
        key_len,
        value_offset,
        value_len,
        meta_offset,
        meta_len,
        total_frame_len,
        group_size,
        flags,
    ) = struct.unpack_from("<IIIIQQQQQQQII", mv, _OFF_NUM_LAYERS)

    if any(b != 0 for b in mv[_OFF_RESERVED:HEADER_LEN]):
        raise CodecError("header reserved bytes are non-zero")

    if schema_version == SCHEMA_V1:
        if flags != 0:
            raise CodecError(f"invalid MAGKV01 header flags: 0x{flags:08x} (expected 0)")
        checksum_mode = ChecksumMode.NONE
        fp16_k_layers = 0
        crc = 0
        sha256 = bytes(mv[_OFF_DIGEST : _OFF_DIGEST + 32])
    else:
        if flags & _V2_RESERVED_FLAG_MASK:
            raise CodecError(f"invalid MAGKV02 reserved flag bits set: 0x{flags:08x}")
        checksum_mode = ChecksumMode(flags & _V2_CHECKSUM_MASK)
        fp16_k_layers = (flags >> _V2_FP16_LAYERS_SHIFT) & _V2_FP16_LAYERS_MASK
        if encoding is not KvEncoding.ROTATED_K4V4_L01_FP16 and fp16_k_layers != 0:
            raise CodecError(
                f"fp16_k_layers must be 0 for {encoding.cli_name}, got {fp16_k_layers}"
            )
        if any(b != 0 for b in mv[_OFF_DIGEST + 4 : _OFF_RESERVED]):
            raise CodecError("MAGKV02 header digest padding bytes [132..160) must be zero")
        crc = struct.unpack_from("<I", mv, _OFF_DIGEST)[0]
        if checksum_mode is ChecksumMode.NONE:
            if crc != 0:
                raise CodecError(
                    f"MAGKV02 checksum bytes [128..132) must be zero when checksum_mode=NONE "
                    f"(got 0x{crc:08x})"
                )
            if not allow_unverified:
                raise CodecError(
                    "MAGKV02 ChecksumMode.NONE is disallowed by default; "
                    "pass allow_unverified=True to opt in"
                )
        sha256 = b""

    shape = KvShape(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
    )
    expected_layout = shape.layout(
        encoding,
        fp16_k_layers=fp16_k_layers if encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
    )
    if expected_layout.total_frame_len > max_frame_bytes:
        raise CodecError(
            f"frame size {expected_layout.total_frame_len} exceeds max_frame_bytes "
            f"({max_frame_bytes})"
        )

    expected_group = encoding.group_size_for(head_dim)
    if group_size != expected_group:
        raise CodecError(
            f"invalid group_size {group_size} for {encoding.cli_name} (expected {expected_group})"
        )

    if (
        key_offset != expected_layout.key_offset
        or key_len != expected_layout.key_len
        or value_offset != expected_layout.value_offset
        or value_len != expected_layout.value_len
        or meta_offset != expected_layout.meta_offset
        or meta_len != expected_layout.meta_len
        or total_frame_len != expected_layout.total_frame_len
    ):
        raise CodecError("header slab layout does not match canonical 64-byte aligned geometry")

    return KvSnapshotHeader(
        magic=magic,
        schema_version=schema_version,
        encoding=encoding,
        model_hash=model_hash,
        shape=shape,
        key_offset=key_offset,
        key_len=key_len,
        value_offset=value_offset,
        value_len=value_len,
        meta_offset=meta_offset,
        meta_len=meta_len,
        total_frame_len=total_frame_len,
        group_size=group_size,
        flags=flags,
        checksum_mode=checksum_mode,
        fp16_k_layers=fp16_k_layers,
        crc32c=crc,
        sha256=sha256,
    )


def _check_zero_padding(mv: memoryview, start: int, end: int) -> None:
    if end > start:
        expected = bytes(end - start)
        if mv[start:end].tobytes() != expected:
            raise CodecError(f"non-zero padding byte in range [{start}, {end})")


def decode_view(
    frame: bytes | bytearray | memoryview,
    *,
    verify_checksum: bool = True,
    allow_unverified: bool = False,
    expected_digest_hex: str | None = None,
    allow_unverified_async_digest: bool = False,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> KvSnapshotView:
    """Zero-copy decode and integrity check of a ``MAGKV01\\0`` or ``MAGKV02\\0`` frame."""
    mv = memoryview(frame)
    header = parse_header(
        mv,
        max_frame_bytes=max_frame_bytes,
        allow_unverified=allow_unverified,
    )
    if mv.nbytes != header.total_frame_len:
        raise CodecError(
            f"frame length mismatch: header declares {header.total_frame_len} bytes, "
            f"buffer has {mv.nbytes}"
        )

    k0, k1 = header.key_offset, header.key_offset + header.key_len
    v0, v1 = header.value_offset, header.value_offset + header.value_len
    m0, m1 = header.meta_offset, header.meta_offset + header.meta_len
    _check_zero_padding(mv, k1, v0)
    _check_zero_padding(mv, v1, m0)
    _check_zero_padding(mv, m1, mv.nbytes)

    if verify_checksum:
        if header.schema_version == SCHEMA_V1:
            if expected_digest_hex is not None:
                raise CodecError(
                    "expected_digest_hex is only supported for MAGKV02 async digest modes"
                )
            computed_sha = _compute_v1_sha256(mv)
            if not hmac.compare_digest(computed_sha, header.sha256):
                raise CodecError(
                    f"MAGKV01 SHA-256 mismatch: header={header.sha256.hex()}, "
                    f"computed={computed_sha.hex()}"
                )
        elif header.checksum_mode is ChecksumMode.NONE:
            if expected_digest_hex is not None:
                raise CodecError(
                    "expected_digest_hex is only supported for MAGKV02 async digest modes"
                )
            if not allow_unverified:
                raise CodecError(
                    "MAGKV02 ChecksumMode.NONE is disallowed by default; "
                    "pass allow_unverified=True to opt in"
                )
        else:
            computed_crc = _compute_v2_crc32c(mv)
            if computed_crc != header.crc32c:
                raise CodecError(
                    f"MAGKV02 CRC32C mismatch: header=0x{header.crc32c:08x}, "
                    f"computed=0x{computed_crc:08x}"
                )
            if header.checksum_mode in (
                ChecksumMode.CRC32C_ASYNC_SHA256,
                ChecksumMode.CRC32C_ASYNC_BLAKE3,
            ):
                algo: DigestAlgo = (
                    "sha256"
                    if header.checksum_mode is ChecksumMode.CRC32C_ASYNC_SHA256
                    else "blake3"
                )
                if expected_digest_hex is not None:
                    norm_expected = _validate_digest_hex(expected_digest_hex)
                    try:
                        computed_digest = compute_digest_hex(mv, algo)
                    except RuntimeError as exc:
                        raise CodecError(
                            f"MAGKV02 {algo} verification unavailable: {exc}"
                        ) from exc
                    if not hmac.compare_digest(computed_digest, norm_expected):
                        raise CodecError(
                            f"MAGKV02 async {algo} digest mismatch: "
                            f"expected={norm_expected}, computed={computed_digest}"
                        )
                elif not allow_unverified_async_digest:
                    raise CodecError(
                        f"MAGKV02 checksum_mode={header.checksum_mode.name} requires "
                        f"out-of-band {algo} verification; pass expected_digest_hex=... "
                        "or allow_unverified_async_digest=True"
                    )
            elif expected_digest_hex is not None:
                raise CodecError(
                    "expected_digest_hex is only supported for MAGKV02 async digest modes"
                )

    return KvSnapshotView(
        header=header,
        raw=mv,
        key_slab=mv[k0:k1],
        value_slab=mv[v0:v1],
        meta_slab=mv[m0:m1],
    )


def decode_kv_frame(
    frame: bytes | bytearray | memoryview,
    *,
    verify_checksum: bool = True,
    allow_unverified: bool = False,
    expected_digest_hex: str | None = None,
    allow_unverified_async_digest: bool = False,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
) -> tuple[KvSnapshotHeader, KvTensors]:
    """Validate and decode a ``MAGKV01\\0`` or ``MAGKV02\\0`` frame into FP16 K/V tensors."""
    view = decode_view(
        frame,
        verify_checksum=verify_checksum,
        allow_unverified=allow_unverified,
        expected_digest_hex=expected_digest_hex,
        allow_unverified_async_digest=allow_unverified_async_digest,
        max_frame_bytes=max_frame_bytes,
    )
    tensors = decode_slabs(
        view.header,
        view.key_slab,
        view.value_slab,
        view.meta_slab,
        max_decoded_bytes=max_decoded_bytes,
    )
    return view.header, tensors


def _local_fp16_k_layers(
    encoding: KvEncoding,
    global_fp16_k_layers: int,
    layer_start: int,
    layer_count: int,
) -> int:
    if encoding is not KvEncoding.ROTATED_K4V4_L01_FP16:
        return 0
    return max(0, min(layer_count, global_fp16_k_layers - layer_start))


def _validate_request_id(request_id: str) -> bytes:
    if not isinstance(request_id, str):
        raise CodecError("chunk request_id must be a str")
    try:
        raw = request_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CodecError("chunk request_id is not valid UTF-8") from exc
    if not raw or len(raw) > _MAX_CHUNK_REQUEST_ID_BYTES:
        raise CodecError(
            f"chunk request_id byte length must be in 1..{_MAX_CHUNK_REQUEST_ID_BYTES}, "
            f"got {len(raw)}"
        )
    return raw


def plan_kv_chunks(
    shape: KvShape,
    encoding: KvEncoding,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    fp16_k_layers: int | None = None,
) -> list[tuple[int, int, int]]:
    """Plan contiguous ``(layer_start, layer_count, local_fp16_k_layers)`` chunks.

    Returns a single ``[(0, num_layers, eff_fp16)]`` entry whenever the full
    snapshot already fits within ``max_frame_bytes``. Otherwise returns the
    smallest balanced contiguous partition (falling back to greedy minimal
    packing for uneven layer sizes such as ``RotatedK4V4_L01Fp16``) where every
    chunk frame fits strictly within ``max_frame_bytes``.
    """
    if max_frame_bytes < HEADER_LEN:
        raise CodecError(
            f"max_frame_bytes ({max_frame_bytes}) must be >= {HEADER_LEN}"
        )
    eff_global = shape.validate(encoding, fp16_k_layers=fp16_k_layers)
    full_layout = shape.layout(encoding, fp16_k_layers=fp16_k_layers)
    if full_layout.total_frame_len <= max_frame_bytes:
        return [(0, shape.num_layers, eff_global)]

    def _chunk_fits(start: int, count: int) -> bool:
        sub = KvShape(
            num_layers=count,
            num_kv_heads=shape.num_kv_heads,
            head_dim=shape.head_dim,
            seq_len=shape.seq_len,
        )
        local_fp16 = _local_fp16_k_layers(encoding, eff_global, start, count)
        arg = local_fp16 if encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else None
        return sub.layout(encoding, fp16_k_layers=arg).total_frame_len <= max_frame_bytes

    for layer_idx in range(shape.num_layers):
        if not _chunk_fits(layer_idx, 1):
            raise CodecError(
                f"single layer {layer_idx} of shape {shape} ({encoding.cli_name}) "
                f"exceeds max_frame_bytes ({max_frame_bytes})"
            )

    greedy: list[tuple[int, int, int]] = []
    cursor = 0
    while cursor < shape.num_layers:
        count = 1
        while cursor + count + 1 <= shape.num_layers and _chunk_fits(cursor, count + 1):
            count += 1
        greedy.append(
            (cursor, count, _local_fp16_k_layers(encoding, eff_global, cursor, count))
        )
        cursor += count

    num_chunks = len(greedy)
    if num_chunks > MAX_CHUNKS_PER_SNAPSHOT:
        raise CodecError(
            f"chunk plan requires {num_chunks} chunks (max {MAX_CHUNKS_PER_SNAPSHOT})"
        )

    base, rem = divmod(shape.num_layers, num_chunks)
    balanced: list[tuple[int, int, int]] = []
    cursor = 0
    all_fit = True
    for idx in range(num_chunks):
        count = base + (1 if idx < rem else 0)
        if not _chunk_fits(cursor, count):
            all_fit = False
            break
        balanced.append(
            (cursor, count, _local_fp16_k_layers(encoding, eff_global, cursor, count))
        )
        cursor += count
    return balanced if all_fit else greedy


def validate_chunk_meta(
    meta: KvChunkMeta,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> int:
    """Validate chunk descriptor bounds and return expected ``local_fp16_k_layers``."""
    if max_frame_bytes < HEADER_LEN:
        raise CodecError(f"max_frame_bytes ({max_frame_bytes}) must be >= {HEADER_LEN}")
    _validate_request_id(meta.request_id)
    if len(meta.model_hash) != 32:
        raise CodecError(f"chunk model_hash must be 32 bytes, got {len(meta.model_hash)}")
    if meta.chunk_count < 1 or meta.chunk_count > MAX_CHUNKS_PER_SNAPSHOT:
        raise CodecError(
            f"chunk_count ({meta.chunk_count}) must be in 1..{MAX_CHUNKS_PER_SNAPSHOT}"
        )
    if meta.chunk_index < 0 or meta.chunk_index >= meta.chunk_count:
        raise CodecError(
            f"chunk_index ({meta.chunk_index}) out of range for chunk_count={meta.chunk_count}"
        )
    if meta.total_num_layers < 1 or meta.total_num_layers > MAX_NUM_LAYERS:
        raise CodecError(
            f"total_num_layers ({meta.total_num_layers}) must be in 1..{MAX_NUM_LAYERS}"
        )
    if meta.chunk_count > meta.total_num_layers:
        raise CodecError(
            f"chunk_count ({meta.chunk_count}) exceeds total_num_layers ({meta.total_num_layers})"
        )
    if meta.layer_count < 1 or meta.layer_start < 0:
        raise CodecError(
            f"invalid layer range: start={meta.layer_start}, count={meta.layer_count}"
        )
    if meta.layer_start + meta.layer_count > meta.total_num_layers:
        raise CodecError(
            f"chunk layer range [{meta.layer_start}..{meta.layer_start + meta.layer_count}) "
            f"exceeds total_num_layers ({meta.total_num_layers})"
        )
    if meta.encoding is not KvEncoding.ROTATED_K4V4_L01_FP16 and meta.global_fp16_k_layers != 0:
        raise CodecError(
            f"global_fp16_k_layers must be 0 for {meta.encoding.cli_name}, "
            f"got {meta.global_fp16_k_layers}"
        )
    full_shape = KvShape(
        num_layers=meta.total_num_layers,
        num_kv_heads=meta.num_kv_heads,
        head_dim=meta.head_dim,
        seq_len=meta.total_seq_len,
    )
    eff_global = full_shape.validate(
        meta.encoding,
        fp16_k_layers=(
            meta.global_fp16_k_layers
            if meta.encoding is KvEncoding.ROTATED_K4V4_L01_FP16
            else None
        ),
    )
    local_fp16 = _local_fp16_k_layers(
        meta.encoding, eff_global, meta.layer_start, meta.layer_count
    )
    sub_shape = KvShape(
        num_layers=meta.layer_count,
        num_kv_heads=meta.num_kv_heads,
        head_dim=meta.head_dim,
        seq_len=meta.total_seq_len,
    )
    sub_layout = sub_shape.layout(
        meta.encoding,
        fp16_k_layers=local_fp16 if meta.encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
    )
    if sub_layout.total_frame_len > max_frame_bytes:
        raise CodecError(
            f"chunk frame size {sub_layout.total_frame_len} exceeds max_frame_bytes "
            f"({max_frame_bytes})"
        )
    if meta.crc32c < 0 or meta.crc32c > 0xFFFFFFFF:
        raise CodecError(f"chunk crc32c out of uint32 range: {meta.crc32c}")
    return local_fp16


def iter_kv_chunks(
    keys: NDArray[Any],
    values: NDArray[Any],
    encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
    *,
    request_id: str,
    model_id: str = "qwen3-1.7b",
    wire_version: int = SCHEMA_V2,
    checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
    fp16_k_layers: int | None = None,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    allow_unverified: bool = False,
) -> Iterator[KvChunk]:
    """Lazily encode K/V tensors into bounded ``MAGKV02\\0`` layer-group chunks."""
    if wire_version != SCHEMA_V2:
        raise CodecError("multi-chunk KV framing requires MAGKV02 (wire_version=2)")
    _validate_request_id(request_id)
    enc = KvEncoding.parse(encoding)
    k_arr = np.asarray(keys)
    v_arr = np.asarray(values)
    if k_arr.ndim != 4 or v_arr.shape != k_arr.shape:
        raise CodecError(
            f"expected matching 4D (L, H_kv, S, D) arrays, got {k_arr.shape} and {v_arr.shape}"
        )
    layers, heads, seq_len, head_dim = k_arr.shape
    full_shape = KvShape(num_layers=layers, num_kv_heads=heads, head_dim=head_dim, seq_len=seq_len)
    eff_global = full_shape.validate(enc, fp16_k_layers=fp16_k_layers)
    plan = plan_kv_chunks(
        full_shape,
        enc,
        max_frame_bytes=max_frame_bytes,
        fp16_k_layers=eff_global if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
    )
    mhash = model_hash_for(model_id)
    chunk_count = len(plan)
    for idx, (layer_start, layer_count, local_fp16) in enumerate(plan):
        layer_end = layer_start + layer_count
        frame = encode_kv_frame(
            k_arr[layer_start:layer_end],
            v_arr[layer_start:layer_end],
            enc,
            model_id=model_id,
            wire_version=SCHEMA_V2,
            checksum_mode=checksum_mode,
            fp16_k_layers=local_fp16 if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
            allow_unverified=allow_unverified,
        )
        if len(frame) > max_frame_bytes:
            raise CodecError(
                f"encoded chunk {idx}/{chunk_count} size {len(frame)} exceeds "
                f"max_frame_bytes ({max_frame_bytes})"
            )
        meta = KvChunkMeta(
            request_id=request_id,
            chunk_index=idx,
            chunk_count=chunk_count,
            layer_start=layer_start,
            layer_count=layer_count,
            total_num_layers=layers,
            total_seq_len=seq_len,
            num_kv_heads=heads,
            head_dim=head_dim,
            encoding=enc,
            model_hash=mhash,
            global_fp16_k_layers=eff_global,
            crc32c=crc32c(frame),
        )
        yield KvChunk(meta=meta, frame=frame)


def encode_kv_chunks(
    keys: NDArray[Any],
    values: NDArray[Any],
    encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
    *,
    request_id: str,
    model_id: str = "qwen3-1.7b",
    wire_version: int = SCHEMA_V2,
    checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
    fp16_k_layers: int | None = None,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    allow_unverified: bool = False,
) -> list[KvChunk]:
    """Encode K/V tensors into a list of validated ``<= max_frame_bytes`` ``MAGKV02\\0`` chunks."""
    return list(
        iter_kv_chunks(
            keys,
            values,
            encoding,
            request_id=request_id,
            model_id=model_id,
            wire_version=wire_version,
            checksum_mode=checksum_mode,
            fp16_k_layers=fp16_k_layers,
            max_frame_bytes=max_frame_bytes,
            allow_unverified=allow_unverified,
        )
    )


class KvChunkAssembler:
    """Fail-closed streaming reassembler for sequential ``MAGKV02\\0`` layer-group chunks.

    Enforces:
    - per-chunk ``max_frame_bytes`` ceiling (default 256 MiB) before decoding
    - per-chunk raw CRC32C and internal ``MAGKV02\\0`` integrity check
    - matching ``request_id``, ``chunk_count``, geometry, encoding, ``model_hash``,
      ``checksum_mode``, and ``global_fp16_k_layers`` across every chunk
    - strict sequential ``chunk_index`` ordering (rejects duplicates/gaps/reordering)
    - strict contiguous non-overlapping layer coverage ``[0..total_num_layers)``
    - total decoded working-memory cap (``max_decoded_bytes``) before allocation
    """

    def __init__(
        self,
        *,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
        expected_request_id: str | None = None,
        allow_unverified: bool = False,
        allow_unverified_async_digest: bool = False,
    ) -> None:
        if max_frame_bytes < HEADER_LEN:
            raise CodecError(f"max_frame_bytes ({max_frame_bytes}) must be >= {HEADER_LEN}")
        if max_decoded_bytes <= 0:
            raise CodecError(f"max_decoded_bytes must be > 0, got {max_decoded_bytes}")
        if expected_request_id is not None:
            _validate_request_id(expected_request_id)
        self._max_frame_bytes = max_frame_bytes
        self._max_decoded_bytes = max_decoded_bytes
        self._expected_request_id = expected_request_id
        self._allow_unverified = allow_unverified
        self._allow_unverified_async_digest = allow_unverified_async_digest
        self._first_meta: KvChunkMeta | None = None
        self._first_header: KvSnapshotHeader | None = None
        self._next_index = 0
        self._next_layer = 0
        self._total_wire_bytes = 0
        self._chunk_crcs: list[int] = []
        self._out_keys: NDArray[np.float16] | None = None
        self._out_values: NDArray[np.float16] | None = None
        self._failed = False
        self._finalized = False

    @property
    def received_chunks(self) -> int:
        return self._next_index

    @property
    def total_wire_bytes(self) -> int:
        return self._total_wire_bytes

    @property
    def chunk_crc32cs(self) -> tuple[int, ...]:
        return tuple(self._chunk_crcs)

    def add_chunk(
        self,
        meta: KvChunkMeta,
        frame: bytes | bytearray | memoryview,
        *,
        expected_digest_hex: str | None = None,
    ) -> KvSnapshotHeader:
        """Validate and append the next sequential layer-group chunk."""
        if self._failed:
            raise CodecError("assembler is tainted after a previous rejected chunk")
        if self._finalized:
            raise CodecError("assembler has already been finalized")
        try:
            return self._add_chunk_inner(
                meta,
                frame,
                expected_digest_hex=expected_digest_hex,
            )
        except Exception:
            self._failed = True
            self._out_keys = None
            self._out_values = None
            raise

    def _add_chunk_inner(
        self,
        meta: KvChunkMeta,
        frame: bytes | bytearray | memoryview,
        *,
        expected_digest_hex: str | None = None,
    ) -> KvSnapshotHeader:
        mv = memoryview(frame)
        if mv.nbytes < HEADER_LEN or mv.nbytes > self._max_frame_bytes:
            raise CodecError(
                f"chunk frame length {mv.nbytes} out of bounds "
                f"[{HEADER_LEN}, {self._max_frame_bytes}]"
            )
        expected_local_fp16 = validate_chunk_meta(meta, max_frame_bytes=self._max_frame_bytes)
        if self._expected_request_id is not None and meta.request_id != self._expected_request_id:
            raise CodecError(
                f"chunk request_id mismatch: expected={self._expected_request_id!r}, "
                f"got={meta.request_id!r}"
            )
        if meta.chunk_index != self._next_index:
            if meta.chunk_index < self._next_index:
                raise CodecError(
                    f"duplicate or regressed chunk_index {meta.chunk_index} "
                    f"(expected {self._next_index})"
                )
            raise CodecError(
                f"out-of-order or missing chunk: got chunk_index {meta.chunk_index}, "
                f"expected {self._next_index}"
            )
        if meta.layer_start != self._next_layer:
            raise CodecError(
                f"non-contiguous or overlapping layer_start {meta.layer_start} "
                f"(expected {self._next_layer})"
            )

        actual_crc = crc32c(mv)
        if actual_crc != meta.crc32c:
            raise CodecError(
                f"chunk {meta.chunk_index} CRC32C mismatch: "
                f"meta=0x{meta.crc32c:08x}, computed=0x{actual_crc:08x}"
            )

        view = decode_view(
            mv,
            verify_checksum=True,
            allow_unverified=self._allow_unverified,
            expected_digest_hex=expected_digest_hex,
            allow_unverified_async_digest=self._allow_unverified_async_digest,
            max_frame_bytes=self._max_frame_bytes,
        )
        hdr = view.header
        if hdr.schema_version != SCHEMA_V2:
            raise CodecError(
                f"multi-chunk KV frames must use MAGKV02 (got schema v{hdr.schema_version})"
            )
        if hdr.encoding is not meta.encoding:
            raise CodecError(
                f"chunk encoding mismatch: meta={meta.encoding.cli_name}, "
                f"header={hdr.encoding.cli_name}"
            )
        if hdr.model_hash != meta.model_hash:
            raise CodecError("chunk model_hash mismatch between metadata and MAGKV02 header")
        if (
            hdr.shape.num_layers != meta.layer_count
            or hdr.shape.num_kv_heads != meta.num_kv_heads
            or hdr.shape.head_dim != meta.head_dim
            or hdr.shape.seq_len != meta.total_seq_len
        ):
            raise CodecError("chunk geometry mismatch between metadata and MAGKV02 header")
        if hdr.fp16_k_layers != expected_local_fp16:
            raise CodecError(
                f"chunk fp16_k_layers mismatch: expected {expected_local_fp16}, "
                f"header has {hdr.fp16_k_layers}"
            )

        remaining_chunks = meta.chunk_count - (meta.chunk_index + 1)
        remaining_layers = meta.total_num_layers - (meta.layer_start + meta.layer_count)
        if remaining_chunks == 0 and remaining_layers != 0:
            raise CodecError(
                f"final chunk {meta.chunk_index} ends at layer "
                f"{meta.layer_start + meta.layer_count}, missing {remaining_layers} layers"
            )
        if remaining_layers < remaining_chunks:
            raise CodecError(
                f"remaining {remaining_layers} layers cannot fill {remaining_chunks} "
                "remaining chunks"
            )

        if self._first_meta is None:
            full_shape = KvShape(
                num_layers=meta.total_num_layers,
                num_kv_heads=meta.num_kv_heads,
                head_dim=meta.head_dim,
                seq_len=meta.total_seq_len,
            )
            est_bytes = _estimate_decode_working_bytes(
                full_shape,
                meta.encoding,
                meta.global_fp16_k_layers,
            )
            if est_bytes > self._max_decoded_bytes:
                raise CodecError(
                    f"chunked snapshot decoded working memory ({est_bytes} bytes) exceeds "
                    f"max_decoded_bytes ({self._max_decoded_bytes} bytes)"
                )
            self._first_meta = meta
            self._first_header = hdr
            self._expected_request_id = meta.request_id
            full_tuple = (
                meta.total_num_layers,
                meta.num_kv_heads,
                meta.total_seq_len,
                meta.head_dim,
            )
            self._out_keys = np.empty(full_tuple, dtype=np.float16)
            self._out_values = np.empty(full_tuple, dtype=np.float16)
        else:
            first = self._first_meta
            first_hdr = self._first_header
            if first_hdr is None:
                raise CodecError("assembler state is missing the first chunk header")
            if (
                meta.chunk_count != first.chunk_count
                or meta.total_num_layers != first.total_num_layers
                or meta.total_seq_len != first.total_seq_len
                or meta.num_kv_heads != first.num_kv_heads
                or meta.head_dim != first.head_dim
                or meta.encoding is not first.encoding
                or meta.model_hash != first.model_hash
                or meta.global_fp16_k_layers != first.global_fp16_k_layers
                or hdr.checksum_mode is not first_hdr.checksum_mode
            ):
                raise CodecError("chunk header/metadata inconsistent with chunk 0")

        new_wire_total = self._total_wire_bytes + mv.nbytes
        if new_wire_total > meta.chunk_count * self._max_frame_bytes:
            raise CodecError("cumulative chunk wire bytes exceed bounded chunk budget")

        chunk_tensors = decode_slabs(
            hdr,
            view.key_slab,
            view.value_slab,
            view.meta_slab,
            max_decoded_bytes=self._max_decoded_bytes,
        )
        if self._out_keys is None or self._out_values is None:
            raise CodecError("assembler output buffers are not allocated")
        s = meta.layer_start
        e = s + meta.layer_count
        self._out_keys[s:e] = chunk_tensors.keys
        self._out_values[s:e] = chunk_tensors.values

        self._next_index += 1
        self._next_layer = e
        self._total_wire_bytes = new_wire_total
        self._chunk_crcs.append(actual_crc)
        return hdr

    def finalize(self) -> tuple[KvSnapshotHeader, KvTensors]:
        """Verify complete contiguous coverage and return ``(summary_header, tensors)``."""
        if self._failed:
            raise CodecError("cannot finalize tainted chunk assembler")
        if self._finalized:
            raise CodecError("chunk assembler already finalized")
        if self._first_meta is None or self._first_header is None:
            raise CodecError("cannot finalize empty chunk assembler (0 chunks received)")
        first = self._first_meta
        first_hdr = self._first_header
        if self._next_index != first.chunk_count:
            raise CodecError(
                f"incomplete chunk stream: received {self._next_index}/{first.chunk_count} chunks"
            )
        if self._next_layer != first.total_num_layers:
            raise CodecError(
                f"incomplete layer coverage: received {self._next_layer}/{first.total_num_layers}"
            )
        if self._out_keys is None or self._out_values is None:
            raise CodecError("assembler output buffers are not allocated")
        full_shape = KvShape(
            num_layers=first.total_num_layers,
            num_kv_heads=first.num_kv_heads,
            head_dim=first.head_dim,
            seq_len=first.total_seq_len,
        )
        summary_crc = crc32c(b"".join(struct.pack("<I", c) for c in self._chunk_crcs))
        summary = KvSnapshotHeader(
            magic=MAGIC_V2,
            schema_version=SCHEMA_V2,
            encoding=first.encoding,
            model_hash=first.model_hash,
            shape=full_shape,
            key_offset=HEADER_LEN,
            key_len=0,
            value_offset=HEADER_LEN,
            value_len=0,
            meta_offset=HEADER_LEN,
            meta_len=0,
            total_frame_len=self._total_wire_bytes,
            group_size=first.encoding.group_size_for(first.head_dim),
            flags=(int(first_hdr.checksum_mode) & _V2_CHECKSUM_MASK)
            | ((first.global_fp16_k_layers & _V2_FP16_LAYERS_MASK) << _V2_FP16_LAYERS_SHIFT),
            checksum_mode=first_hdr.checksum_mode,
            fp16_k_layers=first.global_fp16_k_layers,
            crc32c=summary_crc,
            sha256=b"",
        )
        out = KvTensors(keys=self._out_keys, values=self._out_values)
        self._out_keys = None
        self._out_values = None
        self._finalized = True
        return summary, out


def kv_quality_metrics(ref: KvTensors, approx: KvTensors) -> dict[str, Any]:
    """Compute K/V cosine similarity, relative L2 RMSE, and per-layer max abs error."""
    rk = ref.keys.astype(np.float64)
    ak = approx.keys.astype(np.float64)
    rv = ref.values.astype(np.float64)
    av = approx.values.astype(np.float64)

    def _cos(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0.0 and nb == 0.0:
            return 1.0
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.sum(a * b, dtype=np.float64) / (na * nb))

    def _rel_rmse(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
        na = float(np.linalg.norm(a))
        return 0.0 if na == 0.0 else float(np.linalg.norm(a - b) / na)

    per_layer_k_max = [
        float(np.max(np.abs(rk[i] - ak[i]))) for i in range(rk.shape[0])
    ]
    return {
        "k_cosine_sim": _cos(rk, ak),
        "v_cosine_sim": _cos(rv, av),
        "k_rel_l2_rmse": _rel_rmse(rk, ak),
        "v_rel_l2_rmse": _rel_rmse(rv, av),
        "k_l01_max_abs_err": max(per_layer_k_max[:2]) if len(per_layer_k_max) >= 2 else 0.0,
        "k_l2plus_max_abs_err": max(per_layer_k_max[2:]) if len(per_layer_k_max) > 2 else 0.0,
    }


def extract_kv_from_cache(past_key_values: Any) -> KvTensors:
    """Extract NumPy FP16 ``KvTensors`` from HF ``DynamicCache`` or tuple-of-(K, V).

    Supports:
    - ``KvTensors`` directly
    - transformers v4.45+ ``DynamicCache`` (``.key_cache``/``.value_cache`` or ``.layers``)
    - legacy tuple/list of ``(key, value)`` tensors (PyTorch or NumPy), batch size 1.
    """
    if isinstance(past_key_values, KvTensors):
        return past_key_values

    pairs: list[tuple[Any, Any]]
    if hasattr(past_key_values, "layers") and past_key_values.layers:
        pairs = [(layer.keys, layer.values) for layer in past_key_values.layers]
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        pairs = list(zip(past_key_values.key_cache, past_key_values.value_cache, strict=True))
    elif isinstance(past_key_values, (list, tuple)):
        pairs = list(past_key_values)
    else:
        raise CodecError(f"unsupported past_key_values type: {type(past_key_values).__name__}")

    def _to_np(x: Any) -> NDArray[np.float16]:
        if hasattr(x, "detach"):
            t = x.detach().cpu()
            # Cast via float32 if bfloat16/unsupported before converting to NumPy float16.
            dtype_name = str(getattr(t, "dtype", ""))
            if "bfloat16" in dtype_name:
                import torch

                t = t.to(dtype=torch.float32)
            elif "float16" not in dtype_name:
                import torch

                t = t.to(dtype=torch.float16)
            arr = t.numpy()
        else:
            arr = np.asarray(x)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3:
            raise CodecError(
                f"expected per-layer (H_kv, S, D) or (1, H_kv, S, D) tensor, got {arr.shape}"
            )
        return np.asarray(arr, dtype=np.float16)

    keys = np.stack([_to_np(k) for k, _ in pairs], axis=0)
    values = np.stack([_to_np(v) for _, v in pairs], axis=0)
    return KvTensors(keys=keys, values=values)


def to_transformers_dynamic_cache(tensors: KvTensors, *, device: str = "cpu") -> Any:
    """Reconstruct a Hugging Face ``DynamicCache`` (lazy-imports ``torch``/``transformers``)."""
    import torch
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for layer_idx in range(tensors.keys.shape[0]):
        k = torch.from_numpy(tensors.keys[layer_idx]).unsqueeze(0).to(
            device=device, dtype=torch.float16
        )
        v = torch.from_numpy(tensors.values[layer_idx]).unsqueeze(0).to(
            device=device, dtype=torch.float16
        )
        cache.update(k, v, layer_idx)
    return cache
