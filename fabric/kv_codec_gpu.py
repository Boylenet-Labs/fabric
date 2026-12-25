# SPDX-License-Identifier: Apache-2.0
"""GPU-accelerated KV-cache codec (PyTorch CUDA + fused Triton ``sm_75+`` kernels).

Provides exact ``MAGKV02\\0`` (and ``MAGKV01\\0`` decode) wire-format compatibility
with :mod:`fabric.kv_codec` and Rust ``mag-roce-kv-bench`` while keeping
``fabric.kv_codec`` strictly NumPy-only and zero-GPU-dependency.

Key optimizations over CPU NumPy encode/decode:
- Extracts ``(L, H_kv, S, D)`` FP16 KV tensors directly on GPU from HF
  ``DynamicCache`` without per-layer CPU round-trips or FP32 host copies.
- ``DenseFp16`` fast-path: on-GPU NaN/Inf sanitize + single contiguous
  pinned-host D2H copy straight into a 64-byte-aligned frame buffer.
- ``AffineK8V4``: fused Triton kernel (or vectorized PyTorch fallback) doing
  per-group min/max, FP16 1-ULP overflow guard, IEEE FP32 rounding, and 4-bit
  nibble packing in registers before a single pinned-host D2H copy.
- ``RotatedK4V4`` / ``RotatedK4V4_L01Fp16``: on-GPU SplitMix64 sign flip +
  butterfly FWHT (Triton) or normalized Sylvester Hadamard matmul (PyTorch),
  exact Layer ``0..eff-1`` FP16 K bypass, 16-level Lloyd-Max 4-bit quantize,
  and nibble packing.
- Direct-to-GPU decode & chunked ``GpuKvChunkAssembler``: validates header,
  padding, CRC32C, and ``max_frame_bytes`` / ``max_decoded_bytes`` caps before
  decoding slabs directly into GPU VRAM and constructing HF ``DynamicCache``
  without any CPU NumPy dequantization or redundant H2D copies.

Sub-3-bit Unbiased-IP encodings (``k3v2`` / ``k2v3`` / ``k2v2``) have **no
Triton or PyTorch kernels**. They run the :mod:`fabric.kv_codec` NumPy reference
on the host (a D2H round-trip on encode, H2D on decode), report backend
``"numpy"``, and reject ``backend="triton"``. They also work without CUDA, and
without PyTorch when given NumPy arrays (decode then returns NumPy arrays).
The bullets above apply to encodings ``0..3`` only.
"""

from __future__ import annotations

import contextlib
import math
import struct
import threading
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from fabric.checksum import ChecksumMode, crc32c, crc32c_parts
from fabric.kv_codec import (
    _LLOYD_MAX_MIDPOINTS,
    _OFF_DIGEST,
    _OFF_MAGIC,
    _OFF_MODEL_HASH,
    _OFF_NUM_LAYERS,
    _OFF_RESERVED,
    _OFF_VERSION,
    _SUB3BIT_KV_BITS,
    _V2_CHECKSUM_MASK,
    _V2_FP16_LAYERS_MASK,
    _V2_FP16_LAYERS_SHIFT,
    AFFINE_GROUP_SIZE,
    DEFAULT_MAX_DECODED_BYTES,
    DEFAULT_MAX_FRAME_BYTES,
    HEADER_LEN,
    LLOYD_MAX_4BIT_N01,
    MAGIC_V1,
    MAGIC_V2,
    SCHEMA_V1,
    SCHEMA_V2,
    CodecError,
    KvChunkMeta,
    KvEncoding,
    KvShape,
    KvSnapshotHeader,
    _compute_v1_sha256,
    _estimate_decode_working_bytes,
    _require_schema_for,
    _validate_request_id,
    decode_slabs,
    decode_view,
    encode_kv_frame,
    encode_slabs,
    hadamard_matrix,
    model_hash_for,
    plan_kv_chunks,
    splitmix64_signs,
    validate_chunk_meta,
)

_FP16_MAX = 65504.0


def has_torch() -> bool:
    """Return True if PyTorch is importable."""
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def has_cuda() -> bool:
    """Return True if PyTorch is installed and a CUDA GPU is available."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def has_triton() -> bool:
    """Return True if Triton is importable."""
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def _resolve_backend(backend: str, device: Any) -> str:
    norm = backend.strip().lower()
    if norm not in ("auto", "triton", "torch"):
        raise CodecError(f"invalid GPU codec backend '{backend}' (expected auto, triton, or torch)")
    is_cuda = getattr(device, "type", "") == "cuda"
    if norm == "triton":
        if not is_cuda:
            raise CodecError("Triton KV codec backend requires a CUDA device")
        if not has_triton():
            raise CodecError("Triton KV codec backend requested but triton is not installed")
        return "triton"
    if norm == "torch":
        return "torch"
    return "triton" if (is_cuda and has_triton()) else "torch"


@dataclass(frozen=True)
class GpuKvTensors:
    """Decoded KV cache living directly on a PyTorch device ``(L, H_kv, S, D)`` FP16."""

    keys: Any  # torch.Tensor float16
    values: Any  # torch.Tensor float16

    @property
    def shape(self) -> KvShape:
        if self.keys.ndim != 4 or tuple(self.values.shape) != tuple(self.keys.shape):
            raise CodecError(
                f"expected matching 4D (L, H_kv, S, D) K/V tensors, got "
                f"{tuple(self.keys.shape)} and {tuple(self.values.shape)}"
            )
        layers, heads, seq_len, head_dim = (int(x) for x in self.keys.shape)
        return KvShape(num_layers=layers, num_kv_heads=heads, head_dim=head_dim, seq_len=seq_len)


@dataclass(frozen=True)
class GpuEncodeTiming:
    """Fine-grained timing receipt for a GPU encode + pack operation."""

    quant_ms: float
    d2h_pack_ms: float
    crc32c_ms: float
    total_ms: float
    backend: str


@dataclass(frozen=True)
class GpuDecodeTiming:
    """Fine-grained timing receipt for a GPU slab H2D + dequant operation."""

    h2d_ms: float
    dequant_ms: float
    total_ms: float
    backend: str


class PinnedFrameBuffer:
    """Reusable pinned host byte buffer supporting zero-copy ``memoryview`` export.

    Safety: Callers owning a slot via :meth:`acquire` MUST overwrite all active
    slab ranges and zero header/padding gaps before exposing bytes on the wire.
    Never share one active slot concurrently across frames.
    """

    def __init__(self, initial_bytes: int = 0) -> None:
        self._lock = threading.Lock()
        self._tensor: Any | None = None
        self._capacity = 0
        if initial_bytes > 0:
            self._ensure(initial_bytes)

    def _ensure(self, num_bytes: int) -> Any:
        import torch

        if self._tensor is None or self._capacity < num_bytes:
            # Allocate exact needed capacity (or keep larger existing allocation).
            pin = bool(torch.cuda.is_available())
            self._tensor = torch.empty(num_bytes, dtype=torch.uint8, pin_memory=pin)
            self._capacity = num_bytes
        return self._tensor[:num_bytes]

    @contextlib.contextmanager
    def acquire(self, num_bytes: int) -> Iterator[Any]:
        """Acquire a contiguous ``uint8`` tensor view of length ``num_bytes``."""
        with self._lock:
            buf = self._ensure(num_bytes)
            yield buf


def _make_triton_kernels() -> dict[str, Any]:
    """Lazily compile Triton kernel definitions (imported only when CUDA+Triton exist)."""
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _affine_quant_k8_kernel(
        x_ptr,
        codes_ptr,
        meta_ptr,
        n_groups,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_idx < n_groups
        d_idx = tl.arange(0, GROUP_SIZE)
        offs = g_idx[:, None] * GROUP_SIZE + d_idx[None, :]
        x = tl.load(x_ptr + offs, mask=g_mask[:, None], other=0.0).to(tl.float32)

        # Sanitize NaN -> 0, clamp [-65504, 65504]
        x = tl.where(x != x, 0.0, x)
        x = tl.minimum(tl.maximum(x, -65504.0), 65504.0)

        vmin = tl.min(x, axis=1)
        vmax = tl.max(x, axis=1)
        span = vmax - vmin

        zero_f16 = tl.minimum(tl.maximum(vmin, -65504.0), 65504.0).to(tl.float16)
        zero_f32 = zero_f16.to(tl.float32)
        raw_scale = tl.where(span > 0.0, tl.div_rn(span, 255.0), 0.0)
        scale_f16 = raw_scale.to(tl.float16)

        for _ in tl.static_range(4):
            recon_hi = zero_f32 + 255.0 * scale_f16.to(tl.float32)
            overflow = (recon_hi != recon_hi) | (recon_hi > 65504.0)
            s_bits = scale_f16.to(tl.uint16, bitcast=True)
            stepped = tl.where(s_bits > 0, s_bits - 1, s_bits).to(tl.float16, bitcast=True)
            scale_f16 = tl.where(overflow, stepped, scale_f16)

        scale_f32 = scale_f16.to(tl.float32)
        active = (span > 0.0) & (scale_f32 > 0.0)
        safe_scale = tl.where(active, scale_f32, 1.0)
        q = tl.where(
            active[:, None],
            libdevice.rint(tl.div_rn(x - zero_f32[:, None], safe_scale[:, None])),
            0.0,
        )
        codes = tl.minimum(tl.maximum(q, 0.0), 255.0).to(tl.uint8)
        tl.store(codes_ptr + offs, codes, mask=g_mask[:, None])
        tl.store(meta_ptr + g_idx * 2, scale_f16, mask=g_mask)
        tl.store(meta_ptr + g_idx * 2 + 1, zero_f16, mask=g_mask)

    @triton.jit
    def _affine_dequant_k8_kernel(
        codes_ptr,
        meta_ptr,
        out_ptr,
        n_groups,
        GROUP_SIZE: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_idx < n_groups
        d_idx = tl.arange(0, GROUP_SIZE)
        offs = g_idx[:, None] * GROUP_SIZE + d_idx[None, :]
        codes = tl.load(codes_ptr + offs, mask=g_mask[:, None], other=0).to(tl.float32)
        scale = tl.load(meta_ptr + g_idx * 2, mask=g_mask, other=0.0).to(tl.float32)
        zero = tl.load(meta_ptr + g_idx * 2 + 1, mask=g_mask, other=0.0).to(tl.float32)
        out = zero[:, None] + codes * scale[:, None]
        out = tl.minimum(tl.maximum(out, -65504.0), 65504.0).to(tl.float16)
        tl.store(out_ptr + offs, out, mask=g_mask[:, None])

    @triton.jit
    def _affine_quant_v4_kernel(
        x_ptr,
        packed_ptr,
        meta_ptr,
        n_groups,
        GROUP_SIZE: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_idx < n_groups
        h_idx = tl.arange(0, HALF_GROUP)
        base = g_idx[:, None] * GROUP_SIZE + h_idx[None, :] * 2
        x0 = tl.load(x_ptr + base, mask=g_mask[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + base + 1, mask=g_mask[:, None], other=0.0).to(tl.float32)

        x0 = tl.where(x0 != x0, 0.0, x0)
        x1 = tl.where(x1 != x1, 0.0, x1)
        x0 = tl.minimum(tl.maximum(x0, -65504.0), 65504.0)
        x1 = tl.minimum(tl.maximum(x1, -65504.0), 65504.0)

        vmin = tl.min(tl.minimum(x0, x1), axis=1)
        vmax = tl.max(tl.maximum(x0, x1), axis=1)
        span = vmax - vmin

        zero_f16 = tl.minimum(tl.maximum(vmin, -65504.0), 65504.0).to(tl.float16)
        zero_f32 = zero_f16.to(tl.float32)
        raw_scale = tl.where(span > 0.0, tl.div_rn(span, 15.0), 0.0)
        scale_f16 = raw_scale.to(tl.float16)

        for _ in tl.static_range(4):
            recon_hi = zero_f32 + 15.0 * scale_f16.to(tl.float32)
            overflow = (recon_hi != recon_hi) | (recon_hi > 65504.0)
            s_bits = scale_f16.to(tl.uint16, bitcast=True)
            stepped = tl.where(s_bits > 0, s_bits - 1, s_bits).to(tl.float16, bitcast=True)
            scale_f16 = tl.where(overflow, stepped, scale_f16)

        scale_f32 = scale_f16.to(tl.float32)
        active = (span > 0.0) & (scale_f32 > 0.0)
        safe_scale = tl.where(active, scale_f32, 1.0)
        q0 = tl.where(
            active[:, None],
            libdevice.rint(tl.div_rn(x0 - zero_f32[:, None], safe_scale[:, None])),
            0.0,
        )
        q1 = tl.where(
            active[:, None],
            libdevice.rint(tl.div_rn(x1 - zero_f32[:, None], safe_scale[:, None])),
            0.0,
        )
        c0 = tl.minimum(tl.maximum(q0, 0.0), 15.0).to(tl.uint8)
        c1 = tl.minimum(tl.maximum(q1, 0.0), 15.0).to(tl.uint8)
        packed = (c0 & 0x0F) | ((c1 & 0x0F) << 4)
        p_offs = g_idx[:, None] * HALF_GROUP + h_idx[None, :]
        tl.store(packed_ptr + p_offs, packed, mask=g_mask[:, None])
        tl.store(meta_ptr + g_idx * 2, scale_f16, mask=g_mask)
        tl.store(meta_ptr + g_idx * 2 + 1, zero_f16, mask=g_mask)

    @triton.jit
    def _affine_dequant_v4_kernel(
        packed_ptr,
        meta_ptr,
        out_ptr,
        n_groups,
        GROUP_SIZE: tl.constexpr,
        HALF_GROUP: tl.constexpr,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_idx = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_idx < n_groups
        h_idx = tl.arange(0, HALF_GROUP)
        p_offs = g_idx[:, None] * HALF_GROUP + h_idx[None, :]
        packed = tl.load(packed_ptr + p_offs, mask=g_mask[:, None], other=0)
        c0 = (packed & 0x0F).to(tl.float32)
        c1 = ((packed >> 4) & 0x0F).to(tl.float32)
        scale = tl.load(meta_ptr + g_idx * 2, mask=g_mask, other=0.0).to(tl.float32)
        zero = tl.load(meta_ptr + g_idx * 2 + 1, mask=g_mask, other=0.0).to(tl.float32)
        o0 = tl.minimum(tl.maximum(zero[:, None] + c0 * scale[:, None], -65504.0), 65504.0).to(
            tl.float16
        )
        o1 = tl.minimum(tl.maximum(zero[:, None] + c1 * scale[:, None], -65504.0), 65504.0).to(
            tl.float16
        )
        base = g_idx[:, None] * GROUP_SIZE + h_idx[None, :] * 2
        tl.store(out_ptr + base, o0, mask=g_mask[:, None])
        tl.store(out_ptr + base + 1, o1, mask=g_mask[:, None])

    @triton.jit
    def _rotated_k4_quant_kernel(
        x_ptr,
        signs_ptr,
        mids_ptr,
        packed_ptr,
        rms_ptr,
        n_vecs,
        INV_SQRT_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        LOG2_D: tl.constexpr,
    ):
        vec_id = tl.program_id(0)
        if vec_id >= n_vecs:
            return
        d_idx = tl.arange(0, HEAD_DIM)
        x = tl.load(x_ptr + vec_id * HEAD_DIM + d_idx).to(tl.float32)
        x = tl.where(x != x, 0.0, x)
        x = tl.minimum(tl.maximum(x, -65504.0), 65504.0)

        rms = libdevice.sqrt(tl.sum(x * x, axis=0) / HEAD_DIM)
        rms_f16 = tl.minimum(tl.maximum(rms, 0.0), 65504.0).to(tl.float16)
        rms_f32 = rms_f16.to(tl.float32)
        active = rms_f32 > 0.0
        safe_rms = tl.where(active, rms_f32, 1.0)

        signs = tl.load(signs_ptr + d_idx)
        w = x * signs
        if LOG2_D > 0:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 2, 2, 1)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 1:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 4, 2, 2)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 2:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 8, 2, 4)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 3:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 16, 2, 8)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 4:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 32, 2, 16)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 5:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 64, 2, 32)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 6:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 128, 2, 64)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 7:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 256, 2, 128)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 8:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 512, 2, 256)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        rotated = w * INV_SQRT_D
        z = tl.where(active, tl.div_rn(rotated, safe_rms), 0.0)

        # Branchless 16-level Lloyd-Max midpoint count == np.searchsorted(mids, z, side="right").
        code = tl.zeros((HEAD_DIM,), dtype=tl.int32)
        for m_i in tl.static_range(15):
            mid = tl.load(mids_ptr + m_i)
            code += (z >= mid).to(tl.int32)

        pair = tl.reshape(code.to(tl.uint8), (HALF_D, 2))
        c0, c1 = tl.split(pair)
        packed = (c0 & 0x0F) | ((c1 & 0x0F) << 4)
        h_idx = tl.arange(0, HALF_D)
        tl.store(packed_ptr + vec_id * HALF_D + h_idx, packed)
        tl.store(rms_ptr + vec_id, rms_f16)

    @triton.jit
    def _rotated_k4_dequant_kernel(
        packed_ptr,
        rms_ptr,
        signs_ptr,
        centroids_ptr,
        out_ptr,
        n_vecs,
        INV_SQRT_D: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        LOG2_D: tl.constexpr,
    ):
        vec_id = tl.program_id(0)
        if vec_id >= n_vecs:
            return
        h_idx = tl.arange(0, HALF_D)
        packed = tl.load(packed_ptr + vec_id * HALF_D + h_idx)
        c0 = (packed & 0x0F).to(tl.int32)
        c1 = ((packed >> 4) & 0x0F).to(tl.int32)
        codes = tl.reshape(tl.join(c0, c1), (HEAD_DIM,))

        z_hat = tl.load(centroids_ptr + codes)
        rms_f32 = tl.load(rms_ptr + vec_id).to(tl.float32)
        w = z_hat * rms_f32
        if LOG2_D > 0:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 2, 2, 1)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 1:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 4, 2, 2)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 2:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 8, 2, 4)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 3:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 16, 2, 8)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 4:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 32, 2, 16)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 5:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 64, 2, 32)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 6:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 128, 2, 64)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 7:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 256, 2, 128)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        if LOG2_D > 8:
            v = tl.permute(tl.reshape(w, (HEAD_DIM // 512, 2, 256)), (0, 2, 1))
            a, b = tl.split(v)
            w = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (HEAD_DIM,))
        x_inv = w * INV_SQRT_D

        d_idx = tl.arange(0, HEAD_DIM)
        signs = tl.load(signs_ptr + d_idx)
        x_hat = tl.minimum(tl.maximum(x_inv * signs, -65504.0), 65504.0).to(tl.float16)
        tl.store(out_ptr + vec_id * HEAD_DIM + d_idx, x_hat)

    return {
        "affine_quant_k8": _affine_quant_k8_kernel,
        "affine_dequant_k8": _affine_dequant_k8_kernel,
        "affine_quant_v4": _affine_quant_v4_kernel,
        "affine_dequant_v4": _affine_dequant_v4_kernel,
        "rotated_k4_quant": _rotated_k4_quant_kernel,
        "rotated_k4_dequant": _rotated_k4_dequant_kernel,
    }


_TRITON_KERNELS_CACHE: dict[str, Any] | None = None
_TRITON_LOCK = threading.Lock()


def _get_triton_kernels() -> dict[str, Any]:
    global _TRITON_KERNELS_CACHE
    if _TRITON_KERNELS_CACHE is None:
        with _TRITON_LOCK:
            if _TRITON_KERNELS_CACHE is None:
                _TRITON_KERNELS_CACHE = _make_triton_kernels()
    return _TRITON_KERNELS_CACHE


# Cache small constant lookup tables on-device keyed by (device_str, ...).
_DEVICE_CONST_CACHE: dict[tuple[Any, ...], Any] = {}
_CONST_LOCK = threading.Lock()


def _cached_signs(head_dim: int, device: Any) -> Any:
    import torch

    key = ("signs", str(device), head_dim)
    with _CONST_LOCK:
        cached = _DEVICE_CONST_CACHE.get(key)
        if cached is None:
            cached = torch.from_numpy(splitmix64_signs(head_dim).copy()).to(
                device=device, dtype=torch.float32
            )
            _DEVICE_CONST_CACHE[key] = cached
        return cached


def _cached_hadamard(head_dim: int, device: Any) -> Any:
    import torch

    key = ("hadamard", str(device), head_dim)
    with _CONST_LOCK:
        cached = _DEVICE_CONST_CACHE.get(key)
        if cached is None:
            cached = torch.from_numpy(hadamard_matrix(head_dim).copy()).to(
                device=device, dtype=torch.float32
            )
            _DEVICE_CONST_CACHE[key] = cached
        return cached


def _cached_centroids(device: Any) -> Any:
    import torch

    key = ("centroids", str(device))
    with _CONST_LOCK:
        cached = _DEVICE_CONST_CACHE.get(key)
        if cached is None:
            cached = torch.from_numpy(LLOYD_MAX_4BIT_N01.copy()).to(
                device=device, dtype=torch.float32
            )
            _DEVICE_CONST_CACHE[key] = cached
        return cached


def _cached_midpoints(device: Any) -> Any:
    import torch

    key = ("midpoints", str(device))
    with _CONST_LOCK:
        cached = _DEVICE_CONST_CACHE.get(key)
        if cached is None:
            cached = torch.from_numpy(_LLOYD_MAX_MIDPOINTS.copy()).to(
                device=device, dtype=torch.float32
            )
            _DEVICE_CONST_CACHE[key] = cached
        return cached


def _block_groups_for(group_size: int, *, is_4bit: bool = False) -> int:
    width = group_size // 2 if is_4bit else group_size
    target = 256
    bg = max(1, target // max(1, width))
    # Keep power-of-2 block count for Triton.
    p = 1
    while p * 2 <= bg:
        p *= 2
    return min(p, 16)


def _sanitize_fp16_gpu(t: Any) -> Any:
    import torch

    if t.dtype == torch.float16:
        # Finite FP16 values are already within [-65504, 65504].
        return torch.nan_to_num(t, nan=0.0, posinf=_FP16_MAX, neginf=-_FP16_MAX).contiguous()
    f32 = t.to(dtype=torch.float32)
    f32 = torch.nan_to_num(f32, nan=0.0, posinf=_FP16_MAX, neginf=-_FP16_MAX)
    return f32.clamp(-_FP16_MAX, _FP16_MAX).to(dtype=torch.float16).contiguous()


def _torch_affine_quantize(
    t: Any,
    *,
    group_size: int,
    levels: int,
) -> tuple[Any, Any]:
    import torch

    f32 = t.to(dtype=torch.float32)
    f32 = torch.nan_to_num(f32, nan=0.0, posinf=_FP16_MAX, neginf=-_FP16_MAX).clamp(
        -_FP16_MAX, _FP16_MAX
    )
    orig_shape = f32.shape
    grouped = f32.reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    vmin = grouped.amin(dim=-1, keepdim=True)
    vmax = grouped.amax(dim=-1, keepdim=True)
    span = vmax - vmin

    zero_f16 = vmin.clamp(-_FP16_MAX, _FP16_MAX).to(dtype=torch.float16)
    zero_f32 = zero_f16.to(dtype=torch.float32)
    raw_scale = torch.where(span > 0.0, span / float(levels), torch.zeros_like(span))
    scale_f16 = raw_scale.to(dtype=torch.float16)
    zeros_h = torch.zeros_like(scale_f16)
    for _ in range(4):
        recon_hi = zero_f32 + float(levels) * scale_f16.to(dtype=torch.float32)
        overflow = (~torch.isfinite(recon_hi)) | (recon_hi > _FP16_MAX)
        if not bool(overflow.any().item()):
            break
        stepped = torch.nextafter(scale_f16, zeros_h)
        scale_f16 = torch.where(overflow, stepped, scale_f16)

    scale_f32 = scale_f16.to(dtype=torch.float32)
    active = (span > 0.0) & (scale_f32 > 0.0)
    safe_scale = torch.where(active, scale_f32, torch.ones_like(scale_f32))
    q = torch.where(
        active,
        torch.round((grouped - zero_f32) / safe_scale),
        torch.zeros_like(grouped),
    )
    codes = q.clamp(0.0, float(levels)).to(dtype=torch.uint8).reshape(orig_shape)
    if levels == 15:
        pair = codes.reshape(-1, 2)
        packed = ((pair[:, 0] & 0x0F) | ((pair[:, 1] & 0x0F) << 4)).contiguous()
    else:
        packed = codes.contiguous()
    meta = torch.stack([scale_f16[..., 0], zero_f16[..., 0]], dim=-1).contiguous()
    return packed, meta


def _torch_affine_dequantize(
    codes_or_packed: Any,
    meta_f16: Any,
    full_shape: tuple[int, int, int, int],
    *,
    group_size: int,
    is_4bit: bool,
) -> Any:
    import torch

    if is_4bit:
        p = codes_or_packed.reshape(-1)
        c0 = p & 0x0F
        c1 = (p >> 4) & 0x0F
        codes = torch.stack([c0, c1], dim=-1).reshape(full_shape).to(dtype=torch.float32)
    else:
        codes = codes_or_packed.reshape(full_shape).to(dtype=torch.float32)
    c_grp = codes.reshape(*full_shape[:-1], full_shape[-1] // group_size, group_size)
    scale = meta_f16[..., 0:1].to(dtype=torch.float32)
    zero = meta_f16[..., 1:2].to(dtype=torch.float32)
    out = (zero + c_grp * scale).clamp(-_FP16_MAX, _FP16_MAX)
    return out.reshape(full_shape).to(dtype=torch.float16).contiguous()


def _triton_affine_quant_k8(t: Any) -> tuple[Any, Any]:
    import torch
    import triton

    flat = t.contiguous().view(-1)
    n_groups = flat.numel() // AFFINE_GROUP_SIZE
    codes = torch.empty(flat.numel(), dtype=torch.uint8, device=t.device)
    meta = torch.empty((n_groups, 2), dtype=torch.float16, device=t.device)
    bg = _block_groups_for(AFFINE_GROUP_SIZE, is_4bit=False)
    grid = (triton.cdiv(n_groups, bg),)
    kernels = _get_triton_kernels()
    kernels["affine_quant_k8"][grid](
        flat,
        codes,
        meta.view(-1),
        n_groups,
        GROUP_SIZE=AFFINE_GROUP_SIZE,
        BLOCK_GROUPS=bg,
        num_warps=4,
    )
    return codes, meta


def _triton_affine_dequant_k8(
    codes: Any,
    meta: Any,
    full_shape: tuple[int, int, int, int],
) -> Any:
    import torch
    import triton

    n_elems = codes.numel()
    n_groups = n_elems // AFFINE_GROUP_SIZE
    out = torch.empty(n_elems, dtype=torch.float16, device=codes.device)
    bg = _block_groups_for(AFFINE_GROUP_SIZE, is_4bit=False)
    grid = (triton.cdiv(n_groups, bg),)
    kernels = _get_triton_kernels()
    kernels["affine_dequant_k8"][grid](
        codes.contiguous().view(-1),
        meta.contiguous().view(-1),
        out,
        n_groups,
        GROUP_SIZE=AFFINE_GROUP_SIZE,
        BLOCK_GROUPS=bg,
        num_warps=4,
    )
    return out.view(full_shape)


def _triton_affine_quant_v4(t: Any, *, group_size: int) -> tuple[Any, Any]:
    import torch
    import triton

    flat = t.contiguous().view(-1)
    n_groups = flat.numel() // group_size
    half_g = group_size // 2
    packed = torch.empty(n_groups * half_g, dtype=torch.uint8, device=t.device)
    meta = torch.empty((n_groups, 2), dtype=torch.float16, device=t.device)
    bg = _block_groups_for(group_size, is_4bit=True)
    grid = (triton.cdiv(n_groups, bg),)
    kernels = _get_triton_kernels()
    kernels["affine_quant_v4"][grid](
        flat,
        packed,
        meta.view(-1),
        n_groups,
        GROUP_SIZE=group_size,
        HALF_GROUP=half_g,
        BLOCK_GROUPS=bg,
        num_warps=4,
    )
    return packed, meta


def _triton_affine_dequant_v4(
    packed: Any,
    meta: Any,
    full_shape: tuple[int, int, int, int],
    *,
    group_size: int,
) -> Any:
    import torch
    import triton

    n_elems = full_shape[0] * full_shape[1] * full_shape[2] * full_shape[3]
    n_groups = n_elems // group_size
    half_g = group_size // 2
    out = torch.empty(n_elems, dtype=torch.float16, device=packed.device)
    bg = _block_groups_for(group_size, is_4bit=True)
    grid = (triton.cdiv(n_groups, bg),)
    kernels = _get_triton_kernels()
    kernels["affine_dequant_v4"][grid](
        packed.contiguous().view(-1),
        meta.contiguous().view(-1),
        out,
        n_groups,
        GROUP_SIZE=group_size,
        HALF_GROUP=half_g,
        BLOCK_GROUPS=bg,
        num_warps=4,
    )
    return out.view(full_shape)


def _torch_rotated_k4_quant(keys: Any) -> tuple[Any, Any]:
    import torch

    head_dim = int(keys.shape[-1])
    signs = _cached_signs(head_dim, keys.device)
    h = _cached_hadamard(head_dim, keys.device)
    mids = _cached_midpoints(keys.device)
    x = keys.to(dtype=torch.float32)
    x = torch.nan_to_num(x, nan=0.0, posinf=_FP16_MAX, neginf=-_FP16_MAX).clamp(
        -_FP16_MAX, _FP16_MAX
    )
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True))
    rms_f16 = rms.clamp(0.0, _FP16_MAX).to(dtype=torch.float16)
    rms_f32 = rms_f16.to(dtype=torch.float32)
    active = rms_f32 > 0.0
    safe_rms = torch.where(active, rms_f32, torch.ones_like(rms_f32))
    rotated = torch.matmul((x * signs).reshape(-1, head_dim), h).reshape(x.shape)
    z = torch.where(active, rotated / safe_rms, torch.zeros_like(rotated))
    codes = torch.bucketize(z, mids, right=True).to(dtype=torch.uint8)
    pair = codes.reshape(-1, 2)
    packed = ((pair[:, 0] & 0x0F) | ((pair[:, 1] & 0x0F) << 4)).contiguous()
    return packed, rms_f16.reshape(-1).contiguous()


def _torch_rotated_k4_dequant(
    packed: Any,
    rms_f16: Any,
    shape: tuple[int, int, int, int],
) -> Any:
    import torch

    layers, heads, seq_len, head_dim = shape
    if layers * heads * seq_len * head_dim == 0:
        return torch.empty(shape, dtype=torch.float16, device=packed.device)
    signs = _cached_signs(head_dim, packed.device)
    h = _cached_hadamard(head_dim, packed.device)
    centroids = _cached_centroids(packed.device)
    p = packed.reshape(-1)
    c0 = p & 0x0F
    c1 = (p >> 4) & 0x0F
    codes = torch.stack([c0, c1], dim=-1).reshape(shape).to(dtype=torch.long)
    z_hat = centroids[codes]
    x_rot = z_hat * rms_f16.reshape(layers, heads, seq_len, 1).to(dtype=torch.float32)
    x_hat = torch.matmul(x_rot.reshape(-1, head_dim), h).reshape(shape) * signs
    return x_hat.clamp(-_FP16_MAX, _FP16_MAX).to(dtype=torch.float16).contiguous()


def _triton_rotated_k4_quant(keys: Any) -> tuple[Any, Any]:
    import torch

    head_dim = int(keys.shape[-1])
    flat = keys.contiguous().view(-1, head_dim)
    n_vecs = int(flat.shape[0])
    half_d = head_dim // 2
    if n_vecs == 0:
        return (
            torch.empty(0, dtype=torch.uint8, device=keys.device),
            torch.empty(0, dtype=torch.float16, device=keys.device),
        )
    signs = _cached_signs(head_dim, keys.device)
    mids = _cached_midpoints(keys.device)
    packed = torch.empty(n_vecs * half_d, dtype=torch.uint8, device=keys.device)
    rms = torch.empty(n_vecs, dtype=torch.float16, device=keys.device)
    log2_d = int(math.log2(head_dim))
    inv_sqrt_d = float(1.0 / math.sqrt(head_dim))
    kernels = _get_triton_kernels()
    num_warps = 1 if head_dim <= 64 else (2 if head_dim <= 256 else 4)
    kernels["rotated_k4_quant"][(n_vecs,)](
        flat,
        signs,
        mids,
        packed,
        rms,
        n_vecs,
        INV_SQRT_D=inv_sqrt_d,
        HEAD_DIM=head_dim,
        HALF_D=half_d,
        LOG2_D=log2_d,
        num_warps=num_warps,
    )
    return packed, rms


def _triton_rotated_k4_dequant(
    packed: Any,
    rms_f16: Any,
    shape: tuple[int, int, int, int],
) -> Any:
    import torch

    layers, heads, seq_len, head_dim = shape
    n_vecs = layers * heads * seq_len
    if n_vecs == 0:
        return torch.empty(shape, dtype=torch.float16, device=packed.device)
    half_d = head_dim // 2
    signs = _cached_signs(head_dim, packed.device)
    centroids = _cached_centroids(packed.device)
    out = torch.empty((n_vecs, head_dim), dtype=torch.float16, device=packed.device)
    log2_d = int(math.log2(head_dim))
    inv_sqrt_d = float(1.0 / math.sqrt(head_dim))
    kernels = _get_triton_kernels()
    num_warps = 1 if head_dim <= 64 else (2 if head_dim <= 256 else 4)
    kernels["rotated_k4_dequant"][(n_vecs,)](
        packed.contiguous().view(-1),
        rms_f16.contiguous().view(-1),
        signs,
        centroids,
        out,
        n_vecs,
        INV_SQRT_D=inv_sqrt_d,
        HEAD_DIM=head_dim,
        HALF_D=half_d,
        LOG2_D=log2_d,
        num_warps=num_warps,
    )
    return out.view(shape)


def _reject_triton_for_sub3bit(encoding: KvEncoding, backend: str) -> None:
    if backend.strip().lower() == "triton":
        raise CodecError(f"no Triton kernel for {encoding.cli_name}; use backend='auto'")


def _sub3bit_device(device: Any) -> Any:
    """Fall back to CPU when a CUDA device is requested but CUDA is unavailable."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def _encode_slabs_tensors(
    keys_t: Any,
    values_t: Any,
    encoding: KvEncoding,
    *,
    fp16_k_layers: int | None = None,
    backend: str = "auto",
) -> tuple[KvShape, list[Any], list[Any], list[Any], int, str]:
    """Encode on-device K/V tensors into lists of contiguous ``uint8`` GPU slab tensors."""
    if keys_t.ndim != 4 or tuple(values_t.shape) != tuple(keys_t.shape):
        raise CodecError(
            f"expected matching 4D (L, H_kv, S, D) tensors, got "
            f"{tuple(keys_t.shape)} and {tuple(values_t.shape)}"
        )
    layers, heads, seq_len, head_dim = (int(x) for x in keys_t.shape)
    shape = KvShape(num_layers=layers, num_kv_heads=heads, head_dim=head_dim, seq_len=seq_len)
    eff = shape.validate(encoding, fp16_k_layers=fp16_k_layers)
    chosen = _resolve_backend(backend, keys_t.device)

    if encoding in _SUB3BIT_KV_BITS:
        import torch

        _reject_triton_for_sub3bit(encoding, backend)
        host = [t.detach().to(dtype=torch.float32).cpu().numpy() for t in (keys_t, values_t)]
        _, k_b, v_b, m_b, _ = encode_slabs(host[0], host[1], encoding)
        slabs = [_slab_to_device(b, keys_t.device) for b in (k_b, v_b, m_b)]
        return shape, [slabs[0]], [slabs[1]], [slabs[2]], 0, "numpy"

    if encoding is KvEncoding.DENSE_FP16:
        k_fp16 = _sanitize_fp16_gpu(keys_t)
        v_fp16 = _sanitize_fp16_gpu(values_t)
        return shape, [k_fp16.view(-1).view(k_fp16.dtype)], [v_fp16.view(-1)], [], 0, "fp16"

    if encoding is KvEncoding.AFFINE_K8V4:
        if chosen == "triton":
            k_codes, k_meta = _triton_affine_quant_k8(keys_t)
            v_packed, v_meta = _triton_affine_quant_v4(values_t, group_size=AFFINE_GROUP_SIZE)
        else:
            k_codes, k_meta = _torch_affine_quantize(
                keys_t, group_size=AFFINE_GROUP_SIZE, levels=255
            )
            v_packed, v_meta = _torch_affine_quantize(
                values_t, group_size=AFFINE_GROUP_SIZE, levels=15
            )
        return shape, [k_codes], [v_packed], [k_meta, v_meta], 0, chosen

    if encoding is KvEncoding.ROTATED_K4V4:
        if chosen == "triton":
            k_packed, k_rms = _triton_rotated_k4_quant(keys_t)
            v_packed, v_meta = _triton_affine_quant_v4(values_t, group_size=head_dim)
        else:
            k_packed, k_rms = _torch_rotated_k4_quant(keys_t)
            v_packed, v_meta = _torch_affine_quantize(values_t, group_size=head_dim, levels=15)
        return shape, [k_packed], [v_packed], [k_rms, v_meta], 0, chosen

    # RotatedK4V4_L01Fp16
    k_parts: list[Any] = []
    m_parts: list[Any] = []
    if eff > 0:
        k_parts.append(_sanitize_fp16_gpu(keys_t[:eff]))
    if eff < layers:
        if chosen == "triton":
            k_rot, k_rms = _triton_rotated_k4_quant(keys_t[eff:])
        else:
            k_rot, k_rms = _torch_rotated_k4_quant(keys_t[eff:])
        k_parts.append(k_rot)
        m_parts.append(k_rms)
    if chosen == "triton":
        v_packed, v_meta = _triton_affine_quant_v4(values_t, group_size=head_dim)
    else:
        v_packed, v_meta = _torch_affine_quantize(values_t, group_size=head_dim, levels=15)
    m_parts.append(v_meta)
    return shape, k_parts, [v_packed], m_parts, eff, chosen


def _write_header_no_digest(
    hdr_mv: memoryview,
    encoding: KvEncoding,
    model_hash: bytes,
    shape: KvShape,
    layout: Any,
    *,
    wire_version: int,
    checksum_mode: ChecksumMode,
) -> None:
    # Zero entire 192-byte header first so digest & reserved regions are strictly clean.
    hdr_mv[:HEADER_LEN] = bytes(HEADER_LEN)
    magic = MAGIC_V1 if wire_version == SCHEMA_V1 else MAGIC_V2
    if wire_version == SCHEMA_V1:
        flags = 0
    else:
        flags = (int(checksum_mode) & _V2_CHECKSUM_MASK) | (
            (layout.fp16_k_layers & _V2_FP16_LAYERS_MASK) << _V2_FP16_LAYERS_SHIFT
        )
    hdr_mv[_OFF_MAGIC : _OFF_MAGIC + 8] = magic
    struct.pack_into("<II", hdr_mv, _OFF_VERSION, wire_version, int(encoding))
    hdr_mv[_OFF_MODEL_HASH : _OFF_MODEL_HASH + 32] = model_hash
    struct.pack_into(
        "<IIIIQQQQQQQII",
        hdr_mv,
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


def _copy_tensor_parts_into(dst_u8: Any, offset: int, parts: list[Any]) -> int:
    import torch

    cur = offset
    for t in parts:
        u8 = t.contiguous().view(-1).view(torch.uint8)
        n = int(u8.numel())
        if n > 0:
            dst_u8[cur : cur + n].copy_(u8, non_blocking=bool(u8.is_cuda and dst_u8.is_pinned()))
            cur += n
    return cur


def _pack_gpu_slabs_into_host(
    dst_u8: Any,
    encoding: KvEncoding,
    model_hash: bytes,
    shape: KvShape,
    k_parts: list[Any],
    v_parts: list[Any],
    m_parts: list[Any],
    *,
    wire_version: int,
    checksum_mode: ChecksumMode,
    fp16_k_layers: int | None,
    allow_unverified: bool,
    sync_cuda: bool,
) -> tuple[memoryview, float, float]:
    """Copy GPU slab tensors into ``dst_u8``, write header + CRC32C, return view & timings."""
    import torch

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
    t_d2h0 = time.perf_counter()
    k_end = _copy_tensor_parts_into(dst_u8, layout.key_offset, k_parts)
    if k_end - layout.key_offset != layout.key_len:
        raise CodecError(
            f"key slab length mismatch: expected {layout.key_len}, "
            f"got {k_end - layout.key_offset}"
        )
    v_end = _copy_tensor_parts_into(dst_u8, layout.value_offset, v_parts)
    if v_end - layout.value_offset != layout.value_len:
        raise CodecError(
            f"value slab length mismatch: expected {layout.value_len}, "
            f"got {v_end - layout.value_offset}"
        )
    m_end = _copy_tensor_parts_into(dst_u8, layout.meta_offset, m_parts)
    if m_end - layout.meta_offset != layout.meta_len:
        raise CodecError(
            f"meta slab length mismatch: expected {layout.meta_len}, "
            f"got {m_end - layout.meta_offset}"
        )

    # Zero only alignment padding gaps (never waste bandwidth zeroing slab interiors).
    if layout.value_offset > k_end:
        dst_u8[k_end : layout.value_offset].zero_()
    if layout.meta_offset > v_end:
        dst_u8[v_end : layout.meta_offset].zero_()
    if layout.total_frame_len > m_end:
        dst_u8[m_end : layout.total_frame_len].zero_()

    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    d2h_pack_ms = (time.perf_counter() - t_d2h0) * 1000.0

    # Zero-copy memoryview backed by dst_u8 (pinned host tensor or CPU tensor).
    host_np = dst_u8[: layout.total_frame_len].numpy()
    mv = memoryview(host_np)
    _write_header_no_digest(
        mv,
        encoding,
        model_hash,
        shape,
        layout,
        wire_version=wire_version,
        checksum_mode=checksum_mode,
    )

    t_crc0 = time.perf_counter()
    if wire_version == SCHEMA_V1:
        digest = _compute_v1_sha256(mv)
        mv[_OFF_DIGEST : _OFF_DIGEST + 32] = digest
    elif checksum_mode is not ChecksumMode.NONE:
        # Compute CRC32C over header[0..128], header[160..192], and payload[192..].
        crc_acc = crc32c_parts((mv[:_OFF_DIGEST], mv[_OFF_RESERVED:HEADER_LEN], mv[HEADER_LEN:]))
        struct.pack_into("<I", mv, _OFF_DIGEST, crc_acc)
    crc_ms = (time.perf_counter() - t_crc0) * 1000.0
    return mv, d2h_pack_ms, crc_ms


def extract_kv_tensors_gpu(
    past_key_values: Any,
    *,
    device: str | None = None,
    layer_start: int | None = None,
    layer_end: int | None = None,
) -> GpuKvTensors:
    """Extract ``(L, H_kv, S, D)`` FP16 KV tensors directly on GPU (zero CPU round-trip)."""
    import torch

    if isinstance(past_key_values, GpuKvTensors):
        k, v = past_key_values.keys, past_key_values.values
        if layer_start is not None or layer_end is not None:
            k = k[layer_start:layer_end]
            v = v[layer_start:layer_end]
        if device is not None and str(k.device) != device:
            k = k.to(device=device, dtype=torch.float16)
            v = v.to(device=device, dtype=torch.float16)
        return GpuKvTensors(keys=k, values=v)

    pairs: list[tuple[Any, Any]]
    if hasattr(past_key_values, "layers") and past_key_values.layers:
        pairs = [(layer.keys, layer.values) for layer in past_key_values.layers]
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        pairs = list(zip(past_key_values.key_cache, past_key_values.value_cache, strict=True))
    elif isinstance(past_key_values, (list, tuple)):
        pairs = list(past_key_values)
    else:
        raise CodecError(f"unsupported past_key_values type: {type(past_key_values).__name__}")

    if layer_start is not None or layer_end is not None:
        pairs = pairs[layer_start:layer_end]
    if not pairs:
        raise CodecError("past_key_values contains 0 layers")

    def _norm(x: Any) -> Any:
        t = x.detach() if hasattr(x, "detach") else torch.as_tensor(x)
        if t.ndim == 4 and t.shape[0] == 1:
            t = t[0]
        if t.ndim != 3:
            raise CodecError(
                f"expected per-layer (H_kv, S, D) or (1, H_kv, S, D) tensor, got {tuple(t.shape)}"
            )
        if device is not None:
            t = t.to(device=device, dtype=torch.float16)
        elif t.dtype != torch.float16:
            t = t.to(dtype=torch.float16)
        return t

    keys = torch.stack([_norm(k) for k, _ in pairs], dim=0).contiguous()
    values = torch.stack([_norm(v) for _, v in pairs], dim=0).contiguous()
    return GpuKvTensors(keys=keys, values=values)


def encode_kv_frame_gpu(
    keys: Any,
    values: Any,
    encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
    *,
    model_id: str = "qwen3-1.7b",
    wire_version: int = SCHEMA_V2,
    checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
    fp16_k_layers: int | None = None,
    allow_unverified: bool = False,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    backend: str = "auto",
    staging_buffer: PinnedFrameBuffer | None = None,
) -> tuple[bytes, GpuEncodeTiming]:
    """Encode on-device K/V tensors into an immutable ``MAGKV01/02`` wire frame."""
    enc = KvEncoding.parse(encoding)
    with encode_kv_frame_view_gpu(
        keys,
        values,
        enc,
        model_id=model_id,
        wire_version=wire_version,
        checksum_mode=checksum_mode,
        fp16_k_layers=fp16_k_layers,
        allow_unverified=allow_unverified,
        max_frame_bytes=max_frame_bytes,
        backend=backend,
        staging_buffer=staging_buffer,
    ) as (mv, timing):
        return mv.tobytes(), timing


@contextlib.contextmanager
def encode_kv_frame_view_gpu(
    keys: Any,
    values: Any,
    encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
    *,
    model_id: str = "qwen3-1.7b",
    wire_version: int = SCHEMA_V2,
    checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
    fp16_k_layers: int | None = None,
    allow_unverified: bool = False,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    backend: str = "auto",
    staging_buffer: PinnedFrameBuffer | None = None,
) -> Iterator[tuple[memoryview, GpuEncodeTiming]]:
    """Zero-copy context manager yielding a pinned ``memoryview`` for immediate send."""
    enc = KvEncoding.parse(encoding)
    _require_schema_for(enc, wire_version)
    if wire_version == SCHEMA_V2 and checksum_mode is ChecksumMode.NONE and not allow_unverified:
        raise CodecError(
            "MAGKV02 ChecksumMode.NONE is disallowed by default; "
            "pass allow_unverified=True to opt in"
        )
    if max_frame_bytes < HEADER_LEN:
        raise CodecError(f"max_frame_bytes ({max_frame_bytes}) must be >= {HEADER_LEN}")

    if keys.ndim != 4 or tuple(values.shape) != tuple(keys.shape):
        raise CodecError(
            f"expected matching 4D (L, H_kv, S, D) tensors, got "
            f"{tuple(keys.shape)} and {tuple(values.shape)}"
        )
    layers, heads, seq_len, head_dim = (int(x) for x in keys.shape)
    shape = KvShape(num_layers=layers, num_kv_heads=heads, head_dim=head_dim, seq_len=seq_len)
    layout = shape.layout(enc, fp16_k_layers=fp16_k_layers)
    if layout.total_frame_len > max_frame_bytes:
        raise CodecError(
            f"encoded frame size {layout.total_frame_len} exceeds max_frame_bytes "
            f"({max_frame_bytes}); use encode_kv_chunks_gpu / send_chunks_gpu"
        )

    if enc in _SUB3BIT_KV_BITS and not hasattr(keys, "detach"):
        # NumPy inputs: pure host path, PyTorch not required.
        _reject_triton_for_sub3bit(enc, backend)
        t_np = time.perf_counter()
        frame = encode_kv_frame(
            keys,
            values,
            enc,
            model_id=model_id,
            wire_version=wire_version,
            checksum_mode=checksum_mode,
            allow_unverified=allow_unverified,
        )
        elapsed_ms = (time.perf_counter() - t_np) * 1000.0
        yield memoryview(frame), GpuEncodeTiming(
            quant_ms=elapsed_ms,
            d2h_pack_ms=0.0,
            crc32c_ms=0.0,
            total_ms=elapsed_ms,
            backend="numpy",
        )
        return

    import torch

    is_cuda = bool(keys.is_cuda)
    t0 = time.perf_counter()
    if is_cuda:
        torch.cuda.synchronize()
    t_q0 = time.perf_counter()
    shape, k_parts, v_parts, m_parts, eff, used_backend = _encode_slabs_tensors(
        keys,
        values,
        enc,
        fp16_k_layers=fp16_k_layers,
        backend=backend,
    )
    if is_cuda:
        torch.cuda.synchronize()
    quant_ms = (time.perf_counter() - t_q0) * 1000.0

    mhash = model_hash_for(model_id)
    if staging_buffer is not None:
        with staging_buffer.acquire(layout.total_frame_len) as dst_u8:
            mv, d2h_pack_ms, crc_ms = _pack_gpu_slabs_into_host(
                dst_u8,
                enc,
                mhash,
                shape,
                k_parts,
                v_parts,
                m_parts,
                wire_version=wire_version,
                checksum_mode=checksum_mode,
                fp16_k_layers=eff if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
                allow_unverified=allow_unverified,
                sync_cuda=is_cuda,
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            yield mv, GpuEncodeTiming(
                quant_ms=quant_ms,
                d2h_pack_ms=d2h_pack_ms,
                crc32c_ms=crc_ms,
                total_ms=total_ms,
                backend=used_backend,
            )
    else:
        dst_u8 = torch.empty(layout.total_frame_len, dtype=torch.uint8, pin_memory=is_cuda)
        mv, d2h_pack_ms, crc_ms = _pack_gpu_slabs_into_host(
            dst_u8,
            enc,
            mhash,
            shape,
            k_parts,
            v_parts,
            m_parts,
            wire_version=wire_version,
            checksum_mode=checksum_mode,
            fp16_k_layers=eff if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
            allow_unverified=allow_unverified,
            sync_cuda=is_cuda,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        yield mv, GpuEncodeTiming(
            quant_ms=quant_ms,
            d2h_pack_ms=d2h_pack_ms,
            crc32c_ms=crc_ms,
            total_ms=total_ms,
            backend=used_backend,
        )


def send_kv_gpu(
    transport: Any,
    request_id: str,
    keys: Any,
    values: Any,
    encoding: KvEncoding | str = KvEncoding.AFFINE_K8V4,
    *,
    model_id: str = "qwen3-1.7b",
    wire_version: int = SCHEMA_V2,
    checksum_mode: ChecksumMode = ChecksumMode.CRC32C,
    fp16_k_layers: int | None = None,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    backend: str = "auto",
    staging_buffer: PinnedFrameBuffer | None = None,
) -> tuple[Any, GpuEncodeTiming, int, int]:
    """Encode GPU K/V (single frame or validated ``<=max_frame_bytes`` chunks) and transmit.

    Reuses a single pinned staging buffer across chunks when supplied so peak
    host memory stays strictly bounded by ``<= max_frame_bytes``.
    Returns ``(receipt, encode_timing, chunk_count, wire_bytes)``.
    """
    from fabric.transport import TransferReceipt, _aggregate_chunk_crc32c, _compute_gbps

    _validate_request_id(request_id)
    enc = KvEncoding.parse(encoding)
    layers, heads, seq_len, head_dim = (int(x) for x in keys.shape)
    full_shape = KvShape(num_layers=layers, num_kv_heads=heads, head_dim=head_dim, seq_len=seq_len)
    eff_global = full_shape.validate(enc, fp16_k_layers=fp16_k_layers)
    plan = plan_kv_chunks(
        full_shape,
        enc,
        max_frame_bytes=max_frame_bytes,
        fp16_k_layers=eff_global if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
    )

    if len(plan) == 1:
        with encode_kv_frame_view_gpu(
            keys,
            values,
            enc,
            model_id=model_id,
            wire_version=wire_version,
            checksum_mode=checksum_mode,
            fp16_k_layers=eff_global if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
            max_frame_bytes=max_frame_bytes,
            backend=backend,
            staging_buffer=staging_buffer,
        ) as (mv, timing):
            wire_bytes = mv.nbytes
            receipt = transport.send_frame(request_id, mv)
        return receipt, timing, 1, wire_bytes

    if wire_version != SCHEMA_V2:
        raise CodecError("multi-chunk KV framing requires MAGKV02 (wire_version=2)")
    mhash = model_hash_for(model_id)
    chunk_count = len(plan)
    tot_quant = 0.0
    tot_d2h = 0.0
    tot_crc = 0.0
    tot_enc = 0.0
    tot_wire = 0
    tot_xfer = 0.0
    tot_send_crc = 0.0
    chunk_crcs: list[int] = []
    used_backend = "unknown"

    # Stream one chunk at a time reusing staging_buffer (zero extra 448 MiB copy!).
    for idx, (layer_start, layer_count, local_fp16) in enumerate(plan):
        layer_end = layer_start + layer_count
        with encode_kv_frame_view_gpu(
            keys[layer_start:layer_end],
            values[layer_start:layer_end],
            enc,
            model_id=model_id,
            wire_version=SCHEMA_V2,
            checksum_mode=checksum_mode,
            fp16_k_layers=local_fp16 if enc is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
            max_frame_bytes=max_frame_bytes,
            backend=backend,
            staging_buffer=staging_buffer,
        ) as (mv, timing):
            tot_quant += timing.quant_ms
            tot_d2h += timing.d2h_pack_ms
            tot_crc += timing.crc32c_ms
            tot_enc += timing.total_ms
            used_backend = timing.backend
            chunk_len = mv.nbytes
            raw_crc = crc32c(mv)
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
                crc32c=raw_crc,
            )
            # Local dataclass-like holder avoids copying mv into bytes for send_chunk.
            chunk_obj = _ZeroCopyChunk(meta=meta, frame=mv)
            rec = transport.send_chunk(chunk_obj)
            tot_wire += chunk_len
            tot_xfer += rec.transfer_ms
            tot_send_crc += rec.crc32c_ms
            chunk_crcs.append(int(rec.crc32c_hex, 16))

    agg_crc = _aggregate_chunk_crc32c(chunk_crcs)
    agg_receipt = TransferReceipt(
        request_id=request_id,
        transport=transport.kind.value,
        wire_bytes=tot_wire,
        transfer_ms=tot_xfer,
        crc32c_ms=tot_send_crc,
        throughput_gbps=_compute_gbps(tot_wire, tot_xfer),
        crc32c_hex=f"{agg_crc:08x}",
        crc32c_ok=True,
        chunk_count=chunk_count,
        chunk_crc32c_hexes=tuple(f"{c:08x}" for c in chunk_crcs),
    )
    agg_timing = GpuEncodeTiming(
        quant_ms=tot_quant,
        d2h_pack_ms=tot_d2h,
        crc32c_ms=tot_crc,
        total_ms=tot_enc,
        backend=used_backend,
    )
    return agg_receipt, agg_timing, chunk_count, tot_wire


@dataclass(frozen=True)
class _ZeroCopyChunk:
    meta: KvChunkMeta
    frame: memoryview


def _slab_to_device(buf: bytes | bytearray | memoryview, device: Any) -> Any:
    import torch

    mv = memoryview(buf)
    if mv.nbytes == 0:
        return torch.empty(0, dtype=torch.uint8, device=device)
    if not mv.c_contiguous:
        mv = memoryview(mv.tobytes())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        host_t = torch.frombuffer(mv, dtype=torch.uint8)
    return host_t.to(device=device, non_blocking=False)


def decode_slabs_gpu(
    header: KvSnapshotHeader,
    key_slab: bytes | bytearray | memoryview,
    value_slab: bytes | bytearray | memoryview,
    meta_slab: bytes | bytearray | memoryview,
    *,
    device: str | Any = "cuda",
    max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    backend: str = "auto",
) -> tuple[GpuKvTensors, GpuDecodeTiming]:
    """Transfer validated wire slabs to ``device`` and decode directly into FP16 KV tensors.

    Sub-3-bit encodings decode on the host with NumPy and then move to ``device``.
    """
    if header.encoding in _SUB3BIT_KV_BITS:
        _reject_triton_for_sub3bit(header.encoding, backend)
        t_np = time.perf_counter()
        host = decode_slabs(
            header,
            memoryview(key_slab),
            memoryview(value_slab),
            memoryview(meta_slab),
            max_decoded_bytes=max_decoded_bytes,
        )
        dequant_np_ms = (time.perf_counter() - t_np) * 1000.0
        keys_np: Any = host.keys
        values_np: Any = host.values
        h2d_np_ms = 0.0
        if has_torch():
            import torch

            dev = _sub3bit_device(device)
            _resolve_backend(backend, dev)
            t_copy = time.perf_counter()
            keys_np = torch.from_numpy(keys_np).to(dev)
            values_np = torch.from_numpy(values_np).to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            h2d_np_ms = (time.perf_counter() - t_copy) * 1000.0
        return (
            GpuKvTensors(keys=keys_np, values=values_np),
            GpuDecodeTiming(
                h2d_ms=h2d_np_ms,
                dequant_ms=dequant_np_ms,
                total_ms=(time.perf_counter() - t_np) * 1000.0,
                backend="numpy",
            ),
        )

    import torch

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
    est_bytes = _estimate_decode_working_bytes(s, header.encoding, expected_layout.fp16_k_layers)
    if est_bytes > max_decoded_bytes:
        raise CodecError(
            f"decoded working memory estimate ({est_bytes} bytes) exceeds cap "
            f"({max_decoded_bytes} bytes)"
        )

    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    chosen = _resolve_backend(backend, dev)
    full_shape = (s.num_layers, s.num_kv_heads, s.seq_len, s.head_dim)
    vecs = s.num_layers * s.num_kv_heads * s.seq_len

    t0 = time.perf_counter()
    t_h0 = time.perf_counter()
    k_dev = _slab_to_device(key_slab, dev)
    v_dev = _slab_to_device(value_slab, dev)
    m_dev = _slab_to_device(meta_slab, dev) if len(meta_slab) > 0 else None
    if is_cuda:
        torch.cuda.synchronize()
    h2d_ms = (time.perf_counter() - t_h0) * 1000.0

    t_d0 = time.perf_counter()
    if header.encoding is KvEncoding.DENSE_FP16:
        keys_out = k_dev.view(torch.float16).view(full_shape).contiguous()
        values_out = v_dev.view(torch.float16).view(full_shape).contiguous()
        used_backend = "fp16"
    elif header.encoding is KvEncoding.AFFINE_K8V4:
        if m_dev is None:
            raise CodecError("AffineK8V4 frame is missing its meta slab")
        groups = s.head_dim // AFFINE_GROUP_SIZE
        half_meta_bytes = vecs * groups * 4
        k_meta = m_dev[:half_meta_bytes].view(torch.float16).view(
            s.num_layers, s.num_kv_heads, s.seq_len, groups, 2
        )
        v_meta = m_dev[half_meta_bytes:].view(torch.float16).view(
            s.num_layers, s.num_kv_heads, s.seq_len, groups, 2
        )
        if chosen == "triton":
            keys_out = _triton_affine_dequant_k8(k_dev, k_meta, full_shape)
            values_out = _triton_affine_dequant_v4(
                v_dev, v_meta, full_shape, group_size=AFFINE_GROUP_SIZE
            )
        else:
            keys_out = _torch_affine_dequantize(
                k_dev, k_meta, full_shape, group_size=AFFINE_GROUP_SIZE, is_4bit=False
            )
            values_out = _torch_affine_dequantize(
                v_dev, v_meta, full_shape, group_size=AFFINE_GROUP_SIZE, is_4bit=True
            )
        used_backend = chosen
    elif header.encoding is KvEncoding.ROTATED_K4V4:
        if m_dev is None:
            raise CodecError("RotatedK4V4 frame is missing its meta slab")
        k_rms_bytes = vecs * 2
        k_rms = m_dev[:k_rms_bytes].view(torch.float16)
        v_meta = m_dev[k_rms_bytes:].view(torch.float16).view(
            s.num_layers, s.num_kv_heads, s.seq_len, 1, 2
        )
        if chosen == "triton":
            keys_out = _triton_rotated_k4_dequant(k_dev, k_rms, full_shape)
            values_out = _triton_affine_dequant_v4(
                v_dev, v_meta, full_shape, group_size=s.head_dim
            )
        else:
            keys_out = _torch_rotated_k4_dequant(k_dev, k_rms, full_shape)
            values_out = _torch_affine_dequantize(
                v_dev, v_meta, full_shape, group_size=s.head_dim, is_4bit=True
            )
        used_backend = chosen
    else:
        # RotatedK4V4_L01Fp16
        if m_dev is None:
            raise CodecError("RotatedK4V4_L01Fp16 frame is missing its meta slab")
        eff = header.fp16_k_layers
        k_fp16_bytes = eff * s.num_kv_heads * s.seq_len * s.head_dim * 2
        k_rot_layers = s.num_layers - eff
        k_rms_bytes = k_rot_layers * s.num_kv_heads * s.seq_len * 2
        k_parts: list[Any] = []
        if eff > 0:
            k_parts.append(
                k_dev[:k_fp16_bytes].view(torch.float16).view(
                    eff, s.num_kv_heads, s.seq_len, s.head_dim
                )
            )
        if k_rot_layers > 0:
            k_rms = m_dev[:k_rms_bytes].view(torch.float16)
            rot_shape = (k_rot_layers, s.num_kv_heads, s.seq_len, s.head_dim)
            if chosen == "triton":
                k_parts.append(_triton_rotated_k4_dequant(k_dev[k_fp16_bytes:], k_rms, rot_shape))
            else:
                k_parts.append(_torch_rotated_k4_dequant(k_dev[k_fp16_bytes:], k_rms, rot_shape))
        keys_out = torch.cat(k_parts, dim=0) if len(k_parts) > 1 else k_parts[0].contiguous()

        v_meta = m_dev[k_rms_bytes:].view(torch.float16).view(
            s.num_layers, s.num_kv_heads, s.seq_len, 1, 2
        )
        if chosen == "triton":
            values_out = _triton_affine_dequant_v4(
                v_dev, v_meta, full_shape, group_size=s.head_dim
            )
        else:
            values_out = _torch_affine_dequantize(
                v_dev, v_meta, full_shape, group_size=s.head_dim, is_4bit=True
            )
        used_backend = chosen

    if is_cuda:
        torch.cuda.synchronize()
    dequant_ms = (time.perf_counter() - t_d0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    return (
        GpuKvTensors(keys=keys_out, values=values_out),
        GpuDecodeTiming(
            h2d_ms=h2d_ms,
            dequant_ms=dequant_ms,
            total_ms=total_ms,
            backend=used_backend,
        ),
    )


def decode_kv_frame_gpu(
    frame: bytes | bytearray | memoryview,
    *,
    device: str | Any = "cuda",
    verify_checksum: bool = True,
    allow_unverified: bool = False,
    expected_digest_hex: str | None = None,
    allow_unverified_async_digest: bool = False,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    backend: str = "auto",
) -> tuple[KvSnapshotHeader, GpuKvTensors, GpuDecodeTiming]:
    """Validate and decode a ``MAGKV01/02`` frame directly into on-device FP16 tensors."""
    view = decode_view(
        frame,
        verify_checksum=verify_checksum,
        allow_unverified=allow_unverified,
        expected_digest_hex=expected_digest_hex,
        allow_unverified_async_digest=allow_unverified_async_digest,
        max_frame_bytes=max_frame_bytes,
    )
    tensors, timing = decode_slabs_gpu(
        view.header,
        view.key_slab,
        view.value_slab,
        view.meta_slab,
        device=device,
        max_decoded_bytes=max_decoded_bytes,
        backend=backend,
    )
    return view.header, tensors, timing


class GpuKvChunkAssembler:
    """Fail-closed streaming reassembler decoding ``MAGKV02\\0`` chunks directly to GPU VRAM."""

    def __init__(
        self,
        *,
        device: str | Any = "cuda",
        backend: str = "auto",
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
        expected_request_id: str | None = None,
        allow_unverified: bool = False,
        allow_unverified_async_digest: bool = False,
    ) -> None:
        import torch

        if max_frame_bytes < HEADER_LEN:
            raise CodecError(f"max_frame_bytes ({max_frame_bytes}) must be >= {HEADER_LEN}")
        if max_decoded_bytes <= 0:
            raise CodecError(f"max_decoded_bytes must be > 0, got {max_decoded_bytes}")
        if expected_request_id is not None:
            _validate_request_id(expected_request_id)
        self._device = torch.device(device)
        self._backend = backend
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
        self._h2d_ms = 0.0
        self._dequant_ms = 0.0
        self._used_backend = backend
        self._out_keys: Any | None = None
        self._out_values: Any | None = None
        self._failed = False
        self._finalized = False

    @property
    def total_wire_bytes(self) -> int:
        return self._total_wire_bytes

    @property
    def chunk_crc32cs(self) -> tuple[int, ...]:
        return tuple(self._chunk_crcs)

    @property
    def h2d_ms(self) -> float:
        return self._h2d_ms

    @property
    def dequant_ms(self) -> float:
        return self._dequant_ms

    @property
    def used_backend(self) -> str:
        return self._used_backend

    def add_chunk(
        self,
        meta: KvChunkMeta,
        frame: bytes | bytearray | memoryview,
        *,
        expected_digest_hex: str | None = None,
    ) -> KvSnapshotHeader:
        if self._failed:
            raise CodecError("assembler is tainted after a previous rejected chunk")
        if self._finalized:
            raise CodecError("assembler has already been finalized")
        try:
            return self._add_chunk_inner(meta, frame, expected_digest_hex=expected_digest_hex)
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
        import torch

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
            raise CodecError("chunk encoding mismatch between metadata and MAGKV02 header")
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
            raise CodecError("chunk fp16_k_layers mismatch between metadata and header")
        remaining_chunks = meta.chunk_count - (meta.chunk_index + 1)
        remaining_layers = meta.total_num_layers - (meta.layer_start + meta.layer_count)
        if remaining_chunks == 0 and remaining_layers != 0:
            raise CodecError(
                f"final chunk {meta.chunk_index} ends at layer "
                f"{meta.layer_start + meta.layer_count}, missing {remaining_layers} layers"
            )
        if remaining_layers < remaining_chunks:
            raise CodecError("remaining layers cannot fill remaining chunks")

        if self._first_meta is None:
            full_shape = KvShape(
                num_layers=meta.total_num_layers,
                num_kv_heads=meta.num_kv_heads,
                head_dim=meta.head_dim,
                seq_len=meta.total_seq_len,
            )
            est_bytes = _estimate_decode_working_bytes(
                full_shape, meta.encoding, meta.global_fp16_k_layers
            )
            if est_bytes > self._max_decoded_bytes:
                raise CodecError(
                    f"chunked snapshot decoded working memory ({est_bytes} bytes) exceeds "
                    f"max_decoded_bytes ({self._max_decoded_bytes} bytes)"
                )
            self._first_meta = meta
            self._first_header = hdr
            self._expected_request_id = meta.request_id
            if meta.encoding in _SUB3BIT_KV_BITS:
                self._device = _sub3bit_device(self._device)
            full_tuple = (
                meta.total_num_layers,
                meta.num_kv_heads,
                meta.total_seq_len,
                meta.head_dim,
            )
            self._out_keys = torch.empty(full_tuple, dtype=torch.float16, device=self._device)
            self._out_values = torch.empty(full_tuple, dtype=torch.float16, device=self._device)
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

        chunk_kv, timing = decode_slabs_gpu(
            hdr,
            view.key_slab,
            view.value_slab,
            view.meta_slab,
            device=self._device,
            max_decoded_bytes=self._max_decoded_bytes,
            backend=self._backend,
        )
        self._h2d_ms += timing.h2d_ms
        self._dequant_ms += timing.dequant_ms
        self._used_backend = timing.backend
        if self._out_keys is None or self._out_values is None:
            raise CodecError("assembler output buffers are not allocated")
        s = meta.layer_start
        e = s + meta.layer_count
        self._out_keys[s:e].copy_(chunk_kv.keys)
        self._out_values[s:e].copy_(chunk_kv.values)
        self._next_index += 1
        self._next_layer = e
        self._total_wire_bytes = new_wire_total
        self._chunk_crcs.append(actual_crc)
        return hdr

    def finalize(self) -> tuple[KvSnapshotHeader, GpuKvTensors]:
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
        out = GpuKvTensors(keys=self._out_keys, values=self._out_values)
        self._out_keys = None
        self._out_values = None
        self._finalized = True
        return summary, out


def to_transformers_dynamic_cache_gpu(tensors: GpuKvTensors) -> Any:
    """Wrap on-GPU ``(L, H_kv, S, D)`` FP16 KV tensors into HF ``DynamicCache`` (zero CPU)."""
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    num_layers = int(tensors.keys.shape[0])
    for layer_idx in range(num_layers):
        k = tensors.keys[layer_idx : layer_idx + 1]
        v = tensors.values[layer_idx : layer_idx + 1]
        cache.update(k, v, layer_idx)
    return cache


def warmup_gpu_codec(
    *,
    device: str = "cuda",
    backend: str = "auto",
    head_dim: int = 128,
    staging_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> tuple[PinnedFrameBuffer, float]:
    """Warm Triton kernels, cached constant tables, and pinned staging buffer before trials."""
    import torch

    t0 = time.perf_counter()
    staging = PinnedFrameBuffer(staging_bytes if torch.cuda.is_available() else 0)
    k = torch.randn((4, 2, 16, head_dim), device=device, dtype=torch.float16)
    v = torch.randn((4, 2, 16, head_dim), device=device, dtype=torch.float16)
    for enc in (
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ):
        with encode_kv_frame_view_gpu(
            k, v, enc, model_id="warmup", backend=backend, staging_buffer=staging
        ) as (mv, _t):
            decode_kv_frame_gpu(mv, device=device, backend=backend)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return staging, (time.perf_counter() - t0) * 1000.0


__all__ = [
    "GpuDecodeTiming",
    "GpuEncodeTiming",
    "GpuKvChunkAssembler",
    "GpuKvTensors",
    "PinnedFrameBuffer",
    "decode_kv_frame_gpu",
    "decode_slabs_gpu",
    "encode_kv_frame_gpu",
    "encode_kv_frame_view_gpu",
    "extract_kv_tensors_gpu",
    "has_cuda",
    "has_torch",
    "has_triton",
    "send_kv_gpu",
    "to_transformers_dynamic_cache_gpu",
    "warmup_gpu_codec",
]
