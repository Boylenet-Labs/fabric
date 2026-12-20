# SPDX-License-Identifier: Apache-2.0
"""Boylenet-Labs/fabric: disaggregated KV-cache serving runtime."""

from fabric.checksum import AsyncDigestVerifier, ChecksumMode, crc32c, crc32c_backend
from fabric.decode_worker import DecodeTelemetry, DecodeWorker, run_disaggregated_loopback
from fabric.kv_codec import (
    DEFAULT_MAX_FRAME_BYTES,
    HEADER_LEN,
    MAGIC_V1,
    MAGIC_V2,
    KvChunk,
    KvChunkAssembler,
    KvChunkMeta,
    KvEncoding,
    KvShape,
    KvSnapshotHeader,
    KvTensors,
    ModelProfile,
    decode_kv_frame,
    decode_view,
    encode_kv_chunks,
    encode_kv_frame,
    iter_kv_chunks,
    plan_kv_chunks,
)
from fabric.observatory_emitter import ObservatoryEmitter
from fabric.prefill_worker import MockQwen3Model, PrefillResult, PrefillWorker
from fabric.transport import (
    LoopbackTransport,
    RoceConfig,
    RoceUnavailableError,
    RoceV2Transport,
    TcpZeroCopyTransport,
    TransferReceipt,
    TransportKind,
    make_loopback_pair,
)

__all__ = [
    "DEFAULT_MAX_FRAME_BYTES",
    "HEADER_LEN",
    "MAGIC_V1",
    "MAGIC_V2",
    "AsyncDigestVerifier",
    "ChecksumMode",
    "DecodeTelemetry",
    "DecodeWorker",
    "KvChunk",
    "KvChunkAssembler",
    "KvChunkMeta",
    "KvEncoding",
    "KvShape",
    "KvSnapshotHeader",
    "KvTensors",
    "LoopbackTransport",
    "MockQwen3Model",
    "ModelProfile",
    "ObservatoryEmitter",
    "PrefillResult",
    "PrefillWorker",
    "RoceConfig",
    "RoceUnavailableError",
    "RoceV2Transport",
    "TcpZeroCopyTransport",
    "TransferReceipt",
    "TransportKind",
    "crc32c",
    "crc32c_backend",
    "decode_kv_frame",
    "decode_view",
    "encode_kv_chunks",
    "encode_kv_frame",
    "iter_kv_chunks",
    "make_loopback_pair",
    "plan_kv_chunks",
    "run_disaggregated_loopback",
]
__version__ = "0.1.0"
