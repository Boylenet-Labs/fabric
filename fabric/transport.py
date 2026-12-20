# SPDX-License-Identifier: Apache-2.0
"""Pluggable KV snapshot transports: ``loopback``, ``tcp_zerocopy``, and ``rocev2``.

Security scope:
- By default, ``TcpZeroCopyTransport`` (``FABTCP02``) and ``MAGTCP01`` carry
  **cleartext, unauthenticated** frames and receipts. CRC32C and unkeyed
  SHA-256/BLAKE3 detect accidental corruption only; they do NOT authenticate
  peers or protect confidentiality.
- Use cleartext mode ONLY on loopback or physically isolated lab interconnects
  (or inside an encrypted tunnel such as WireGuard/mTLS proxy). For untrusted
  or shared networks, pass ``ssl_context=...`` (TLS with peer certificate
  verification) and/or ``auth_key=...`` (shared-secret HMAC-SHA256, mode
  ``FABTCP2H``).

Safety invariant: ZERO silent fallback between transports. If ``rocev2`` is
requested on a host without an active Ethernet RoCEv2 device, ``libibverbs``,
or sufficient ``RLIMIT_MEMLOCK``, :class:`RoceV2Transport` fails closed by
raising :class:`RoceUnavailableError`.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import ipaddress
import json
import math
import os
import queue
import shutil
import socket
import ssl
import struct
import subprocess
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from fabric.checksum import (
    AsyncDigestVerifier,
    DigestAlgo,
    DigestVerification,
    compute_digest_hex,
    crc32c,
    crc32c_parts,
    select_digest_algo,
)
from fabric.kv_codec import (
    DEFAULT_MAX_DECODED_BYTES,
    HEADER_LEN,
    MAX_CHUNKS_PER_SNAPSHOT,
    MAX_NUM_LAYERS,
    SCHEMA_V2,
    CodecError,
    KvChunk,
    KvChunkAssembler,
    KvChunkMeta,
    KvSnapshotHeader,
    KvTensors,
    decode_kv_frame,
    decode_view,
    parse_header,
    validate_chunk_meta,
)
from fabric.kv_codec import (
    DEFAULT_MAX_FRAME_BYTES as _CODEC_DEFAULT_MAX_FRAME_BYTES,
)

FABTCP_MAGIC = b"FABTCP02"
FABTCP_HMAC_MAGIC = b"FABTCP2H"
FABCHK_MAGIC = b"FABCHK01"
FABCHK_HMAC_MAGIC = b"FABCHK1H"
MAGTCP_MAGIC = b"MAGTCP01"
_FABTCP_HDR = struct.Struct("<8sQII")  # magic, frame_len, req_id_len, crc32c
# magic, frame_len, req_id_len, frame_crc32c, chunk_index, chunk_count,
# layer_start, layer_count, total_num_layers, global_fp16_k_layers, header_crc32c
_FABCHK_HDR_NO_CRC = struct.Struct("<8sQIIIIIIII")
_FABCHK_HDR = struct.Struct("<8sQIIIIIIIII")
_HMAC_TAG_LEN = 32
_MIN_AUTH_KEY_BYTES = 16
_MAX_REQ_ID_BYTES = 256
_MAX_RECEIPT_BYTES = 4096
_DEFAULT_MAX_FRAME_BYTES = _CODEC_DEFAULT_MAX_FRAME_BYTES  # 256 MiB operational cap
_HARD_MAX_FRAME_BYTES = 1024 * 1024 * 1024  # 1 GiB absolute ceiling
_DEFAULT_IO_TIMEOUT_S = 30.0
_DEFAULT_SOCK_BUF = 16 * 1024 * 1024
_RECV_CHUNK = 4 * 1024 * 1024


class TransportKind(StrEnum):
    LOOPBACK = "loopback"
    TCP_ZEROCOPY = "tcp_zerocopy"
    ROCEV2 = "rocev2"

    @classmethod
    def parse(cls, value: str | TransportKind) -> TransportKind:
        if isinstance(value, cls):
            return value
        norm = value.strip().lower().replace("-", "_")
        aliases = {
            "loopback": cls.LOOPBACK,
            "local": cls.LOOPBACK,
            "tcp": cls.TCP_ZEROCOPY,
            "tcp_zerocopy": cls.TCP_ZEROCOPY,
            "roce": cls.ROCEV2,
            "rocev2": cls.ROCEV2,
            "rdma": cls.ROCEV2,
        }
        if norm not in aliases:
            raise TransportError(
                f"invalid transport '{value}' (expected rocev2, tcp_zerocopy, or loopback)"
            )
        return aliases[norm]


class TransportError(RuntimeError):
    """Base error for KV snapshot transport operations."""


class RoceUnavailableError(TransportError):
    """Raised when RoCEv2 RDMA is requested but unavailable (never falls back to TCP)."""


class IntegrityError(TransportError):
    """Raised when inline CRC32C or framing validation fails."""


@dataclass(frozen=True)
class TransferReceipt:
    """Telemetry and integrity receipt for one KV snapshot transfer."""

    request_id: str
    transport: str
    wire_bytes: int
    transfer_ms: float
    crc32c_ms: float
    throughput_gbps: float
    crc32c_hex: str
    crc32c_ok: bool
    async_digest_algo: str | None = None
    async_digest_hex: str | None = None
    async_digest_match: bool | None = None
    chunk_count: int = 1
    chunk_crc32c_hexes: tuple[str, ...] = ()


def _validate_timeout(value: float, name: str = "timeout_s") -> float:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0 (got {value!r})")
    return float(value)


def _validate_max_frame_bytes(value: int) -> int:
    if value < HEADER_LEN or value > _HARD_MAX_FRAME_BYTES:
        raise ValueError(
            f"max_frame_bytes must be in [{HEADER_LEN}, {_HARD_MAX_FRAME_BYTES}] (got {value})"
        )
    return int(value)


def _validate_auth_key(auth_key: bytes | None) -> bytes | None:
    if auth_key is None:
        return None
    if not isinstance(auth_key, (bytes, bytearray)) or len(auth_key) < _MIN_AUTH_KEY_BYTES:
        raise ValueError(
            f"auth_key must be bytes of at least {_MIN_AUTH_KEY_BYTES} bytes"
        )
    return bytes(auth_key)


class _AdmissionBudget:
    """Thread-safe byte budget guarding concurrent receive-buffer allocations."""

    def __init__(self, limit_bytes: int) -> None:
        self._limit = limit_bytes
        self._used = 0
        self._lock = threading.Lock()

    def acquire(self, num_bytes: int) -> None:
        with self._lock:
            if num_bytes < 0 or self._used + num_bytes > self._limit:
                raise IntegrityError(
                    f"receive admission budget exceeded: requesting {num_bytes} bytes "
                    f"({self._used}/{self._limit} in use)"
                )
            self._used += num_bytes

    def release(self, num_bytes: int) -> None:
        with self._lock:
            self._used = max(0, self._used - num_bytes)


def _is_loopback_peer(sock: socket.socket) -> bool:
    try:
        if getattr(sock, "family", None) == socket.AF_UNIX:
            return True
        peer = sock.getpeername()
        host = str(peer[0])
        return ipaddress.ip_address(host).is_loopback
    except (OSError, ValueError, IndexError):
        return False


def _warn_if_cleartext_non_loopback(sock: socket.socket, auth_key: bytes | None) -> None:
    if isinstance(sock, ssl.SSLSocket) or auth_key is not None:
        return
    if not _is_loopback_peer(sock):
        warnings.warn(
            "TcpZeroCopyTransport is running in cleartext/unauthenticated mode over a "
            "non-loopback socket; CRC32C does not authenticate peers. Restrict to isolated "
            "lab interconnects or configure ssl_context / auth_key.",
            UserWarning,
            stacklevel=3,
        )


def _compute_frame_hmac(
    auth_key: bytes,
    hdr: bytes,
    req_bytes: bytes,
    frame: bytes | bytearray | memoryview,
) -> bytes:
    mac = hmac.new(auth_key, b"FABTCP2H:frame\0", hashlib.sha256)
    mac.update(hdr)
    mac.update(req_bytes)
    mac.update(frame)
    return mac.digest()


def _compute_receipt_hmac(auth_key: bytes, payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "status": payload.get("status"),
            "request_id": payload.get("request_id"),
            "wire_bytes": payload.get("wire_bytes"),
            "crc32c_hex": payload.get("crc32c_hex"),
            "error": payload.get("error"),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(auth_key, b"FABTCP2H:receipt\0" + canonical, hashlib.sha256).hexdigest()


def _compute_chunk_hmac(
    auth_key: bytes,
    hdr: bytes,
    req_bytes: bytes,
    frame: bytes | bytearray | memoryview,
) -> bytes:
    mac = hmac.new(auth_key, b"FABCHK1H:chunk\0", hashlib.sha256)
    mac.update(hdr)
    mac.update(req_bytes)
    mac.update(frame)
    return mac.digest()


def _compute_chunk_receipt_hmac(auth_key: bytes, payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "status": payload.get("status"),
            "request_id": payload.get("request_id"),
            "chunk_index": payload.get("chunk_index"),
            "chunk_count": payload.get("chunk_count"),
            "wire_bytes": payload.get("wire_bytes"),
            "crc32c_hex": payload.get("crc32c_hex"),
            "error": payload.get("error"),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(auth_key, b"FABCHK1H:receipt\0" + canonical, hashlib.sha256).hexdigest()


def _aggregate_chunk_crc32c(crcs: list[int]) -> int:
    return crc32c(b"".join(struct.pack("<I", c & 0xFFFFFFFF) for c in crcs))


def _new_stream_hasher(algo: DigestAlgo) -> Any:
    if algo == "blake3":
        import blake3

        return blake3.blake3()
    return hashlib.sha256()


def _compute_gbps(num_bytes: int, elapsed_ms: float) -> float:
    if elapsed_ms <= 0.0:
        return 0.0
    return (num_bytes * 8.0) / (elapsed_ms * 1e6)


def _recv_exact_into(
    sock: socket.socket,
    buf: bytearray | memoryview,
    *,
    deadline: float | None = None,
) -> None:
    view = memoryview(buf)
    total = view.nbytes
    offset = 0
    while offset < total:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TransportError(f"socket read deadline exceeded at {offset}/{total} bytes")
            sock.settimeout(remaining)
        end = min(total, offset + _RECV_CHUNK)
        try:
            n = sock.recv_into(view[offset:end], end - offset)
        except TimeoutError as exc:
            raise TransportError(f"socket read timed out at {offset}/{total} bytes") from exc
        if n == 0:
            raise TransportError(f"peer closed connection at {offset}/{total} bytes")
        offset += n


def _send_all(
    sock: socket.socket,
    data: bytes | bytearray | memoryview,
    *,
    deadline: float | None = None,
) -> None:
    view = memoryview(data)
    total = view.nbytes
    offset = 0
    while offset < total:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TransportError(f"socket write deadline exceeded at {offset}/{total} bytes")
            sock.settimeout(remaining)
        end = min(total, offset + _RECV_CHUNK)
        try:
            sent = sock.send(view[offset:end])
        except TimeoutError as exc:
            raise TransportError(f"socket write timed out at {offset}/{total} bytes") from exc
        if sent <= 0:
            raise TransportError(f"socket send stalled at {offset}/{total} bytes")
        offset += sent


def _send_len_json(
    sock: socket.socket,
    payload: dict[str, Any],
    *,
    deadline: float | None = None,
) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(raw) > _MAX_RECEIPT_BYTES:
        raise TransportError(f"receipt exceeds {_MAX_RECEIPT_BYTES} bytes")
    _send_all(sock, struct.pack(">I", len(raw)), deadline=deadline)
    _send_all(sock, raw, deadline=deadline)


def _recv_len_json(
    sock: socket.socket,
    *,
    deadline: float | None = None,
) -> dict[str, Any]:
    hdr = bytearray(4)
    _recv_exact_into(sock, hdr, deadline=deadline)
    length = struct.unpack(">I", hdr)[0]
    if length == 0 or length > _MAX_RECEIPT_BYTES:
        raise TransportError(f"invalid control message length {length}")
    body = bytearray(length)
    _recv_exact_into(sock, body, deadline=deadline)
    parsed = json.loads(body.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise TransportError("control receipt must be a JSON object")
    return parsed


class KvTransport(ABC):
    """Abstract bidirectional transport carrying framed ``MAGKV`` snapshots."""

    kind: TransportKind

    @abstractmethod
    def send_frame(
        self,
        request_id: str,
        frame: bytes | bytearray | memoryview,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        """Send a validated snapshot frame and return sender-side timing receipt."""

    @abstractmethod
    def recv_frame(
        self,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> tuple[str, bytes | bytearray, TransferReceipt]:
        """Receive a snapshot frame, verifying inline CRC32C (or v1 SHA-256)."""

    @abstractmethod
    def send_chunk(
        self,
        chunk: KvChunk | Any,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        """Send one validated ``MAGKV02\\0`` layer-group chunk frame."""

    @abstractmethod
    def send_chunks(
        self,
        chunks: list[KvChunk],
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        """Send a sequential batch of ``MAGKV02\\0`` chunks and return aggregate receipt."""

    @abstractmethod
    def recv_snapshot(
        self,
        *,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    ) -> tuple[str, KvSnapshotHeader, KvTensors, float, TransferReceipt]:
        """Receive either a single frame or a validated multi-chunk ``MAGKV02\\0`` snapshot."""

    @abstractmethod
    def close(self) -> None:
        """Release sockets, queues, and worker threads."""

    def __enter__(self) -> KvTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class _LoopbackChannel:
    def __init__(self, maxsize: int = 32) -> None:
        self.items: queue.Queue[
            tuple[str, bytes, int] | tuple[str, KvChunkMeta, bytes, int]
        ] = queue.Queue(maxsize=maxsize)
        self.receipts: queue.Queue[TransferReceipt] = queue.Queue(maxsize=maxsize)


class LoopbackTransport(KvTransport):
    """In-process queue transport copying mutable buffers into immutable ``bytes``."""

    kind = TransportKind.LOOPBACK

    def __init__(
        self,
        tx: _LoopbackChannel,
        rx: _LoopbackChannel,
        *,
        max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
        corrupt_fn: Callable[[bytearray], None] | None = None,
        digest_verifier: AsyncDigestVerifier | None = None,
    ) -> None:
        self._tx = tx
        self._rx = rx
        self._max_frame_bytes = _validate_max_frame_bytes(max_frame_bytes)
        self._corrupt_fn = corrupt_fn
        self._verifier = digest_verifier
        self._owns_verifier = False
        self._pending_digests: dict[str, Any] = {}

    def _get_verifier(self) -> AsyncDigestVerifier:
        if self._verifier is None:
            self._verifier = AsyncDigestVerifier(max_workers=1)
            self._owns_verifier = True
        return self._verifier

    def send_frame(
        self,
        request_id: str,
        frame: bytes | bytearray | memoryview,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        # Snapshot mutable caller buffers into immutable bytes before hashing or enqueueing.
        snapshot = bytes(frame)
        if len(snapshot) < HEADER_LEN or len(snapshot) > self._max_frame_bytes:
            raise IntegrityError(
                f"invalid loopback frame length: {len(snapshot)} (max {self._max_frame_bytes})"
            )
        t_crc0 = time.perf_counter()
        expected_crc = crc32c(snapshot)
        crc_ms = (time.perf_counter() - t_crc0) * 1000.0

        wire_buf: bytes = snapshot
        if self._corrupt_fn is not None:
            mutated = bytearray(snapshot)
            self._corrupt_fn(mutated)
            wire_buf = bytes(mutated)

        t0 = time.perf_counter()
        self._tx.items.put((request_id, wire_buf, expected_crc))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        digest_algo: str | None = None
        digest_hex: str | None = None
        if async_digest is not None:
            chosen = select_digest_algo(async_digest)
            fut = self._get_verifier().submit(snapshot, algo=chosen)
            digest_algo = chosen
            digest_hex = fut.result().computed_hex
            self._pending_digests.pop(request_id, None)

        return TransferReceipt(
            request_id=request_id,
            transport=self.kind.value,
            wire_bytes=len(snapshot),
            transfer_ms=elapsed_ms,
            crc32c_ms=crc_ms,
            throughput_gbps=_compute_gbps(len(snapshot), max(elapsed_ms, crc_ms)),
            crc32c_hex=f"{expected_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=digest_algo,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
        )

    def recv_frame(
        self,
        *,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
    ) -> tuple[str, bytes, TransferReceipt]:
        item = self._rx.items.get()
        if len(item) != 3:
            raise IntegrityError("received chunked KV message when expecting a single frame")
        request_id, raw_payload, expected_crc = item
        return self._finish_recv_frame(
            request_id,
            raw_payload,
            expected_crc,
            async_digest=async_digest,
            allow_unverified=allow_unverified,
            expected_digest_hex=expected_digest_hex,
            allow_unverified_async_digest=allow_unverified_async_digest,
        )

    def _finish_recv_frame(
        self,
        request_id: str,
        raw_payload: bytes,
        expected_crc: int,
        *,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
    ) -> tuple[str, bytes, TransferReceipt]:
        payload = bytes(raw_payload)
        if len(payload) < HEADER_LEN or len(payload) > self._max_frame_bytes:
            raise IntegrityError(
                f"invalid loopback frame length: {len(payload)} (max {self._max_frame_bytes})"
            )
        t0 = time.perf_counter()
        t_crc0 = time.perf_counter()
        actual_crc = crc32c(payload)
        crc_ms = (time.perf_counter() - t_crc0) * 1000.0
        if actual_crc != expected_crc:
            raise IntegrityError(
                f"loopback CRC32C mismatch for '{request_id}': "
                f"expected=0x{expected_crc:08x}, got=0x{actual_crc:08x}"
            )
        # Validate internal MAGKV header & slab integrity (and v1 SHA-256 / v2 CRC+digest).
        try:
            decode_view(
                payload,
                verify_checksum=True,
                allow_unverified=allow_unverified,
                expected_digest_hex=expected_digest_hex,
                allow_unverified_async_digest=allow_unverified_async_digest,
                max_frame_bytes=self._max_frame_bytes,
            )
        except CodecError as exc:
            raise IntegrityError(f"invalid MAGKV frame '{request_id}': {exc}") from exc
        total_ms = (time.perf_counter() - t0) * 1000.0

        digest_algo: str | None = None
        digest_hex: str | None = None
        if async_digest is not None:
            chosen = select_digest_algo(async_digest)
            fut = self._get_verifier().submit(payload, algo=chosen)
            res: DigestVerification = fut.result()
            digest_algo = res.algo
            digest_hex = res.computed_hex

        receipt = TransferReceipt(
            request_id=request_id,
            transport=self.kind.value,
            wire_bytes=len(payload),
            transfer_ms=total_ms,
            crc32c_ms=crc_ms,
            throughput_gbps=_compute_gbps(len(payload), total_ms),
            crc32c_hex=f"{actual_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=digest_algo,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
        )
        return request_id, payload, receipt

    def send_chunk(
        self,
        chunk: KvChunk | Any,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        snapshot = bytes(chunk.frame)
        if len(snapshot) < HEADER_LEN or len(snapshot) > self._max_frame_bytes:
            raise IntegrityError(
                f"invalid loopback chunk length: {len(snapshot)} (max {self._max_frame_bytes})"
            )
        try:
            validate_chunk_meta(chunk.meta, max_frame_bytes=self._max_frame_bytes)
        except CodecError as exc:
            raise IntegrityError(f"invalid chunk metadata: {exc}") from exc

        t_crc0 = time.perf_counter()
        computed_crc = crc32c(snapshot)
        crc_ms = (time.perf_counter() - t_crc0) * 1000.0

        wire_buf = snapshot
        if self._corrupt_fn is not None:
            mutated = bytearray(snapshot)
            self._corrupt_fn(mutated)
            wire_buf = bytes(mutated)

        t0 = time.perf_counter()
        self._tx.items.put(("__chunk__", chunk.meta, wire_buf, chunk.meta.crc32c))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        digest_algo: str | None = None
        digest_hex: str | None = None
        if async_digest is not None:
            chosen = select_digest_algo(async_digest)
            fut = self._get_verifier().submit(snapshot, algo=chosen)
            digest_algo = chosen
            digest_hex = fut.result().computed_hex

        return TransferReceipt(
            request_id=chunk.meta.request_id,
            transport=self.kind.value,
            wire_bytes=len(snapshot),
            transfer_ms=elapsed_ms,
            crc32c_ms=crc_ms,
            throughput_gbps=_compute_gbps(len(snapshot), max(elapsed_ms, crc_ms)),
            crc32c_hex=f"{computed_crc:08x}",
            crc32c_ok=computed_crc == chunk.meta.crc32c,
            async_digest_algo=digest_algo,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
            chunk_count=chunk.meta.chunk_count,
            chunk_crc32c_hexes=(f"{chunk.meta.crc32c:08x}",),
        )

    def send_chunks(
        self,
        chunks: list[KvChunk],
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        if not chunks:
            raise IntegrityError("send_chunks requires at least 1 chunk")
        chosen: DigestAlgo | None = select_digest_algo(async_digest) if async_digest else None
        hasher = _new_stream_hasher(chosen) if chosen is not None else None
        total_bytes = 0
        total_transfer_ms = 0.0
        total_crc_ms = 0.0
        chunk_crcs: list[int] = []
        req_id = chunks[0].meta.request_id
        for chunk in chunks:
            rec = self.send_chunk(chunk)
            total_bytes += rec.wire_bytes
            total_transfer_ms += rec.transfer_ms
            total_crc_ms += rec.crc32c_ms
            chunk_crcs.append(chunk.meta.crc32c)
            if hasher is not None:
                hasher.update(chunk.frame)
        agg_crc = _aggregate_chunk_crc32c(chunk_crcs)
        digest_hex = str(hasher.hexdigest()) if hasher is not None else None
        return TransferReceipt(
            request_id=req_id,
            transport=self.kind.value,
            wire_bytes=total_bytes,
            transfer_ms=total_transfer_ms,
            crc32c_ms=total_crc_ms,
            throughput_gbps=_compute_gbps(total_bytes, max(total_transfer_ms, total_crc_ms)),
            crc32c_hex=f"{agg_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=chosen,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
            chunk_count=len(chunks),
            chunk_crc32c_hexes=tuple(f"{c:08x}" for c in chunk_crcs),
        )

    def recv_snapshot(
        self,
        *,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    ) -> tuple[str, KvSnapshotHeader, KvTensors, float, TransferReceipt]:
        first_item = self._rx.items.get()
        if len(first_item) == 3:
            req_id, raw_payload, expected_crc = first_item
            req_id, payload, receipt = self._finish_recv_frame(
                req_id,
                raw_payload,
                expected_crc,
                async_digest=async_digest,
                allow_unverified=allow_unverified,
                expected_digest_hex=expected_digest_hex,
                allow_unverified_async_digest=allow_unverified_async_digest,
            )
            t_dec0 = time.perf_counter()
            header, tensors = decode_kv_frame(
                payload,
                verify_checksum=True,
                allow_unverified=allow_unverified,
                expected_digest_hex=expected_digest_hex,
                allow_unverified_async_digest=allow_unverified_async_digest,
                max_frame_bytes=self._max_frame_bytes,
                max_decoded_bytes=max_decoded_bytes,
            )
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            return req_id, header, tensors, decode_ms, receipt

        _tag, meta, raw_chunk, expected_crc = first_item
        assembler = KvChunkAssembler(
            max_frame_bytes=self._max_frame_bytes,
            max_decoded_bytes=max_decoded_bytes,
            allow_unverified=allow_unverified,
            allow_unverified_async_digest=allow_unverified_async_digest,
        )
        chosen: DigestAlgo | None = select_digest_algo(async_digest) if async_digest else None
        hasher = _new_stream_hasher(chosen) if chosen is not None else None
        total_transfer_ms = 0.0
        total_crc_ms = 0.0
        total_decode_ms = 0.0
        req_id = meta.request_id
        expected_total = meta.chunk_count

        current: tuple[str, KvChunkMeta, bytes, int] = (_tag, meta, raw_chunk, expected_crc)
        idx = 0
        while True:
            _, c_meta, c_raw, c_expected_crc = current
            payload = bytes(c_raw)
            if len(payload) < HEADER_LEN or len(payload) > self._max_frame_bytes:
                raise IntegrityError(
                    f"invalid loopback chunk length: {len(payload)} (max {self._max_frame_bytes})"
                )
            t0 = time.perf_counter()
            t_crc0 = time.perf_counter()
            actual_crc = crc32c(payload)
            crc_ms = (time.perf_counter() - t_crc0) * 1000.0
            if actual_crc != c_expected_crc or actual_crc != c_meta.crc32c:
                raise IntegrityError(
                    f"loopback chunk CRC32C mismatch for '{c_meta.request_id}' "
                    f"chunk {c_meta.chunk_index}: expected=0x{c_expected_crc:08x}, "
                    f"got=0x{actual_crc:08x}"
                )
            t_dec0 = time.perf_counter()
            try:
                assembler.add_chunk(c_meta, payload)
            except CodecError as exc:
                raise IntegrityError(f"invalid KV chunk '{c_meta.request_id}': {exc}") from exc
            total_decode_ms += (time.perf_counter() - t_dec0) * 1000.0
            total_crc_ms += crc_ms
            total_transfer_ms += (time.perf_counter() - t0) * 1000.0
            if hasher is not None:
                hasher.update(payload)
            idx += 1
            if idx >= expected_total:
                break
            nxt = self._rx.items.get()
            if len(nxt) != 4:
                raise IntegrityError(
                    f"expected chunk {idx}/{expected_total} for '{req_id}', got single frame"
                )
            current = nxt

        try:
            summary, tensors = assembler.finalize()
        except CodecError as exc:
            raise IntegrityError(f"failed to finalize KV chunks for '{req_id}': {exc}") from exc

        chunk_crcs = list(assembler.chunk_crc32cs)
        agg_crc = _aggregate_chunk_crc32c(chunk_crcs)
        digest_hex = str(hasher.hexdigest()) if hasher is not None else None
        digest_match: bool | None = None
        if digest_hex is not None:
            digest_match = (
                True
                if expected_digest_hex is None
                else hmac.compare_digest(digest_hex, expected_digest_hex.lower())
            )
            if not digest_match:
                raise IntegrityError(f"chunk stream {chosen} digest mismatch for '{req_id}'")
        elif expected_digest_hex is not None:
            raise IntegrityError("expected_digest_hex requires async_digest on chunked loopback")

        receipt = TransferReceipt(
            request_id=req_id,
            transport=self.kind.value,
            wire_bytes=assembler.total_wire_bytes,
            transfer_ms=total_transfer_ms,
            crc32c_ms=total_crc_ms,
            throughput_gbps=_compute_gbps(assembler.total_wire_bytes, total_transfer_ms),
            crc32c_hex=f"{agg_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=chosen,
            async_digest_hex=digest_hex,
            async_digest_match=digest_match,
            chunk_count=len(chunk_crcs),
            chunk_crc32c_hexes=tuple(f"{c:08x}" for c in chunk_crcs),
        )
        return req_id, summary, tensors, total_decode_ms, receipt

    def close(self) -> None:
        if self._owns_verifier and self._verifier is not None:
            self._verifier.close()
            self._verifier = None


def make_loopback_pair(
    *,
    max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
    corrupt_fn: Callable[[bytearray], None] | None = None,
) -> tuple[LoopbackTransport, LoopbackTransport]:
    """Return a connected ``(sender_transport, receiver_transport)`` loopback pair."""
    a_to_b = _LoopbackChannel()
    b_to_a = _LoopbackChannel()
    return (
        LoopbackTransport(
            a_to_b,
            b_to_a,
            max_frame_bytes=max_frame_bytes,
            corrupt_fn=corrupt_fn,
        ),
        LoopbackTransport(b_to_a, a_to_b, max_frame_bytes=max_frame_bytes),
    )


def _tune_socket(sock: socket.socket) -> None:
    if isinstance(sock, ssl.SSLSocket):
        return
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        with contextlib.suppress(OSError):
            sock.setsockopt(socket.SOL_SOCKET, opt, _DEFAULT_SOCK_BUF)


class TcpZeroCopyTransport(KvTransport):
    """Streamed TCP transport using ``FABTCP02`` (or HMAC ``FABTCP2H``) framing.

    Security warning: Without ``ssl_context`` (TLS) or ``auth_key``
    (shared-secret HMAC-SHA256), TCP transfer and receipts are **cleartext and
    unauthenticated**. Inline CRC32C detects accidental corruption only and does
    not authenticate peers. Use cleartext mode strictly on loopback or isolated
    lab interconnects (or inside an encrypted tunnel).
    """

    kind = TransportKind.TCP_ZEROCOPY

    def __init__(
        self,
        sock: socket.socket,
        *,
        max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
        max_inflight_bytes: int | None = None,
        io_timeout_s: float = _DEFAULT_IO_TIMEOUT_S,
        read_timeout_s: float | None = None,
        write_timeout_s: float | None = None,
        auth_key: bytes | None = None,
        digest_verifier: AsyncDigestVerifier | None = None,
    ) -> None:
        self._sock = sock
        _tune_socket(self._sock)
        self._max_frame_bytes = _validate_max_frame_bytes(max_frame_bytes)
        budget_limit = (
            min(2 * self._max_frame_bytes, _HARD_MAX_FRAME_BYTES)
            if max_inflight_bytes is None
            else int(max_inflight_bytes)
        )
        if budget_limit < self._max_frame_bytes or budget_limit > _HARD_MAX_FRAME_BYTES:
            raise ValueError(
                f"max_inflight_bytes must be in [{self._max_frame_bytes}, {_HARD_MAX_FRAME_BYTES}]"
            )
        self._admission = _AdmissionBudget(budget_limit)
        self._io_timeout_s = _validate_timeout(io_timeout_s, "io_timeout_s")
        self._read_timeout_s = (
            self._io_timeout_s
            if read_timeout_s is None
            else _validate_timeout(read_timeout_s, "read_timeout_s")
        )
        self._write_timeout_s = (
            self._io_timeout_s
            if write_timeout_s is None
            else _validate_timeout(write_timeout_s, "write_timeout_s")
        )
        self._sock.settimeout(self._read_timeout_s)
        self._auth_key = _validate_auth_key(auth_key)
        self._verifier = digest_verifier
        self._owns_verifier = False
        self.last_async_digest_future: Any = None
        _warn_if_cleartext_non_loopback(self._sock, self._auth_key)

    @classmethod
    def listen_and_accept(
        cls,
        host: str,
        port: int = 0,
        *,
        accept_timeout_s: float | None = None,
    ) -> tuple[socket.socket, int]:
        """Bind a listening TCP socket and return ``(listener, bound_port)``."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if accept_timeout_s is not None:
            srv.settimeout(_validate_timeout(accept_timeout_s, "accept_timeout_s"))
        srv.bind((host, port))
        srv.listen(4)
        return srv, int(srv.getsockname()[1])

    @classmethod
    def connect(
        cls,
        host: str,
        port: int,
        *,
        timeout_s: float = 10.0,
        io_timeout_s: float = _DEFAULT_IO_TIMEOUT_S,
        read_timeout_s: float | None = None,
        write_timeout_s: float | None = None,
        max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
        max_inflight_bytes: int | None = None,
        ssl_context: ssl.SSLContext | None = None,
        server_hostname: str | None = None,
        auth_key: bytes | None = None,
    ) -> TcpZeroCopyTransport:
        connect_timeout = _validate_timeout(timeout_s, "timeout_s")
        raw_sock = socket.create_connection((host, port), timeout=connect_timeout)
        _tune_socket(raw_sock)
        effective_io = _validate_timeout(io_timeout_s, "io_timeout_s")
        raw_sock.settimeout(effective_io)
        sock: socket.socket = raw_sock
        if ssl_context is not None:
            try:
                sock = ssl_context.wrap_socket(
                    raw_sock,
                    server_hostname=server_hostname or host,
                )
            except BaseException:
                raw_sock.close()
                raise
        return cls(
            sock,
            max_frame_bytes=max_frame_bytes,
            max_inflight_bytes=max_inflight_bytes,
            io_timeout_s=effective_io,
            read_timeout_s=read_timeout_s,
            write_timeout_s=write_timeout_s,
            auth_key=auth_key,
        )

    def _get_verifier(self) -> AsyncDigestVerifier:
        if self._verifier is None:
            self._verifier = AsyncDigestVerifier(max_workers=1)
            self._owns_verifier = True
        return self._verifier

    def _send_receipt(
        self,
        payload: dict[str, Any],
        *,
        deadline: float,
    ) -> None:
        if self._auth_key is not None:
            payload = dict(payload)
            payload["hmac_sha256"] = _compute_receipt_hmac(self._auth_key, payload)
        _send_len_json(self._sock, payload, deadline=deadline)

    def _send_chunk_receipt(
        self,
        payload: dict[str, Any],
        *,
        deadline: float,
    ) -> None:
        if self._auth_key is not None:
            payload = dict(payload)
            payload["hmac_sha256"] = _compute_chunk_receipt_hmac(self._auth_key, payload)
        _send_len_json(self._sock, payload, deadline=deadline)

    def send_frame(
        self,
        request_id: str,
        frame: bytes | bytearray | memoryview,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        req_bytes = request_id.encode("utf-8")
        if not req_bytes or len(req_bytes) > _MAX_REQ_ID_BYTES:
            raise TransportError(f"invalid request_id length: {len(req_bytes)}")
        if len(frame) < HEADER_LEN or len(frame) > self._max_frame_bytes:
            raise IntegrityError(
                f"invalid frame length: {len(frame)} (max {self._max_frame_bytes})"
            )

        t_crc0 = time.perf_counter()
        wire_crc = crc32c(frame)
        crc_ms = (time.perf_counter() - t_crc0) * 1000.0

        # Schedule optional crypto digest before waiting on the network ACK.
        digest_fut = None
        if async_digest is not None:
            chosen = select_digest_algo(async_digest)
            digest_fut = self._get_verifier().submit(frame, algo=chosen)

        magic = FABTCP_HMAC_MAGIC if self._auth_key is not None else FABTCP_MAGIC
        hdr = _FABTCP_HDR.pack(magic, len(frame), len(req_bytes), wire_crc)
        tag = (
            _compute_frame_hmac(self._auth_key, hdr, req_bytes, frame)
            if self._auth_key is not None
            else b""
        )

        write_deadline = time.monotonic() + self._write_timeout_s
        read_deadline = time.monotonic() + self._read_timeout_s
        t0 = time.perf_counter()
        _send_all(self._sock, hdr, deadline=write_deadline)
        _send_all(self._sock, req_bytes, deadline=write_deadline)
        _send_all(self._sock, memoryview(frame), deadline=write_deadline)
        if tag:
            _send_all(self._sock, tag, deadline=write_deadline)
        receipt_obj = _recv_len_json(self._sock, deadline=read_deadline)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        if self._auth_key is not None:
            got_mac = receipt_obj.get("hmac_sha256")
            expected_mac = _compute_receipt_hmac(self._auth_key, receipt_obj)
            if not isinstance(got_mac, str) or not hmac.compare_digest(
                got_mac.lower(), expected_mac
            ):
                raise IntegrityError(
                    f"receiver receipt HMAC authentication failed for '{request_id}'"
                )

        if receipt_obj.get("status") != "OK":
            raise IntegrityError(
                f"remote TCP receiver rejected frame '{request_id}': {receipt_obj.get('error')}"
            )
        if receipt_obj.get("request_id") != request_id:
            raise IntegrityError(
                f"receiver request_id echo mismatch: expected={request_id!r}, "
                f"got={receipt_obj.get('request_id')!r}"
            )
        if receipt_obj.get("crc32c_hex") != f"{wire_crc:08x}":
            raise IntegrityError(
                f"receiver CRC32C echo mismatch: expected={wire_crc:08x}, "
                f"got={receipt_obj.get('crc32c_hex')}"
            )

        digest_algo: str | None = None
        digest_hex: str | None = None
        if digest_fut is not None:
            self.last_async_digest_future = digest_fut
            res: DigestVerification = digest_fut.result()
            digest_algo = res.algo
            digest_hex = res.computed_hex

        return TransferReceipt(
            request_id=request_id,
            transport=self.kind.value,
            wire_bytes=len(frame),
            transfer_ms=wall_ms,
            crc32c_ms=crc_ms,
            throughput_gbps=_compute_gbps(len(frame), wall_ms),
            crc32c_hex=f"{wire_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=digest_algo,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
        )

    def recv_frame(
        self,
        *,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
    ) -> tuple[str, bytearray, TransferReceipt]:
        read_deadline = time.monotonic() + self._read_timeout_s
        write_deadline = time.monotonic() + self._write_timeout_s
        magic_buf = bytearray(8)
        _recv_exact_into(self._sock, magic_buf, deadline=read_deadline)
        magic = bytes(magic_buf)
        expected_magic = FABTCP_HMAC_MAGIC if self._auth_key is not None else FABTCP_MAGIC
        if magic != expected_magic:
            raise IntegrityError(f"bad TCP frame magic bytes: {magic!r}")
        return self._recv_fabtcp_after_magic(
            magic_buf,
            read_deadline=read_deadline,
            write_deadline=write_deadline,
            async_digest=async_digest,
            allow_unverified=allow_unverified,
            expected_digest_hex=expected_digest_hex,
            allow_unverified_async_digest=allow_unverified_async_digest,
        )

    def _recv_fabtcp_after_magic(
        self,
        magic_buf: bytearray,
        *,
        read_deadline: float,
        write_deadline: float,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
    ) -> tuple[str, bytearray, TransferReceipt]:
        rest_buf = bytearray(_FABTCP_HDR.size - 8)
        _recv_exact_into(self._sock, rest_buf, deadline=read_deadline)
        hdr_buf = bytearray(magic_buf + rest_buf)
        _magic, frame_len, req_len, expected_crc = _FABTCP_HDR.unpack(hdr_buf)
        if req_len == 0 or req_len > _MAX_REQ_ID_BYTES:
            raise IntegrityError(f"invalid request_id length: {req_len}")
        if frame_len < HEADER_LEN or frame_len > self._max_frame_bytes:
            raise IntegrityError(
                f"invalid frame length: {frame_len} (max {self._max_frame_bytes})"
            )

        req_buf = bytearray(req_len)
        _recv_exact_into(self._sock, req_buf, deadline=read_deadline)
        try:
            request_id = req_buf.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IntegrityError("request_id is not valid UTF-8") from exc

        # Read and strictly validate the fixed 192-byte MAGKV header before allocating
        # the full frame receive buffer.
        t0 = time.perf_counter()
        mag_hdr_buf = bytearray(HEADER_LEN)
        _recv_exact_into(self._sock, mag_hdr_buf, deadline=read_deadline)
        try:
            parsed_hdr = parse_header(
                mag_hdr_buf,
                max_frame_bytes=self._max_frame_bytes,
                allow_unverified=allow_unverified,
            )
            if parsed_hdr.total_frame_len != frame_len:
                raise CodecError(
                    f"FABTCP frame_len ({frame_len}) != MAGKV total_frame_len "
                    f"({parsed_hdr.total_frame_len})"
                )
        except CodecError as exc:
            self._send_receipt(
                {
                    "status": "FAIL",
                    "request_id": request_id,
                    "crc32c_hex": "00000000",
                    "error": str(exc),
                },
                deadline=write_deadline,
            )
            raise IntegrityError(f"invalid MAGKV header '{request_id}': {exc}") from exc

        self._admission.acquire(frame_len)
        try:
            payload = bytearray(frame_len)
            payload[:HEADER_LEN] = mag_hdr_buf
            if frame_len > HEADER_LEN:
                _recv_exact_into(
                    self._sock,
                    memoryview(payload)[HEADER_LEN:],
                    deadline=read_deadline,
                )
            tag_buf = bytearray(_HMAC_TAG_LEN) if self._auth_key is not None else bytearray()
            if self._auth_key is not None:
                _recv_exact_into(self._sock, tag_buf, deadline=read_deadline)
            net_ms = (time.perf_counter() - t0) * 1000.0

            if self._auth_key is not None:
                expected_tag = _compute_frame_hmac(
                    self._auth_key,
                    bytes(hdr_buf),
                    bytes(req_buf),
                    payload,
                )
                if not hmac.compare_digest(bytes(tag_buf), expected_tag):
                    self._send_receipt(
                        {
                            "status": "FAIL",
                            "request_id": request_id,
                            "crc32c_hex": "00000000",
                            "error": "HMAC authentication failed",
                        },
                        deadline=write_deadline,
                    )
                    raise IntegrityError(f"TCP HMAC authentication failed for '{request_id}'")

            t_crc0 = time.perf_counter()
            actual_crc = crc32c(payload)
            crc_ms = (time.perf_counter() - t_crc0) * 1000.0

            if actual_crc != expected_crc:
                self._send_receipt(
                    {
                        "status": "FAIL",
                        "request_id": request_id,
                        "crc32c_hex": f"{actual_crc:08x}",
                        "error": (
                            f"CRC32C mismatch: expected={expected_crc:08x} got={actual_crc:08x}"
                        ),
                    },
                    deadline=write_deadline,
                )
                raise IntegrityError(
                    f"TCP CRC32C mismatch for '{request_id}': "
                    f"expected=0x{expected_crc:08x}, got=0x{actual_crc:08x}"
                )

            try:
                decode_view(
                    payload,
                    verify_checksum=True,
                    allow_unverified=allow_unverified,
                    expected_digest_hex=expected_digest_hex,
                    allow_unverified_async_digest=allow_unverified_async_digest,
                    max_frame_bytes=self._max_frame_bytes,
                )
            except CodecError as exc:
                self._send_receipt(
                    {
                        "status": "FAIL",
                        "request_id": request_id,
                        "crc32c_hex": f"{actual_crc:08x}",
                        "error": str(exc),
                    },
                    deadline=write_deadline,
                )
                raise IntegrityError(f"invalid MAGKV frame '{request_id}': {exc}") from exc

            # Fast ACK right after hardware CRC32C + header validation (never blocked by SHA-256).
            self._send_receipt(
                {
                    "status": "OK",
                    "request_id": request_id,
                    "wire_bytes": frame_len,
                    "crc32c_hex": f"{actual_crc:08x}",
                },
                deadline=write_deadline,
            )

            # Optional async BLAKE3/SHA-256 off the critical path.
            digest_algo: str | None = None
            digest_hex: str | None = None
            if async_digest is not None:
                chosen = select_digest_algo(async_digest)
                fut = self._get_verifier().submit(payload, algo=chosen)
                self.last_async_digest_future = fut
                res: DigestVerification = fut.result()
                digest_algo = res.algo
                digest_hex = res.computed_hex
        finally:
            self._admission.release(frame_len)

        receipt = TransferReceipt(
            request_id=request_id,
            transport=self.kind.value,
            wire_bytes=frame_len,
            transfer_ms=net_ms,
            crc32c_ms=crc_ms,
            throughput_gbps=_compute_gbps(frame_len, net_ms),
            crc32c_hex=f"{actual_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=digest_algo,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
        )
        return request_id, payload, receipt

    def send_chunk(
        self,
        chunk: KvChunk | Any,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        meta = chunk.meta
        frame = chunk.frame
        req_bytes = meta.request_id.encode("utf-8")
        if not req_bytes or len(req_bytes) > _MAX_REQ_ID_BYTES:
            raise TransportError(f"invalid chunk request_id length: {len(req_bytes)}")
        if len(frame) < HEADER_LEN or len(frame) > self._max_frame_bytes:
            raise IntegrityError(
                f"invalid chunk frame length: {len(frame)} (max {self._max_frame_bytes})"
            )
        t_crc0 = time.perf_counter()
        computed_crc = crc32c(frame)
        crc_ms = (time.perf_counter() - t_crc0) * 1000.0
        wire_crc = meta.crc32c & 0xFFFFFFFF

        digest_fut = None
        if async_digest is not None:
            chosen = select_digest_algo(async_digest)
            digest_fut = self._get_verifier().submit(frame, algo=chosen)

        magic = FABCHK_HMAC_MAGIC if self._auth_key is not None else FABCHK_MAGIC
        hdr_no_crc = _FABCHK_HDR_NO_CRC.pack(
            magic,
            len(frame),
            len(req_bytes),
            wire_crc,
            meta.chunk_index,
            meta.chunk_count,
            meta.layer_start,
            meta.layer_count,
            meta.total_num_layers,
            meta.global_fp16_k_layers,
        )
        hdr_crc = crc32c_parts((hdr_no_crc, req_bytes))
        hdr = _FABCHK_HDR.pack(
            magic,
            len(frame),
            len(req_bytes),
            wire_crc,
            meta.chunk_index,
            meta.chunk_count,
            meta.layer_start,
            meta.layer_count,
            meta.total_num_layers,
            meta.global_fp16_k_layers,
            hdr_crc,
        )
        tag = (
            _compute_chunk_hmac(self._auth_key, hdr, req_bytes, frame)
            if self._auth_key is not None
            else b""
        )

        write_deadline = time.monotonic() + self._write_timeout_s
        read_deadline = time.monotonic() + self._read_timeout_s
        t0 = time.perf_counter()
        _send_all(self._sock, hdr, deadline=write_deadline)
        _send_all(self._sock, req_bytes, deadline=write_deadline)
        _send_all(self._sock, memoryview(frame), deadline=write_deadline)
        if tag:
            _send_all(self._sock, tag, deadline=write_deadline)
        receipt_obj = _recv_len_json(self._sock, deadline=read_deadline)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        if self._auth_key is not None:
            got_mac = receipt_obj.get("hmac_sha256")
            expected_mac = _compute_chunk_receipt_hmac(self._auth_key, receipt_obj)
            if not isinstance(got_mac, str) or not hmac.compare_digest(
                got_mac.lower(), expected_mac
            ):
                raise IntegrityError(
                    f"chunk receipt HMAC authentication failed for '{meta.request_id}' "
                    f"chunk {meta.chunk_index}"
                )
        if receipt_obj.get("status") != "OK":
            raise IntegrityError(
                f"remote TCP receiver rejected chunk '{meta.request_id}' "
                f"[{meta.chunk_index}/{meta.chunk_count}]: {receipt_obj.get('error')}"
            )
        if (
            receipt_obj.get("request_id") != meta.request_id
            or receipt_obj.get("chunk_index") != meta.chunk_index
            or receipt_obj.get("chunk_count") != meta.chunk_count
        ):
            raise IntegrityError(
                f"chunk receipt identity echo mismatch for '{meta.request_id}' "
                f"chunk {meta.chunk_index}"
            )
        if receipt_obj.get("crc32c_hex") != f"{computed_crc:08x}":
            raise IntegrityError(
                f"chunk receipt CRC32C echo mismatch: expected={computed_crc:08x}, "
                f"got={receipt_obj.get('crc32c_hex')}"
            )

        digest_algo: str | None = None
        digest_hex: str | None = None
        if digest_fut is not None:
            self.last_async_digest_future = digest_fut
            res: DigestVerification = digest_fut.result()
            digest_algo = res.algo
            digest_hex = res.computed_hex

        return TransferReceipt(
            request_id=meta.request_id,
            transport=self.kind.value,
            wire_bytes=len(frame),
            transfer_ms=wall_ms,
            crc32c_ms=crc_ms,
            throughput_gbps=_compute_gbps(len(frame), wall_ms),
            crc32c_hex=f"{computed_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=digest_algo,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
            chunk_count=meta.chunk_count,
            chunk_crc32c_hexes=(f"{computed_crc:08x}",),
        )

    def send_chunks(
        self,
        chunks: list[KvChunk],
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        if not chunks:
            raise IntegrityError("send_chunks requires at least 1 chunk")
        chosen: DigestAlgo | None = select_digest_algo(async_digest) if async_digest else None
        hasher = _new_stream_hasher(chosen) if chosen is not None else None
        total_bytes = 0
        total_wall_ms = 0.0
        total_crc_ms = 0.0
        chunk_crcs: list[int] = []
        req_id = chunks[0].meta.request_id
        for chunk in chunks:
            rec = self.send_chunk(chunk)
            total_bytes += rec.wire_bytes
            total_wall_ms += rec.transfer_ms
            total_crc_ms += rec.crc32c_ms
            chunk_crcs.append(int(rec.crc32c_hex, 16))
            if hasher is not None:
                hasher.update(chunk.frame)
        agg_crc = _aggregate_chunk_crc32c(chunk_crcs)
        digest_hex = str(hasher.hexdigest()) if hasher is not None else None
        return TransferReceipt(
            request_id=req_id,
            transport=self.kind.value,
            wire_bytes=total_bytes,
            transfer_ms=total_wall_ms,
            crc32c_ms=total_crc_ms,
            throughput_gbps=_compute_gbps(total_bytes, total_wall_ms),
            crc32c_hex=f"{agg_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=chosen,
            async_digest_hex=digest_hex,
            async_digest_match=True if digest_hex is not None else None,
            chunk_count=len(chunks),
            chunk_crc32c_hexes=tuple(f"{c:08x}" for c in chunk_crcs),
        )

    def _recv_fabchk_after_magic(
        self,
        magic_buf: bytearray,
        *,
        assembler: KvChunkAssembler,
        read_deadline: float,
        write_deadline: float,
        allow_unverified: bool = False,
    ) -> tuple[KvChunkMeta, bytearray, KvSnapshotHeader, float, float, float]:
        rest_buf = bytearray(_FABCHK_HDR.size - 8)
        _recv_exact_into(self._sock, rest_buf, deadline=read_deadline)
        hdr_buf = bytearray(magic_buf + rest_buf)
        (
            _magic,
            frame_len,
            req_len,
            expected_crc,
            chunk_index,
            chunk_count,
            layer_start,
            layer_count,
            total_num_layers,
            global_fp16_k_layers,
            expected_hdr_crc,
        ) = _FABCHK_HDR.unpack(hdr_buf)
        if req_len == 0 or req_len > _MAX_REQ_ID_BYTES:
            raise IntegrityError(f"invalid chunk request_id length: {req_len}")
        if frame_len < HEADER_LEN or frame_len > self._max_frame_bytes:
            raise IntegrityError(
                f"invalid chunk frame length: {frame_len} (max {self._max_frame_bytes})"
            )
        if chunk_count < 1 or chunk_count > MAX_CHUNKS_PER_SNAPSHOT:
            raise IntegrityError(f"invalid chunk_count: {chunk_count}")
        if chunk_index >= chunk_count:
            raise IntegrityError(f"invalid chunk_index {chunk_index} for count {chunk_count}")
        if total_num_layers < 1 or total_num_layers > MAX_NUM_LAYERS:
            raise IntegrityError(f"invalid total_num_layers: {total_num_layers}")
        if layer_count < 1 or layer_start + layer_count > total_num_layers:
            raise IntegrityError(
                f"invalid chunk layer range [{layer_start}..{layer_start + layer_count}) "
                f"for total_num_layers={total_num_layers}"
            )

        req_buf = bytearray(req_len)
        _recv_exact_into(self._sock, req_buf, deadline=read_deadline)
        actual_hdr_crc = crc32c_parts((memoryview(hdr_buf)[:-4], req_buf))
        if actual_hdr_crc != expected_hdr_crc:
            raise IntegrityError(
                f"chunk envelope header CRC32C mismatch: "
                f"expected=0x{expected_hdr_crc:08x}, got=0x{actual_hdr_crc:08x}"
            )
        try:
            request_id = req_buf.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise IntegrityError("chunk request_id is not valid UTF-8") from exc

        t0 = time.perf_counter()
        mag_hdr_buf = bytearray(HEADER_LEN)
        _recv_exact_into(self._sock, mag_hdr_buf, deadline=read_deadline)
        try:
            parsed_hdr = parse_header(
                mag_hdr_buf,
                max_frame_bytes=self._max_frame_bytes,
                allow_unverified=allow_unverified,
            )
            if parsed_hdr.schema_version != SCHEMA_V2:
                raise CodecError(
                    f"FABCHK requires MAGKV02 (got schema v{parsed_hdr.schema_version})"
                )
            if parsed_hdr.total_frame_len != frame_len:
                raise CodecError(
                    f"FABCHK frame_len ({frame_len}) != MAGKV02 total_frame_len "
                    f"({parsed_hdr.total_frame_len})"
                )
            if parsed_hdr.shape.num_layers != layer_count:
                raise CodecError(
                    f"FABCHK layer_count ({layer_count}) != MAGKV02 num_layers "
                    f"({parsed_hdr.shape.num_layers})"
                )
        except CodecError as exc:
            self._send_chunk_receipt(
                {
                    "status": "FAIL",
                    "request_id": request_id,
                    "chunk_index": chunk_index,
                    "chunk_count": chunk_count,
                    "wire_bytes": frame_len,
                    "crc32c_hex": "00000000",
                    "error": str(exc),
                },
                deadline=write_deadline,
            )
            raise IntegrityError(f"invalid MAGKV02 chunk header '{request_id}': {exc}") from exc

        self._admission.acquire(frame_len)
        try:
            payload = bytearray(frame_len)
            payload[:HEADER_LEN] = mag_hdr_buf
            if frame_len > HEADER_LEN:
                _recv_exact_into(
                    self._sock,
                    memoryview(payload)[HEADER_LEN:],
                    deadline=read_deadline,
                )
            tag_buf = bytearray(_HMAC_TAG_LEN) if self._auth_key is not None else bytearray()
            if self._auth_key is not None:
                _recv_exact_into(self._sock, tag_buf, deadline=read_deadline)
            net_ms = (time.perf_counter() - t0) * 1000.0

            if self._auth_key is not None:
                expected_tag = _compute_chunk_hmac(
                    self._auth_key,
                    bytes(hdr_buf),
                    bytes(req_buf),
                    payload,
                )
                if not hmac.compare_digest(bytes(tag_buf), expected_tag):
                    self._send_chunk_receipt(
                        {
                            "status": "FAIL",
                            "request_id": request_id,
                            "chunk_index": chunk_index,
                            "chunk_count": chunk_count,
                            "wire_bytes": frame_len,
                            "crc32c_hex": "00000000",
                            "error": "HMAC authentication failed",
                        },
                        deadline=write_deadline,
                    )
                    raise IntegrityError(
                        f"TCP chunk HMAC authentication failed for '{request_id}' "
                        f"chunk {chunk_index}"
                    )

            t_crc0 = time.perf_counter()
            actual_crc = crc32c(payload)
            crc_ms = (time.perf_counter() - t_crc0) * 1000.0
            if actual_crc != expected_crc:
                self._send_chunk_receipt(
                    {
                        "status": "FAIL",
                        "request_id": request_id,
                        "chunk_index": chunk_index,
                        "chunk_count": chunk_count,
                        "wire_bytes": frame_len,
                        "crc32c_hex": f"{actual_crc:08x}",
                        "error": (
                            f"CRC32C mismatch: expected={expected_crc:08x} got={actual_crc:08x}"
                        ),
                    },
                    deadline=write_deadline,
                )
                raise IntegrityError(
                    f"TCP chunk CRC32C mismatch for '{request_id}' chunk {chunk_index}: "
                    f"expected=0x{expected_crc:08x}, got=0x{actual_crc:08x}"
                )

            meta = KvChunkMeta(
                request_id=request_id,
                chunk_index=chunk_index,
                chunk_count=chunk_count,
                layer_start=layer_start,
                layer_count=layer_count,
                total_num_layers=total_num_layers,
                total_seq_len=parsed_hdr.shape.seq_len,
                num_kv_heads=parsed_hdr.shape.num_kv_heads,
                head_dim=parsed_hdr.shape.head_dim,
                encoding=parsed_hdr.encoding,
                model_hash=parsed_hdr.model_hash,
                global_fp16_k_layers=global_fp16_k_layers,
                crc32c=expected_crc,
            )
            t_dec0 = time.perf_counter()
            try:
                hdr = assembler.add_chunk(meta, payload)
            except CodecError as exc:
                self._send_chunk_receipt(
                    {
                        "status": "FAIL",
                        "request_id": request_id,
                        "chunk_index": chunk_index,
                        "chunk_count": chunk_count,
                        "wire_bytes": frame_len,
                        "crc32c_hex": f"{actual_crc:08x}",
                        "error": str(exc),
                    },
                    deadline=write_deadline,
                )
                raise IntegrityError(
                    f"invalid KV chunk '{request_id}' [{chunk_index}/{chunk_count}]: {exc}"
                ) from exc
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0

            self._send_chunk_receipt(
                {
                    "status": "OK",
                    "request_id": request_id,
                    "chunk_index": chunk_index,
                    "chunk_count": chunk_count,
                    "wire_bytes": frame_len,
                    "crc32c_hex": f"{actual_crc:08x}",
                },
                deadline=write_deadline,
            )
        finally:
            self._admission.release(frame_len)
        return meta, payload, hdr, net_ms, crc_ms, decode_ms

    def recv_snapshot(
        self,
        *,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    ) -> tuple[str, KvSnapshotHeader, KvTensors, float, TransferReceipt]:
        read_deadline = time.monotonic() + self._read_timeout_s
        write_deadline = time.monotonic() + self._write_timeout_s
        magic_buf = bytearray(8)
        _recv_exact_into(self._sock, magic_buf, deadline=read_deadline)
        magic = bytes(magic_buf)

        single_magic = FABTCP_HMAC_MAGIC if self._auth_key is not None else FABTCP_MAGIC
        chunk_magic = FABCHK_HMAC_MAGIC if self._auth_key is not None else FABCHK_MAGIC
        if magic == single_magic:
            req_id, payload, receipt = self._recv_fabtcp_after_magic(
                magic_buf,
                read_deadline=read_deadline,
                write_deadline=write_deadline,
                async_digest=async_digest,
                allow_unverified=allow_unverified,
                expected_digest_hex=expected_digest_hex,
                allow_unverified_async_digest=allow_unverified_async_digest,
            )
            t_dec0 = time.perf_counter()
            header, tensors = decode_kv_frame(
                payload,
                verify_checksum=True,
                allow_unverified=allow_unverified,
                expected_digest_hex=expected_digest_hex,
                allow_unverified_async_digest=allow_unverified_async_digest,
                max_frame_bytes=self._max_frame_bytes,
                max_decoded_bytes=max_decoded_bytes,
            )
            decode_ms = (time.perf_counter() - t_dec0) * 1000.0
            return req_id, header, tensors, decode_ms, receipt

        if magic != chunk_magic:
            raise IntegrityError(f"bad TCP frame/chunk magic bytes: {magic!r}")

        assembler = KvChunkAssembler(
            max_frame_bytes=self._max_frame_bytes,
            max_decoded_bytes=max_decoded_bytes,
            allow_unverified=allow_unverified,
            allow_unverified_async_digest=allow_unverified_async_digest,
        )
        chosen: DigestAlgo | None = select_digest_algo(async_digest) if async_digest else None
        hasher = _new_stream_hasher(chosen) if chosen is not None else None
        total_net_ms = 0.0
        total_crc_ms = 0.0
        total_decode_ms = 0.0

        cur_magic_buf = magic_buf
        expected_total: int | None = None
        req_id = ""
        received = 0
        while True:
            meta, chunk_payload, _hdr, net_ms, crc_ms, dec_ms = self._recv_fabchk_after_magic(
                cur_magic_buf,
                assembler=assembler,
                read_deadline=time.monotonic() + self._read_timeout_s,
                write_deadline=time.monotonic() + self._write_timeout_s,
                allow_unverified=allow_unverified,
            )
            total_net_ms += net_ms
            total_crc_ms += crc_ms
            total_decode_ms += dec_ms
            if hasher is not None:
                hasher.update(chunk_payload)
            if expected_total is None:
                expected_total = meta.chunk_count
                req_id = meta.request_id
            received += 1
            if received >= expected_total:
                break
            nxt_magic = bytearray(8)
            _recv_exact_into(
                self._sock,
                nxt_magic,
                deadline=time.monotonic() + self._read_timeout_s,
            )
            if bytes(nxt_magic) != chunk_magic:
                raise IntegrityError(
                    f"expected chunk {received}/{expected_total} magic {chunk_magic!r}, "
                    f"got {bytes(nxt_magic)!r}"
                )
            cur_magic_buf = nxt_magic

        try:
            summary, tensors = assembler.finalize()
        except CodecError as exc:
            raise IntegrityError(f"failed to finalize KV chunks for '{req_id}': {exc}") from exc

        chunk_crcs = list(assembler.chunk_crc32cs)
        agg_crc = _aggregate_chunk_crc32c(chunk_crcs)
        digest_hex = str(hasher.hexdigest()) if hasher is not None else None
        digest_match: bool | None = None
        if digest_hex is not None:
            digest_match = (
                True
                if expected_digest_hex is None
                else hmac.compare_digest(digest_hex, expected_digest_hex.lower())
            )
            if not digest_match:
                raise IntegrityError(f"TCP chunk stream {chosen} digest mismatch for '{req_id}'")
        elif expected_digest_hex is not None:
            raise IntegrityError("expected_digest_hex requires async_digest on chunked TCP")

        receipt = TransferReceipt(
            request_id=req_id,
            transport=self.kind.value,
            wire_bytes=assembler.total_wire_bytes,
            transfer_ms=total_net_ms,
            crc32c_ms=total_crc_ms,
            throughput_gbps=_compute_gbps(assembler.total_wire_bytes, total_net_ms),
            crc32c_hex=f"{agg_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=chosen,
            async_digest_hex=digest_hex,
            async_digest_match=digest_match,
            chunk_count=len(chunk_crcs),
            chunk_crc32c_hexes=tuple(f"{c:08x}" for c in chunk_crcs),
        )
        return req_id, summary, tensors, total_decode_ms, receipt

    def recv_snapshot_gpu(
        self,
        *,
        device: str | Any = "cuda",
        backend: str = "auto",
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    ) -> tuple[str, KvSnapshotHeader, Any, float, TransferReceipt, Any]:
        """Receive single frame or multi-chunk ``MAGKV02\\0`` snapshot straight to GPU VRAM.

        Reuses identical header validation, 256 MiB cap, admission budget, HMAC
        verification, socket deadlines, FAIL receipts, and CRC32C checks as
        :meth:`recv_snapshot`, replacing only CPU NumPy dequantization with
        :mod:`fabric.kv_codec_gpu`.
        """
        from fabric.kv_codec_gpu import (
            GpuDecodeTiming,
            GpuKvChunkAssembler,
            decode_kv_frame_gpu,
        )

        read_deadline = time.monotonic() + self._read_timeout_s
        write_deadline = time.monotonic() + self._write_timeout_s
        magic_buf = bytearray(8)
        _recv_exact_into(self._sock, magic_buf, deadline=read_deadline)
        magic = bytes(magic_buf)

        single_magic = FABTCP_HMAC_MAGIC if self._auth_key is not None else FABTCP_MAGIC
        chunk_magic = FABCHK_HMAC_MAGIC if self._auth_key is not None else FABCHK_MAGIC
        if magic == single_magic:
            req_id, payload, receipt = self._recv_fabtcp_after_magic(
                magic_buf,
                read_deadline=read_deadline,
                write_deadline=write_deadline,
                async_digest=async_digest,
                allow_unverified=allow_unverified,
                expected_digest_hex=expected_digest_hex,
                allow_unverified_async_digest=allow_unverified_async_digest,
            )
            header, tensors, gpu_timing = decode_kv_frame_gpu(
                payload,
                device=device,
                verify_checksum=True,
                allow_unverified=allow_unverified,
                expected_digest_hex=expected_digest_hex,
                allow_unverified_async_digest=allow_unverified_async_digest,
                max_frame_bytes=self._max_frame_bytes,
                max_decoded_bytes=max_decoded_bytes,
                backend=backend,
            )
            return req_id, header, tensors, gpu_timing.total_ms, receipt, gpu_timing

        if magic != chunk_magic:
            raise IntegrityError(f"bad TCP frame/chunk magic bytes: {magic!r}")

        assembler = GpuKvChunkAssembler(
            device=device,
            backend=backend,
            max_frame_bytes=self._max_frame_bytes,
            max_decoded_bytes=max_decoded_bytes,
            allow_unverified=allow_unverified,
            allow_unverified_async_digest=allow_unverified_async_digest,
        )
        chosen: DigestAlgo | None = select_digest_algo(async_digest) if async_digest else None
        hasher = _new_stream_hasher(chosen) if chosen is not None else None
        total_net_ms = 0.0
        total_crc_ms = 0.0
        total_decode_ms = 0.0

        cur_magic_buf = magic_buf
        expected_total: int | None = None
        req_id = ""
        received = 0
        while True:
            meta, chunk_payload, _hdr, net_ms, crc_ms, dec_ms = self._recv_fabchk_after_magic(
                cur_magic_buf,
                assembler=assembler,  # type: ignore[arg-type]
                read_deadline=time.monotonic() + self._read_timeout_s,
                write_deadline=time.monotonic() + self._write_timeout_s,
                allow_unverified=allow_unverified,
            )
            total_net_ms += net_ms
            total_crc_ms += crc_ms
            total_decode_ms += dec_ms
            if hasher is not None:
                hasher.update(chunk_payload)
            if expected_total is None:
                expected_total = meta.chunk_count
                req_id = meta.request_id
            received += 1
            if received >= expected_total:
                break
            nxt_magic = bytearray(8)
            _recv_exact_into(
                self._sock,
                nxt_magic,
                deadline=time.monotonic() + self._read_timeout_s,
            )
            if bytes(nxt_magic) != chunk_magic:
                raise IntegrityError(
                    f"expected chunk {received}/{expected_total} magic {chunk_magic!r}, "
                    f"got {bytes(nxt_magic)!r}"
                )
            cur_magic_buf = nxt_magic

        try:
            summary, tensors = assembler.finalize()
        except CodecError as exc:
            raise IntegrityError(f"failed to finalize KV chunks for '{req_id}': {exc}") from exc

        chunk_crcs = list(assembler.chunk_crc32cs)
        agg_crc = _aggregate_chunk_crc32c(chunk_crcs)
        digest_hex = str(hasher.hexdigest()) if hasher is not None else None
        digest_match: bool | None = None
        if digest_hex is not None:
            digest_match = (
                True
                if expected_digest_hex is None
                else hmac.compare_digest(digest_hex, expected_digest_hex.lower())
            )
            if not digest_match:
                raise IntegrityError(f"TCP chunk stream {chosen} digest mismatch for '{req_id}'")
        elif expected_digest_hex is not None:
            raise IntegrityError("expected_digest_hex requires async_digest on chunked TCP")

        receipt = TransferReceipt(
            request_id=req_id,
            transport=self.kind.value,
            wire_bytes=assembler.total_wire_bytes,
            transfer_ms=total_net_ms,
            crc32c_ms=total_crc_ms,
            throughput_gbps=_compute_gbps(assembler.total_wire_bytes, total_net_ms),
            crc32c_hex=f"{agg_crc:08x}",
            crc32c_ok=True,
            async_digest_algo=chosen,
            async_digest_hex=digest_hex,
            async_digest_match=digest_match,
            chunk_count=len(chunk_crcs),
            chunk_crc32c_hexes=tuple(f"{c:08x}" for c in chunk_crcs),
        )
        gpu_timing = GpuDecodeTiming(
            h2d_ms=assembler.h2d_ms,
            dequant_ms=assembler.dequant_ms,
            total_ms=total_decode_ms,
            backend=assembler.used_backend,
        )
        return req_id, summary, tensors, total_decode_ms, receipt, gpu_timing

    def close(self) -> None:
        try:
            self._sock.close()
        finally:
            if self._owns_verifier and self._verifier is not None:
                self._verifier.close()
                self._verifier = None


def send_magtcp01_frame(
    host: str,
    port: int,
    frame: bytes,
    *,
    timeout_s: float = 15.0,
    max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
) -> dict[str, Any]:
    """Send a ``MAGKV01\\0`` frame using the legacy cleartext ``MAGTCP01`` wire protocol.

    Used for cross-language binary interoperability testing with the Rust
    ``mag-roce-kv-bench --mode server --transport tcp`` reference binary.
    """
    eff_max = _validate_max_frame_bytes(max_frame_bytes)
    eff_timeout = _validate_timeout(timeout_s, "timeout_s")
    if len(frame) < HEADER_LEN or len(frame) > eff_max:
        raise IntegrityError(f"invalid MAGTCP01 frame length: {len(frame)} (max {eff_max})")
    header: KvSnapshotHeader = parse_header(frame, max_frame_bytes=eff_max)
    if header.schema_version != 1:
        raise CodecError("MAGTCP01 interop requires a MAGKV01 (schema_version=1) frame")
    raw_sha = hashlib.sha256(frame).digest()
    sha_hex = raw_sha.hex()
    with socket.create_connection((host, port), timeout=eff_timeout) as sock:
        _tune_socket(sock)
        _warn_if_cleartext_non_loopback(sock, None)
        deadline = time.monotonic() + eff_timeout
        t0 = time.perf_counter()
        _send_all(sock, MAGTCP_MAGIC, deadline=deadline)
        _send_all(sock, struct.pack(">Q", len(frame)), deadline=deadline)
        _send_all(sock, raw_sha, deadline=deadline)
        _send_all(sock, frame, deadline=deadline)
        receipt = _recv_len_json(sock, deadline=deadline)
        wall_ms = (time.perf_counter() - t0) * 1000.0
    if receipt.get("status") != "OK":
        raise IntegrityError(f"MAGTCP01 receiver rejected frame: {receipt}")
    if receipt.get("frame_sha256") != sha_hex:
        raise IntegrityError("MAGTCP01 receiver SHA-256 mismatch")
    receipt["client_wall_ms"] = round(wall_ms, 4)
    return receipt


def recv_magtcp01_frame(
    sock: socket.socket,
    *,
    max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
    io_timeout_s: float = _DEFAULT_IO_TIMEOUT_S,
) -> tuple[bytes, dict[str, Any]]:
    """Receive one ``MAGTCP01`` frame from Rust ``mag-roce-kv-bench --mode client``."""
    eff_max = _validate_max_frame_bytes(max_frame_bytes)
    eff_timeout = _validate_timeout(io_timeout_s, "io_timeout_s")
    deadline = time.monotonic() + eff_timeout
    sock.settimeout(eff_timeout)
    magic = bytearray(8)
    _recv_exact_into(sock, magic, deadline=deadline)
    if bytes(magic) != MAGTCP_MAGIC:
        raise IntegrityError(f"bad MAGTCP01 magic: {bytes(magic)!r}")
    len_buf = bytearray(8)
    _recv_exact_into(sock, len_buf, deadline=deadline)
    total = struct.unpack(">Q", len_buf)[0]
    if total < HEADER_LEN or total > eff_max:
        raise IntegrityError(f"invalid MAGTCP01 frame length: {total} (max {eff_max})")
    sha_buf = bytearray(32)
    _recv_exact_into(sock, sha_buf, deadline=deadline)
    expected_sha = bytes(sha_buf).hex()

    t0 = time.perf_counter()
    mag_hdr_buf = bytearray(HEADER_LEN)
    _recv_exact_into(sock, mag_hdr_buf, deadline=deadline)
    try:
        parsed_hdr = parse_header(mag_hdr_buf, max_frame_bytes=eff_max)
        if parsed_hdr.schema_version != 1:
            raise CodecError("MAGTCP01 requires MAGKV01 (schema_version=1)")
        if parsed_hdr.total_frame_len != total:
            raise CodecError(
                f"MAGTCP01 length ({total}) != MAGKV01 total_frame_len "
                f"({parsed_hdr.total_frame_len})"
            )
    except CodecError as exc:
        raise IntegrityError(f"invalid MAGKV01 header: {exc}") from exc

    body = bytearray(total)
    body[:HEADER_LEN] = mag_hdr_buf
    if total > HEADER_LEN:
        _recv_exact_into(sock, memoryview(body)[HEADER_LEN:], deadline=deadline)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    actual_sha = compute_digest_hex(body, "sha256")
    if not hmac.compare_digest(actual_sha, expected_sha):
        _send_len_json(
            sock,
            {
                "status": "FAIL",
                "iter": 0,
                "bytes": total,
                "frame_sha256": actual_sha,
                "header_sha256": "",
                "wall_ms": wall_ms,
                "throughput_gbps": 0.0,
                "error": "raw frame SHA-256 mismatch",
            },
            deadline=deadline,
        )
        raise IntegrityError("MAGTCP01 raw frame SHA-256 mismatch")

    try:
        view = decode_view(body, verify_checksum=True, max_frame_bytes=eff_max)
    except CodecError as exc:
        raise IntegrityError(f"invalid MAGKV01 frame: {exc}") from exc
    receipt = {
        "status": "OK",
        "iter": 0,
        "bytes": total,
        "frame_sha256": actual_sha,
        "header_sha256": view.header.sha256_hex,
        "wall_ms": wall_ms,
        "throughput_gbps": _compute_gbps(total, wall_ms),
        "error": None,
    }
    _send_len_json(sock, receipt, deadline=deadline)
    return bytes(body), receipt


@dataclass(frozen=True)
class RoceConfig:
    """Configuration for native 25GbE RoCEv2 RC-QP ``RDMA_WRITE_WITH_IMM`` transport."""

    ib_dev: str = "auto"
    gid_idx: int | None = 3
    bind_ip: str = ""
    peer_ip: str = ""
    oob_port: int = 43900
    slot_bytes: int = 2 * 1024 * 1024
    num_slots: int = 8
    timeout_s: int = 30
    helper_bin: str = ""


def probe_roce_device(
    ib_dev: str = "auto",
    *,
    helper_bin: str = "",
) -> dict[str, Any]:
    """Probe local RoCEv2 RDMA readiness without falling back to TCP.

    Checks ``/sys/class/infiniband`` first and optionally invokes a configured
    native helper binary (``mag-roce-kv-bench --mode probe``) when supplied.
    """
    if not ib_dev or "\x00" in ib_dev:
        raise RoceUnavailableError("invalid ib_dev name")

    ib_root = Path("/sys/class/infiniband")
    if not ib_root.is_dir():
        raise RoceUnavailableError(
            f"RDMA sysfs path '{ib_root}' not found; refusing silent TCP fallback"
        )
    available = sorted(p.name for p in ib_root.iterdir())
    if not available:
        raise RoceUnavailableError(
            "no RDMA devices present under /sys/class/infiniband; refusing silent TCP fallback"
        )
    if ib_dev != "auto" and ib_dev not in available:
        raise RoceUnavailableError(
            f"RDMA device '{ib_dev}' not found (available: {available}); "
            "refusing silent TCP fallback"
        )

    resolved_bin = helper_bin or os.environ.get("FABRIC_ROCE_HELPER_BIN", "")
    if resolved_bin:
        exe = shutil.which(resolved_bin) if not os.path.isabs(resolved_bin) else resolved_bin
        if not exe or not os.path.isfile(exe):
            raise RoceUnavailableError(f"configured RDMA helper binary not found: {resolved_bin}")
        proc = subprocess.run(
            [exe, "--mode", "probe", "--ib-dev", ib_dev],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            raise RoceUnavailableError(
                f"RDMA probe failed ({proc.returncode}): {proc.stderr.strip()}"
            )
        try:
            parsed = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RoceUnavailableError(f"RDMA probe returned invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise RoceUnavailableError("RDMA probe JSON output must be an object")
        return dict(parsed)

    selected = available[0] if ib_dev == "auto" else ib_dev
    return {"backend_mode": "sysfs", "dev_name": selected, "available_devs": available}


class RoceV2Transport(KvTransport):
    """Fail-closed adapter for native RC-QP ``RDMA_WRITE_WITH_IMM`` RoCEv2 transport.

    Requires an active Ethernet RoCEv2 device and ``libibverbs``/helper binary;
    never falls back silently to TCP.
    """

    kind = TransportKind.ROCEV2

    def __init__(self, config: RoceConfig) -> None:
        self.config = config
        self.probe_info = probe_roce_device(config.ib_dev, helper_bin=config.helper_bin)
        if not config.helper_bin and not os.environ.get("FABRIC_ROCE_HELPER_BIN", ""):
            raise RoceUnavailableError(
                "RoCEv2 device detected, but no native RC-QP helper binary configured "
                "(set RoceConfig.helper_bin or FABRIC_ROCE_HELPER_BIN); "
                "refusing silent TCP fallback"
            )

    def send_frame(
        self,
        request_id: str,
        frame: bytes | bytearray | memoryview,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        raise RoceUnavailableError(
            "live RC-QP RDMA_WRITE_WITH_IMM execution requires paired RoCEv2 endpoints; "
            f"request '{request_id}' ({len(frame)} bytes) aborted without TCP fallback"
        )

    def recv_frame(
        self,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> tuple[str, bytes | bytearray, TransferReceipt]:
        raise RoceUnavailableError(
            "live RC-QP RDMA_WRITE_WITH_IMM receive requires paired RoCEv2 endpoints; "
            "aborted without TCP fallback"
        )

    def send_chunk(
        self,
        chunk: KvChunk | Any,
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        raise RoceUnavailableError(
            "live RC-QP RDMA_WRITE_WITH_IMM chunk send requires paired RoCEv2 endpoints; "
            f"request '{chunk.meta.request_id}' chunk {chunk.meta.chunk_index} "
            "aborted without TCP fallback"
        )

    def send_chunks(
        self,
        chunks: list[KvChunk],
        *,
        async_digest: DigestAlgo | None = None,
    ) -> TransferReceipt:
        raise RoceUnavailableError(
            "live RC-QP RDMA_WRITE_WITH_IMM chunked send requires paired RoCEv2 endpoints; "
            f"{len(chunks)} chunk(s) aborted without TCP fallback"
        )

    def recv_snapshot(
        self,
        *,
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    ) -> tuple[str, KvSnapshotHeader, KvTensors, float, TransferReceipt]:
        raise RoceUnavailableError(
            "live RC-QP RDMA_WRITE_WITH_IMM snapshot receive requires paired RoCEv2 endpoints; "
            "aborted without TCP fallback"
        )

    def recv_snapshot_gpu(
        self,
        *,
        device: str | Any = "cuda",
        backend: str = "auto",
        async_digest: DigestAlgo | None = None,
        allow_unverified: bool = False,
        expected_digest_hex: str | None = None,
        allow_unverified_async_digest: bool = False,
        max_decoded_bytes: int = DEFAULT_MAX_DECODED_BYTES,
    ) -> tuple[str, KvSnapshotHeader, Any, float, TransferReceipt, Any]:
        _ = (device, backend)
        raise RoceUnavailableError(
            "live RC-QP RDMA_WRITE_WITH_IMM GPU snapshot receive requires paired RoCEv2 "
            "endpoints; aborted without TCP fallback"
        )

    def close(self) -> None:
        return None
