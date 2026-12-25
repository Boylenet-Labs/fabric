# SPDX-License-Identifier: Apache-2.0
"""Optional non-blocking JSON/HTTPS event emitter for 3D flow telemetry.

Disabled by default (``url=""``) so the library remains 100% standalone with
zero outbound network activity unless the operator explicitly supplies
``--observatory-url``.

Security controls:
- Non-loopback endpoints MUST use ``https://`` and appear in ``allowed_hosts``
  (loopback ``http://`` is allowed strictly for local testing/dashboards).
- All HTTP redirects (301/302/303/307/308) are blocked fail-closed.
- Raw ``request_id``, ``src_node``, ``dst_node``, and ``model_id`` values are
  pseudonymized per emitter session with HMAC-SHA256; categorical fields are
  strictly allowlisted; arbitrary ``extra`` payloads are stripped completely.
- Serialized JSON payloads are strictly bounded (default 4096 bytes), and
  ``flush()`` waits on a ``threading.Condition`` without spawning threads.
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
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

EVENT_SCHEMA = "fabric.kv_flow.v1"
DEFAULT_MAX_PAYLOAD_BYTES = 4096
_MIN_PAYLOAD_BYTES = 128
_MAX_PAYLOAD_BYTES_CEILING = 65536
_MAX_QUEUE_CEILING = 4096
_MAX_TIMEOUT_S = 60.0

_ALLOWED_STAGES = frozenset(
    {"prefill_start", "tx_start", "tx_done", "decode_start", "decode_done"}
)
_ALLOWED_TRANSPORTS = frozenset({"loopback", "tcp_zerocopy", "rocev2"})
_ALLOWED_ENCODINGS = frozenset({"fp16", "k8v4", "k4v4", "k4v4_l01", "k3v2", "k2v3", "k2v2"})
_ALLOWED_CHECKSUM_MODES = frozenset(
    {"none", "crc32c", "crc32c_async_sha256", "crc32c_async_blake3"}
)
_ALLOWED_ASYNC_DIGEST_STATUS = frozenset({"skipped", "ok", "mismatch"})
_ALLOWED_EVENT_FIELDS = frozenset(
    {
        "schema",
        "event_type",
        "timestamp_utc",
        "request_id",
        "stage",
        "src_node",
        "dst_node",
        "transport",
        "encoding",
        "model_id",
        "num_layers",
        "seq_len",
        "dense_bytes",
        "wire_bytes",
        "compression_ratio",
        "checksum_mode",
        "checksum_ms",
        "transfer_ms",
        "throughput_gbps",
        "ttft_ms",
        "decode_tok_s",
        "crc32c_ok",
        "async_digest_status",
    }
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler rejecting all 3xx HTTP redirects."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"observatory HTTP redirect blocked ({code})",
            headers,
            fp,
        )


def _is_loopback_host(hostname: str) -> bool:
    norm = hostname.strip().lower().rstrip(".")
    if norm == "localhost":
        return True
    try:
        return ipaddress.ip_address(norm).is_loopback
    except ValueError:
        return False


def _sanitize_enum(value: str, allowed: frozenset[str], fallback: str = "other") -> str:
    norm = value.strip().lower()
    return norm if norm in allowed else fallback


def _sanitize_float(value: float | None) -> float | None:
    if value is None:
        return None
    f = float(value)
    return round(f, 4) if math.isfinite(f) else None


def _pseudonymize(key: bytes, prefix: str, raw: str) -> str:
    digest = hmac.new(key, f"{prefix}:{raw}".encode(), hashlib.sha256).hexdigest()[:16]
    return f"{prefix}:{digest}"


@dataclass(frozen=True)
class FlowEvent:
    """Allowlisted, redacted disaggregated prefill->KV->decode event payload."""

    schema: str
    event_type: str
    timestamp_utc: str
    request_id: str
    stage: str
    src_node: str
    dst_node: str
    transport: str
    encoding: str
    model_id: str
    num_layers: int
    seq_len: int
    dense_bytes: int
    wire_bytes: int
    compression_ratio: float
    checksum_mode: str
    checksum_ms: float | None = None
    transfer_ms: float | None = None
    throughput_gbps: float | None = None
    ttft_ms: float | None = None
    decode_tok_s: float | None = None
    crc32c_ok: bool | None = None
    async_digest_status: str | None = None

    def to_json_bytes(self, *, max_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> bytes:
        payload: dict[str, Any] = {}
        for field in _ALLOWED_EVENT_FIELDS:
            val = getattr(self, field)
            if val is not None:
                payload[field] = val
        raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(raw) > max_bytes:
            raise ValueError(
                f"observatory event payload ({len(raw)} bytes) exceeds cap ({max_bytes} bytes)"
            )
        return raw


class ObservatoryEmitter:
    """Bounded, non-blocking background HTTP POST emitter (disabled when ``url == ''``)."""

    def __init__(
        self,
        url: str = "",
        *,
        max_queue: int = 256,
        timeout_s: float = 0.5,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        allowed_hosts: Collection[str] | None = None,
        allow_insecure_http: bool = False,
    ) -> None:
        if max_queue < 1 or max_queue > _MAX_QUEUE_CEILING:
            raise ValueError(f"max_queue must be in [1, {_MAX_QUEUE_CEILING}] (got {max_queue})")
        if not math.isfinite(timeout_s) or timeout_s <= 0.0 or timeout_s > _MAX_TIMEOUT_S:
            raise ValueError(
                f"timeout_s must be finite in (0, {_MAX_TIMEOUT_S}] (got {timeout_s!r})"
            )
        if max_payload_bytes < _MIN_PAYLOAD_BYTES or max_payload_bytes > _MAX_PAYLOAD_BYTES_CEILING:
            raise ValueError(
                f"max_payload_bytes must be in [{_MIN_PAYLOAD_BYTES}, "
                f"{_MAX_PAYLOAD_BYTES_CEILING}] (got {max_payload_bytes})"
            )

        self.url = url.strip()
        self._allowed_hosts = (
            frozenset(h.strip().lower().rstrip(".") for h in allowed_hosts if h.strip())
            if allowed_hosts is not None
            else None
        )
        if self.url:
            if any(ch in self.url for ch in ("\r", "\n", "\x00")):
                raise ValueError("observatory URL contains forbidden control characters")
            parts = urllib.parse.urlsplit(self.url)
            if parts.scheme not in {"http", "https"} or not parts.netloc or not parts.hostname:
                raise ValueError(
                    f"observatory URL must use http:// or https:// with a host (got {self.url!r})"
                )
            if parts.username is not None or parts.password is not None:
                raise ValueError("observatory URL must not embed credentials")
            if parts.fragment:
                raise ValueError("observatory URL must not contain a fragment")
            host = parts.hostname.strip().lower().rstrip(".")
            is_loopback = _is_loopback_host(host)
            if self._allowed_hosts is not None:
                if host not in self._allowed_hosts:
                    raise ValueError(
                        f"observatory host {host!r} is not in allowed_hosts"
                    )
            elif not is_loopback:
                raise ValueError(
                    "observatory non-loopback URL requires explicit allowed_hosts allowlist"
                )
            if parts.scheme == "http" and not is_loopback and not allow_insecure_http:
                raise ValueError(
                    "observatory URL must use https:// for non-loopback hosts "
                    "(set allow_insecure_http=True to override)"
                )

        self.timeout_s = float(timeout_s)
        self.max_payload_bytes = int(max_payload_bytes)
        self.enabled = bool(self.url)
        self.emitted_count = 0
        self.sent_count = 0
        self.dropped_count = 0
        self.failed_count = 0
        self._redact_key = os.urandom(16)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._unfinished = 0
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._opener = urllib.request.build_opener(_NoRedirectHandler())
        self._thread: threading.Thread | None = None
        if self.enabled:
            self._thread = threading.Thread(
                target=self._run,
                name="fabric-observatory-emitter",
                daemon=True,
            )
            self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            if item is None:
                self._queue.task_done()
                return
            try:
                if len(item) > self.max_payload_bytes:
                    with self._lock:
                        self.failed_count += 1
                    continue
                req = urllib.request.Request(
                    self.url,
                    data=item,
                    method="POST",
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with self._opener.open(req, timeout=self.timeout_s) as resp:
                        resp.read(64)
                    with self._lock:
                        self.sent_count += 1
                except (urllib.error.URLError, TimeoutError, OSError):
                    with self._lock:
                        self.failed_count += 1
            finally:
                with self._cond:
                    self._unfinished = max(0, self._unfinished - 1)
                    if self._unfinished == 0:
                        self._cond.notify_all()
                self._queue.task_done()

    def emit(
        self,
        *,
        request_id: str,
        stage: str,
        src_node: str,
        dst_node: str,
        transport: str,
        encoding: str,
        model_id: str,
        num_layers: int,
        seq_len: int,
        dense_bytes: int,
        wire_bytes: int,
        checksum_mode: str = "crc32c",
        checksum_ms: float | None = None,
        transfer_ms: float | None = None,
        throughput_gbps: float | None = None,
        ttft_ms: float | None = None,
        decode_tok_s: float | None = None,
        crc32c_ok: bool | None = None,
        async_digest_status: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """Enqueue a redacted, allowlisted flow event without blocking serving.

        Arbitrary ``extra`` dictionaries are intentionally stripped and never
        serialized to outbound telemetry.
        """
        _ = extra
        if not self.enabled:
            return False
        ratio = (dense_bytes / wire_bytes) if wire_bytes > 0 else 1.0
        safe_ratio = _sanitize_float(ratio)
        safe_async_status = (
            _sanitize_enum(async_digest_status, _ALLOWED_ASYNC_DIGEST_STATUS, "") or None
            if async_digest_status is not None
            else None
        )
        event = FlowEvent(
            schema=EVENT_SCHEMA,
            event_type="kv_transfer_flow",
            timestamp_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            request_id=_pseudonymize(self._redact_key, "req", request_id),
            stage=_sanitize_enum(stage, _ALLOWED_STAGES),
            src_node=_pseudonymize(self._redact_key, "node", src_node),
            dst_node=_pseudonymize(self._redact_key, "node", dst_node),
            transport=_sanitize_enum(transport, _ALLOWED_TRANSPORTS),
            encoding=_sanitize_enum(encoding, _ALLOWED_ENCODINGS),
            model_id=_pseudonymize(self._redact_key, "model", model_id),
            num_layers=max(0, int(num_layers)),
            seq_len=max(0, int(seq_len)),
            dense_bytes=max(0, int(dense_bytes)),
            wire_bytes=max(0, int(wire_bytes)),
            compression_ratio=safe_ratio if safe_ratio is not None else 1.0,
            checksum_mode=_sanitize_enum(checksum_mode, _ALLOWED_CHECKSUM_MODES),
            checksum_ms=_sanitize_float(checksum_ms),
            transfer_ms=_sanitize_float(transfer_ms),
            throughput_gbps=_sanitize_float(throughput_gbps),
            ttft_ms=_sanitize_float(ttft_ms),
            decode_tok_s=_sanitize_float(decode_tok_s),
            crc32c_ok=bool(crc32c_ok) if crc32c_ok is not None else None,
            async_digest_status=safe_async_status,
        )
        try:
            raw = event.to_json_bytes(max_bytes=self.max_payload_bytes)
        except ValueError:
            with self._lock:
                self.dropped_count += 1
            return False

        with self._cond:
            if self._stop.is_set():
                return False
            try:
                self._queue.put_nowait(raw)
            except queue.Full:
                self.dropped_count += 1
                return False
            self._unfinished += 1
            self.emitted_count += 1
            return True

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "emitted_count": self.emitted_count,
                "sent_count": self.sent_count,
                "dropped_count": self.dropped_count,
                "failed_count": self.failed_count,
            }

    def flush(self, timeout_s: float = 2.0) -> bool:
        """Wait up to ``timeout_s`` for queued events to drain (zero threads spawned)."""
        if not self.enabled:
            return True
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while self._unfinished > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=remaining)
            return True

    def close(self, timeout_s: float = 2.0) -> None:
        if not self.enabled or self._stop.is_set():
            return
        self._stop.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(None)
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)

    def __enter__(self) -> ObservatoryEmitter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
