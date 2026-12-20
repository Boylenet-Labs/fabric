# SPDX-License-Identifier: Apache-2.0
"""End-to-end transport, mock-model disaggregated handoff, and Observatory emitter tests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from fabric.decode_worker import DecodeWorker, NumpyDynamicCache, run_disaggregated_loopback
from fabric.kv_codec import KvEncoding, ModelProfile, encode_kv_frame
from fabric.observatory_emitter import EVENT_SCHEMA, ObservatoryEmitter
from fabric.prefill_worker import MockQwen3Model, PrefillWorker
from fabric.transport import (
    IntegrityError,
    RoceConfig,
    RoceUnavailableError,
    RoceV2Transport,
    TcpZeroCopyTransport,
    make_loopback_pair,
)


def test_loopback_e2e_mock_disaggregated_all_encodings() -> None:
    baseline_tokens: list[int] | None = None
    for enc in (
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ):
        p_res, d_res = run_disaggregated_loopback(
            request_id=f"req-{enc.cli_name}",
            profile=ModelProfile.TINY,
            seq_len=64,
            encoding=enc,
            max_new_tokens=8,
        )
        assert d_res.crc32c_ok is True
        assert d_res.wire_bytes == p_res.wire_bytes
        assert d_res.ttft_ms >= 0.0
        assert d_res.decode_tok_s > 0.0
        assert len(d_res.tokens_generated) == 8
        if enc is KvEncoding.DENSE_FP16:
            baseline_tokens = d_res.tokens_generated
            assert d_res.compression_ratio < 1.01
        elif enc is KvEncoding.AFFINE_K8V4:
            assert d_res.compression_ratio > 2.1
            assert d_res.tokens_generated == baseline_tokens
        else:
            # TINY has only 4 layers, so keeping 2/4 K layers in FP16 yields ~2.18x shrink
            # (vs 3.47x on 28-layer Qwen3-1.7B and 3.66x on 64-layer Qwen3-32B).
            assert d_res.compression_ratio > 2.15


def test_tcp_zerocopy_e2e_handoff_and_async_digest() -> None:
    shape = ModelProfile.TINY.shape(64)
    model = MockQwen3Model(shape)
    ids = [(i * 5 + 1) % model.vocab_size for i in range(64)]

    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    captured: dict[str, Any] = {}
    errors: list[BaseException] = []

    def _decode_server() -> None:
        try:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(conn) as srv:
                worker = DecodeWorker(srv, model_id="tiny", async_digest="sha256")
                captured["tel"] = worker.recv_and_generate(
                    mock_model=model,
                    last_prompt_token=ids[-1],
                    max_new_tokens=6,
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_decode_server, daemon=True)
    t.start()

    with TcpZeroCopyTransport.connect("127.0.0.1", port) as cli:
        prefill = PrefillWorker(
            cli,
            model_id="tiny",
            encoding=KvEncoding.ROTATED_K4V4_L01_FP16,
            async_digest="sha256",
        )
        p_res = prefill.run_prefill_and_send("tcp-req-1", ids, mock_model=model)

    t.join(timeout=10.0)
    assert not errors
    tel = captured["tel"]
    assert tel.request_id == "tcp-req-1"
    assert tel.transport == "tcp_zerocopy"
    assert tel.encoding == "k4v4_l01"
    assert tel.crc32c_ok is True
    assert tel.async_digest_algo == "sha256"
    assert tel.async_digest_hex == p_res.receipt.async_digest_hex
    assert len(tel.tokens_generated) == 6


def test_loopback_corruption_injection_rejected() -> None:
    def _flip_byte(buf: bytearray) -> None:
        buf[-1] ^= 0x40

    tx, rx = make_loopback_pair(corrupt_fn=_flip_byte)
    shape = ModelProfile.TINY.shape(16)
    kv, _ = MockQwen3Model(shape).prefill(list(range(16)))
    frame = encode_kv_frame(kv.keys, kv.values, KvEncoding.AFFINE_K8V4)
    with tx, rx:
        tx.send_frame("bad-1", frame)
        with pytest.raises(IntegrityError, match="CRC32C mismatch"):
            rx.recv_frame()


def test_tcp_corruption_rejected_with_fail_receipt() -> None:
    import socket
    import struct

    from fabric.checksum import crc32c
    from fabric.transport import FABTCP_MAGIC

    shape = ModelProfile.TINY.shape(16)
    kv, _ = MockQwen3Model(shape).prefill(list(range(16)))
    frame = bytearray(encode_kv_frame(kv.keys, kv.values, KvEncoding.AFFINE_K8V4))
    good_crc = crc32c(frame)
    frame[200] ^= 0x08  # corrupt key payload while advertising original CRC32C

    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    srv_err: list[BaseException] = []

    def _server() -> None:
        try:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(conn) as srv:
                srv.recv_frame()
        except BaseException as exc:
            srv_err.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_server, daemon=True)
    t.start()

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        req = b"corrupt-tcp"
        sock.sendall(struct.pack("<8sQII", FABTCP_MAGIC, len(frame), len(req), good_crc))
        sock.sendall(req)
        sock.sendall(frame)
        rlen = struct.unpack(">I", sock.recv(4))[0]
        receipt = json.loads(sock.recv(rlen).decode("utf-8"))
        assert receipt["status"] == "FAIL"

    t.join(timeout=5.0)
    assert srv_err and isinstance(srv_err[0], IntegrityError)


def test_rocev2_fails_closed_without_silent_tcp_fallback() -> None:
    with pytest.raises(RoceUnavailableError, match="refusing silent TCP fallback"):
        RoceV2Transport(RoceConfig(ib_dev="nonexistent_roce0"))


def test_numpy_dynamic_cache_append() -> None:
    shape = ModelProfile.TINY.shape(8)
    kv, _ = MockQwen3Model(shape).prefill(list(range(8)))
    cache = NumpyDynamicCache(kv)
    assert cache.num_layers == shape.num_layers
    assert cache.seq_len == 8
    cache.append_token(0, kv.keys[0, :, :1, :], kv.values[0, :, :1, :])
    assert cache.key_cache[0].shape[1] == 9


def test_observatory_emitter_disabled_by_default_and_posts_when_enabled() -> None:
    # Disabled by default -> emits nothing and never spawns a thread.
    with ObservatoryEmitter() as disabled:
        assert disabled.enabled is False
        assert (
            disabled.emit(
                request_id="r0",
                stage="tx_done",
                src_node="a",
                dst_node="b",
                transport="loopback",
                encoding="k8v4",
                model_id="tiny",
                num_layers=4,
                seq_len=32,
                dense_bytes=1024,
                wire_bytes=512,
            )
            is False
        )
        assert disabled.stats()["emitted_count"] == 0

    received: list[dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(n).decode("utf-8")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        with ObservatoryEmitter(f"http://127.0.0.1:{port}/events", timeout_s=1.0) as emitter:
            assert emitter.enabled is True
            run_disaggregated_loopback(
                request_id="obs-1",
                profile=ModelProfile.TINY,
                seq_len=32,
                encoding=KvEncoding.AFFINE_K8V4,
                max_new_tokens=4,
                observatory_url=f"http://127.0.0.1:{port}/events",
            )
            emitter.emit(
                request_id="obs-2",
                stage="tx_done",
                src_node="prefill-0",
                dst_node="decode-0",
                transport="loopback",
                encoding="k8v4",
                model_id="tiny",
                num_layers=4,
                seq_len=32,
                dense_bytes=4096,
                wire_bytes=2048,
                transfer_ms=0.25,
                throughput_gbps=65.5,
                crc32c_ok=True,
            )
            emitter.flush(timeout_s=2.0)
            assert emitter.stats()["sent_count"] == 1
    finally:
        server.shutdown()
        server.server_close()

    assert len(received) >= 2
    assert all(ev["schema"] == EVENT_SCHEMA for ev in received)
    assert any(ev["stage"] == "decode_done" for ev in received)


def test_hardened_emitter_loopback_and_magtcp01_guards() -> None:
    import socket
    import struct

    from fabric.transport import MAGTCP_MAGIC, recv_magtcp01_frame

    # ObservatoryEmitter allows only http/https with host.
    for bad_url in ("file:///etc/passwd", "ftp://127.0.0.1/events", "http://", "javascript:1"):
        with pytest.raises(ValueError, match="http:// or https://"):
            ObservatoryEmitter(bad_url)

    # LoopbackTransport does not retain completed futures in _pending_digests.
    tx, rx = make_loopback_pair()
    shape = ModelProfile.TINY.shape(16)
    kv, _ = MockQwen3Model(shape).prefill(list(range(16)))
    frame = encode_kv_frame(kv.keys, kv.values, KvEncoding.AFFINE_K8V4)
    with tx, rx:
        rec = tx.send_frame("digest-clean", frame, async_digest="sha256")
        assert rec.async_digest_match is True
        assert tx._pending_digests == {}
        rx.recv_frame()

    # recv_magtcp01_frame rejects oversized length before allocating bytearray(total).
    s_srv, s_cli = socket.socketpair()
    try:
        s_cli.sendall(MAGTCP_MAGIC)
        s_cli.sendall(struct.pack(">Q", 16 * 1024 * 1024 * 1024))
        with pytest.raises(IntegrityError, match="invalid MAGTCP01 frame length"):
            recv_magtcp01_frame(s_srv, max_frame_bytes=4096)
    finally:
        s_srv.close()
        s_cli.close()


def test_transport_oversized_frame_and_header_rejected_before_alloc() -> None:
    import socket
    import struct

    from fabric.kv_codec import HEADER_LEN
    from fabric.transport import FABTCP_MAGIC, MAGTCP_MAGIC, recv_magtcp01_frame

    # 1. Peer declaring 16 GiB over FABTCP02 is rejected before allocating payload.
    s_srv, s_cli = socket.socketpair()
    try:
        with TcpZeroCopyTransport(s_srv, io_timeout_s=1.0) as tr:
            s_cli.sendall(struct.pack("<8sQII", FABTCP_MAGIC, 16 * 1024**3, 3, 0))
            with pytest.raises(IntegrityError, match="invalid frame length"):
                tr.recv_frame()
    finally:
        s_cli.close()

    # 2. Peer declaring frame smaller than HEADER_LEN is rejected.
    s_srv2, s_cli2 = socket.socketpair()
    try:
        with TcpZeroCopyTransport(s_srv2, io_timeout_s=1.0) as tr2:
            s_cli2.sendall(struct.pack("<8sQII", FABTCP_MAGIC, HEADER_LEN - 1, 3, 0))
            with pytest.raises(IntegrityError, match="invalid frame length"):
                tr2.recv_frame()
    finally:
        s_cli2.close()

    # 3. Peer declaring allowed size (e.g. 64 MiB) with non-MAGKV 192-byte header is rejected
    #    after reading only 192 bytes (never allocates 64 MiB).
    s_srv3, s_cli3 = socket.socketpair()
    srv_err: list[BaseException] = []

    def _run_srv() -> None:
        try:
            with TcpZeroCopyTransport(s_srv3, io_timeout_s=1.0) as tr3:
                tr3.recv_frame()
        except BaseException as exc:
            srv_err.append(exc)

    t = threading.Thread(target=_run_srv, daemon=True)
    t.start()
    try:
        s_cli3.sendall(struct.pack("<8sQII", FABTCP_MAGIC, 64 * 1024 * 1024, 3, 0))
        s_cli3.sendall(b"req")
        s_cli3.sendall(b"X" * HEADER_LEN)
        rlen = struct.unpack(">I", s_cli3.recv(4))[0]
        receipt = json.loads(s_cli3.recv(rlen).decode("utf-8"))
        assert receipt["status"] == "FAIL"
    finally:
        t.join(timeout=5.0)
        s_cli3.close()
    assert srv_err and isinstance(srv_err[0], IntegrityError)
    assert "bad MAGKV magic" in str(srv_err[0])

    # 4. MAGTCP01 rejects undersized frame (< HEADER_LEN).
    s_srv4, s_cli4 = socket.socketpair()
    try:
        s_cli4.sendall(MAGTCP_MAGIC)
        s_cli4.sendall(struct.pack(">Q", 16))
        with pytest.raises(IntegrityError, match="invalid MAGTCP01 frame length"):
            recv_magtcp01_frame(s_srv4, max_frame_bytes=4096)
    finally:
        s_srv4.close()
        s_cli4.close()


def test_transport_socket_deadlines_and_no_unbounded_timeout() -> None:
    import socket

    from fabric.transport import TransportError

    # Connected socket keeps a finite timeout (never None).
    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    srv_sock: socket.socket | None = None
    try:
        def _accept_and_stall() -> None:
            nonlocal srv_sock
            srv_sock, _ = listener.accept()

        t = threading.Thread(target=_accept_and_stall, daemon=True)
        t.start()
        with TcpZeroCopyTransport.connect("127.0.0.1", port, io_timeout_s=0.15) as cli:
            assert isinstance(cli, TcpZeroCopyTransport)
            assert cli._sock.gettimeout() is not None
            assert cli._sock.gettimeout() == pytest.approx(0.15, abs=0.05)
            with pytest.raises(TransportError, match="timed out|deadline exceeded"):
                cli.recv_frame()
        t.join(timeout=5.0)
    finally:
        if srv_sock is not None:
            srv_sock.close()
        listener.close()


def test_loopback_mutable_buffer_isolation() -> None:
    tx, rx = make_loopback_pair()
    shape = ModelProfile.TINY.shape(16)
    kv, _ = MockQwen3Model(shape).prefill(list(range(16)))
    orig = encode_kv_frame(kv.keys, kv.values, KvEncoding.AFFINE_K8V4)
    mutable = bytearray(orig)
    with tx, rx:
        tx.send_frame("mut-safe", mutable)
        # Mutate caller-owned buffer immediately after send_frame returns.
        mutable[:] = b"\xff" * len(mutable)
        req_id, received, rec = rx.recv_frame()
    assert req_id == "mut-safe"
    assert isinstance(received, bytes)
    assert received == orig
    assert rec.crc32c_ok is True


def test_tcp_hmac_auth_and_cleartext_warning() -> None:
    import os
    import socket
    import struct
    import warnings

    from fabric.checksum import crc32c
    from fabric.transport import FABTCP_MAGIC

    shape = ModelProfile.TINY.shape(16)
    kv, _ = MockQwen3Model(shape).prefill(list(range(16)))
    frame = encode_kv_frame(kv.keys, kv.values, KvEncoding.AFFINE_K8V4)
    shared_key = os.urandom(32)
    wrong_key = os.urandom(32)

    # Positive control: matching auth_key succeeds with FABTCP2H.
    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    errs: list[BaseException] = []

    def _srv_ok() -> None:
        try:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(conn, auth_key=shared_key, io_timeout_s=2.0) as srv:
                srv.recv_frame()
        except BaseException as exc:
            errs.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_srv_ok, daemon=True)
    t.start()
    with TcpZeroCopyTransport.connect(
        "127.0.0.1", port, auth_key=shared_key, io_timeout_s=2.0
    ) as cli:
        rec = cli.send_frame("hmac-ok", frame)
        assert rec.crc32c_ok is True
    t.join(timeout=5.0)
    assert not errs

    # Negative control: mismatched auth_key rejected with IntegrityError.
    listener2, port2 = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    srv_err: list[BaseException] = []

    def _srv_bad() -> None:
        try:
            conn, _ = listener2.accept()
            with TcpZeroCopyTransport(conn, auth_key=shared_key, io_timeout_s=2.0) as srv:
                srv.recv_frame()
        except BaseException as exc:
            srv_err.append(exc)
        finally:
            listener2.close()

    t2 = threading.Thread(target=_srv_bad, daemon=True)
    t2.start()
    with (
        TcpZeroCopyTransport.connect(
            "127.0.0.1", port2, auth_key=wrong_key, io_timeout_s=2.0
        ) as cli2,
        pytest.raises(IntegrityError, match="HMAC authentication failed"),
    ):
        cli2.send_frame("hmac-bad", frame)
    t2.join(timeout=5.0)
    assert srv_err and isinstance(srv_err[0], IntegrityError)

    # Negative control: downgrade from FABTCP2H to cleartext FABTCP02 rejected.
    s_srv, s_cli = socket.socketpair()
    try:
        with TcpZeroCopyTransport(s_srv, auth_key=shared_key, io_timeout_s=1.0) as srv3:
            s_cli.sendall(struct.pack("<8sQII", FABTCP_MAGIC, len(frame), 4, crc32c(frame)))
            with pytest.raises(IntegrityError, match="bad TCP frame magic"):
                srv3.recv_frame()
    finally:
        s_cli.close()

    # Non-loopback cleartext socket emits UserWarning (using RFC 5737 doc address).
    class _FakeRemoteSocket:
        family = socket.AF_INET

        def __init__(self, inner: socket.socket) -> None:
            self._inner = inner

        def getpeername(self) -> tuple[str, int]:
            return ("192.0.2.10", 43900)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    s_a, s_b = socket.socketpair()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            TcpZeroCopyTransport(_FakeRemoteSocket(s_a))  # type: ignore[arg-type]
        assert any("cleartext/unauthenticated" in str(w.message) for w in caught)
    finally:
        s_a.close()
        s_b.close()


def test_observatory_hardening_redirects_allowlist_redaction_cap_and_flush() -> None:
    import time

    # 1. URL scheme, credentials, non-loopback HTTP, and missing allowlist fail closed.
    with pytest.raises(ValueError, match="must not embed credentials"):
        ObservatoryEmitter(
            "https://user:pass@observatory.example/events",
            allowed_hosts=["observatory.example"],
        )
    with pytest.raises(ValueError, match="must use https:// for non-loopback"):
        ObservatoryEmitter(
            "http://observatory.example/events",
            allowed_hosts=["observatory.example"],
        )
    with pytest.raises(ValueError, match="requires explicit allowed_hosts"):
        ObservatoryEmitter("https://observatory.example/events")
    with pytest.raises(ValueError, match="not in allowed_hosts"):
        ObservatoryEmitter(
            "https://evil.example/events",
            allowed_hosts=["observatory.example"],
        )

    # 2. HTTP 302 and 307 redirects MUST be refused (trap server gets 0 requests).
    trap_hits: list[str] = []

    class _TrapHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            trap_hits.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    trap_srv = HTTPServer(("127.0.0.1", 0), _TrapHandler)
    trap_port = trap_srv.server_address[1]
    trap_thread = threading.Thread(target=trap_srv.serve_forever, daemon=True)
    trap_thread.start()

    redirect_codes = [302, 307]
    code_idx = 0

    class _RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal code_idx
            code = redirect_codes[code_idx % len(redirect_codes)]
            code_idx += 1
            self.send_response(code)
            self.send_header("Location", f"http://127.0.0.1:{trap_port}/steal")
            self.end_headers()

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    redir_srv = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    redir_port = redir_srv.server_address[1]
    redir_thread = threading.Thread(target=redir_srv.serve_forever, daemon=True)
    redir_thread.start()
    try:
        with ObservatoryEmitter(f"http://127.0.0.1:{redir_port}/events", timeout_s=1.0) as em:
            for i in range(2):
                assert em.emit(
                    request_id=f"redir-{i}",
                    stage="tx_done",
                    src_node="a",
                    dst_node="b",
                    transport="loopback",
                    encoding="k8v4",
                    model_id="tiny",
                    num_layers=4,
                    seq_len=32,
                    dense_bytes=1024,
                    wire_bytes=512,
                )
            assert em.flush(timeout_s=2.0) is True
            assert em.stats()["failed_count"] == 2
            assert em.stats()["sent_count"] == 0
    finally:
        redir_srv.shutdown()
        redir_srv.server_close()
        trap_srv.shutdown()
        trap_srv.server_close()
    assert trap_hits == []

    # 3. Redaction, allowlisting, extra stripping, and serialized payload cap.
    captured_bodies: list[bytes] = []

    class _CaptureHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            captured_bodies.append(self.rfile.read(n))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    cap_srv = HTTPServer(("127.0.0.1", 0), _CaptureHandler)
    cap_port = cap_srv.server_address[1]
    cap_thread = threading.Thread(target=cap_srv.serve_forever, daemon=True)
    cap_thread.start()
    try:
        with ObservatoryEmitter(
            f"http://127.0.0.1:{cap_port}/events",
            timeout_s=1.0,
            max_payload_bytes=512,
        ) as em:
            raw_req = "sensitive-req-42"
            raw_src = "internal-prefill-box"
            raw_dst = "internal-decode-box"
            raw_model = "private-model-weights"
            assert em.emit(
                request_id=raw_req,
                stage="unexpected_stage",
                src_node=raw_src,
                dst_node=raw_dst,
                transport="loopback",
                encoding="k8v4",
                model_id=raw_model,
                num_layers=4,
                seq_len=32,
                dense_bytes=1024,
                wire_bytes=512,
                extra={"canary": "must-not-leak"},
            )
            assert em.emit(
                request_id=raw_req,
                stage="decode_done",
                src_node=raw_src,
                dst_node=raw_dst,
                transport="loopback",
                encoding="k8v4",
                model_id=raw_model,
                num_layers=4,
                seq_len=32,
                dense_bytes=1024,
                wire_bytes=512,
            )
            assert em.flush(timeout_s=2.0) is True

        # Tight cap drops oversized events cleanly before enqueueing.
        with ObservatoryEmitter(
            f"http://127.0.0.1:{cap_port}/events",
            timeout_s=1.0,
            max_payload_bytes=128,
        ) as tiny_em:
            assert (
                tiny_em.emit(
                    request_id="too-big",
                    stage="tx_done",
                    src_node="a",
                    dst_node="b",
                    transport="loopback",
                    encoding="k8v4",
                    model_id="tiny",
                    num_layers=4,
                    seq_len=32,
                    dense_bytes=1024,
                    wire_bytes=512,
                )
                is False
            )
            assert tiny_em.stats()["dropped_count"] == 1
    finally:
        cap_srv.shutdown()
        cap_srv.server_close()

    assert len(captured_bodies) == 2
    ev1 = json.loads(captured_bodies[0].decode("utf-8"))
    ev2 = json.loads(captured_bodies[1].decode("utf-8"))
    raw_text = captured_bodies[0].decode("utf-8")
    for forbidden in (
        "sensitive-req-42",
        "internal-prefill-box",
        "internal-decode-box",
        "private-model-weights",
        "canary",
        "must-not-leak",
        "extra",
    ):
        assert forbidden not in raw_text
    assert ev1["stage"] == "other"
    assert ev1["request_id"].startswith("req:")
    assert ev1["request_id"] == ev2["request_id"]  # stable pseudonym within session

    # 4. Repeated timed-out flushes must NOT leak waiter threads.
    release = threading.Event()

    class _SlowHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            release.wait(timeout=2.0)
            self.send_response(200)
            self.end_headers()

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    slow_srv = HTTPServer(("127.0.0.1", 0), _SlowHandler)
    slow_port = slow_srv.server_address[1]
    slow_thread = threading.Thread(target=slow_srv.serve_forever, daemon=True)
    slow_thread.start()
    try:
        with ObservatoryEmitter(f"http://127.0.0.1:{slow_port}/events", timeout_s=0.5) as em:
            assert em.emit(
                request_id="slow-1",
                stage="tx_done",
                src_node="a",
                dst_node="b",
                transport="loopback",
                encoding="k8v4",
                model_id="tiny",
                num_layers=4,
                seq_len=32,
                dense_bytes=1024,
                wire_bytes=512,
            )
            time.sleep(0.05)
            before = threading.active_count()
            for _ in range(10):
                assert em.flush(timeout_s=0.01) is False
            after = threading.active_count()
            assert after == before, f"waiter thread leak: before={before}, after={after}"
            release.set()
            assert em.flush(timeout_s=2.0) is True
    finally:
        release.set()
        slow_srv.shutdown()
        slow_srv.server_close()
