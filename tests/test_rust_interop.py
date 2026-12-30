# SPDX-License-Identifier: Apache-2.0
"""Live wire interoperability tests against compiled Rust ``mag-roce-kv-interop``.

Skipped cleanly when ``FABRIC_MAG_ROCE_BIN`` is unset so standalone installs
remain self-contained; CI compiles ``rust/mag_roce_kv_interop.rs`` and exports
``FABRIC_MAG_ROCE_BIN`` so every ``MAGKV01\\0``, ``MAGKV02\\0``, ``MAGTCP01``,
and ``CRC32C`` check runs un-skipped.
"""

from __future__ import annotations

import hashlib
import json
import os
import selectors
import struct
import subprocess
import sys
import time

import numpy as np
import pytest

from fabric.checksum import ChecksumMode, crc32c
from fabric.kv_codec import (
    HEADER_LEN,
    SCHEMA_V1,
    SCHEMA_V2,
    KvEncoding,
    KvShape,
    encode_kv_frame,
    parse_header,
)
from fabric.transport import IntegrityError, send_magtcp01_frame


def _rust_bin() -> str | None:
    path = os.environ.get("FABRIC_MAG_ROCE_BIN", "").strip()
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    return None


def _readline_with_timeout(proc: subprocess.Popen[str], timeout_s: float = 10.0) -> str:
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    sel = selectors.DefaultSelector()
    sel.register(fd, selectors.EVENT_READ)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"rust server did not emit complete startup JSON line within {timeout_s}s"
                )
            events = sel.select(timeout=remaining)
            if not events:
                raise TimeoutError(
                    f"rust server did not emit complete startup JSON line within {timeout_s}s"
                )
            chunk = os.read(fd, 1)
            if not chunk:
                raise RuntimeError("rust server exited before emitting startup JSON line")
            buf.extend(chunk)
            if chunk == b"\n":
                return buf.decode("utf-8")
            if len(buf) > 65536:
                raise RuntimeError("rust server startup output exceeded 65536 bytes")
    finally:
        sel.close()


def test_readline_with_timeout_handles_partial_line() -> None:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; sys.stdout.write('{\"bind\":'); sys.stdout.flush(); time.sleep(5)",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            _readline_with_timeout(proc, timeout_s=0.15)
        assert time.monotonic() - t0 < 1.0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def _make_kv(shape: KvShape, seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    keys = rng.standard_normal(
        (shape.num_layers, shape.num_kv_heads, shape.seq_len, shape.head_dim),
        dtype=np.float32,
    ).astype(np.float16)
    values = rng.standard_normal(keys.shape, dtype=np.float32).astype(np.float16)
    return keys, values


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
@pytest.mark.parametrize(
    "encoding",
    [KvEncoding.DENSE_FP16, KvEncoding.AFFINE_K8V4, KvEncoding.ROTATED_K4V4],
)
def test_python_to_rust_magkv01_wire_interop(encoding: KvEncoding) -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=64, seq_len=64)
    keys, values = _make_kv(shape)

    frame = encode_kv_frame(
        keys,
        values,
        encoding,
        model_id="tiny",
        wire_version=SCHEMA_V1,
    )

    proc = subprocess.Popen(
        [
            bin_path,
            "--mode",
            "server",
            "--transport",
            "tcp",
            "--bind",
            "127.0.0.1:0",
            "--encoding",
            encoding.cli_name,
            "--profile",
            "tiny",
            "--seq-len",
            "64",
            "--iters",
            "1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        first_line = _readline_with_timeout(proc)
        info = json.loads(first_line)
        host, port_str = info["bind"].rsplit(":", 1)
        receipt = send_magtcp01_frame(host, int(port_str), frame)
        assert receipt["status"] == "OK"
        assert receipt["bytes"] == len(frame)
        out, err = proc.communicate(timeout=10.0)
        assert proc.returncode == 0, f"rust server failed: {err}\n{out}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
def test_python_to_rust_magkv01_rejects_corrupted_frame() -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=64, seq_len=16)
    keys, values = _make_kv(shape, seed=23)
    mutated = bytearray(
        encode_kv_frame(
            keys,
            values,
            KvEncoding.AFFINE_K8V4,
            model_id="tiny",
            wire_version=SCHEMA_V1,
        )
    )
    mutated[HEADER_LEN] ^= 0x01

    proc = subprocess.Popen(
        [
            bin_path,
            "--mode",
            "server",
            "--transport",
            "tcp",
            "--bind",
            "127.0.0.1:0",
            "--encoding",
            "k8v4",
            "--profile",
            "tiny",
            "--seq-len",
            "16",
            "--iters",
            "1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        info = json.loads(_readline_with_timeout(proc))
        host, port_str = info["bind"].rsplit(":", 1)
        with pytest.raises(IntegrityError):
            send_magtcp01_frame(host, int(port_str), bytes(mutated))
        proc.communicate(timeout=10.0)
        assert proc.returncode != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
@pytest.mark.parametrize(
    "encoding",
    [KvEncoding.DENSE_FP16, KvEncoding.AFFINE_K8V4, KvEncoding.ROTATED_K4V4],
)
def test_python_to_rust_magkv01_verify_cli(encoding: KvEncoding) -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=64, seq_len=16)
    keys, values = _make_kv(shape, seed=31)
    frame = encode_kv_frame(keys, values, encoding, model_id="tiny", wire_version=SCHEMA_V1)
    hdr = parse_header(frame)

    proc = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-", "--encoding", encoding.cli_name],
        input=frame,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    receipt = json.loads(proc.stdout.decode("utf-8"))
    assert receipt["status"] == "OK"
    assert receipt["schema_version"] == SCHEMA_V1
    assert receipt["encoding"] == encoding.cli_name
    assert receipt["bytes"] == len(frame)
    assert receipt["sha256_hex"] == hdr.sha256_hex


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
@pytest.mark.parametrize(
    "encoding",
    [
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
        KvEncoding.ROTATED_UNBIASED_K3V2,
        KvEncoding.ROTATED_UNBIASED_K2V3,
        KvEncoding.ROTATED_UNBIASED_K2V2,
    ],
)
def test_python_to_rust_magkv02_verify_all_encodings(encoding: KvEncoding) -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    shape = KvShape(num_layers=3, num_kv_heads=2, head_dim=128, seq_len=17)
    keys, values = _make_kv(shape, seed=41)
    fp16_l = 2 if encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else None
    frame = encode_kv_frame(
        keys,
        values,
        encoding,
        model_id="tiny",
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C,
        fp16_k_layers=fp16_l,
    )
    hdr = parse_header(frame)

    proc = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-", "--encoding", encoding.cli_name],
        input=frame,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    receipt = json.loads(proc.stdout.decode("utf-8"))
    assert receipt["status"] == "OK"
    assert receipt["magic"] == "MAGKV02"
    assert receipt["schema_version"] == SCHEMA_V2
    assert receipt["encoding"] == encoding.cli_name
    assert receipt["checksum_mode"] == "crc32c"
    assert receipt["fp16_k_layers"] == (2 if encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else 0)
    assert receipt["bytes"] == len(frame)
    assert receipt["crc32c_hex"] == f"{hdr.crc32c:08x}"


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
def test_python_to_rust_magkv02_rejects_corruption_and_enforces_policy() -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=64, seq_len=8)
    keys, values = _make_kv(shape, seed=53)
    good = encode_kv_frame(
        keys,
        values,
        KvEncoding.ROTATED_UNBIASED_K3V2,
        model_id="tiny",
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C,
    )

    # Flipped payload byte rejected.
    bad_payload = bytearray(good)
    bad_payload[HEADER_LEN] ^= 0x80
    r_bad = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-"],
        input=bytes(bad_payload),
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_bad.returncode != 0
    bad_json = json.loads(r_bad.stdout.decode("utf-8"))
    assert bad_json["status"] == "FAIL"
    assert "CRC32C mismatch" in bad_json["error"]

    # Encoding mismatch rejected.
    r_enc = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-", "--encoding", "k2v2"],
        input=good,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_enc.returncode != 0
    assert "encoding mismatch" in json.loads(r_enc.stdout.decode("utf-8"))["error"]

    # ChecksumMode.NONE rejected by default, accepted with --allow-unverified.
    unverified = encode_kv_frame(
        keys,
        values,
        KvEncoding.AFFINE_K8V4,
        model_id="tiny",
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.NONE,
        allow_unverified=True,
    )
    r_none = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-"],
        input=unverified,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_none.returncode != 0
    assert "ChecksumMode.NONE" in json.loads(r_none.stdout.decode("utf-8"))["error"]
    r_allow = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-", "--allow-unverified"],
        input=unverified,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_allow.returncode == 0

    # Async SHA-256 verified when matching digest supplied, rejected when missing/wrong.
    async_sha = encode_kv_frame(
        keys,
        values,
        KvEncoding.AFFINE_K8V4,
        model_id="tiny",
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C_ASYNC_SHA256,
    )
    digest_hex = hashlib.sha256(async_sha).hexdigest()
    r_sha_missing = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-"],
        input=async_sha,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_sha_missing.returncode != 0
    assert "CRC32C_ASYNC_SHA256" in json.loads(r_sha_missing.stdout.decode("utf-8"))["error"]
    assert (
        subprocess.run(
            [bin_path, "--mode", "verify", "--input", "-", "--expected-digest-hex", digest_hex],
            input=async_sha,
            capture_output=True,
            check=False,
            timeout=10.0,
        ).returncode
        == 0
    )
    r_sha_wrong = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-", "--expected-digest-hex", "0" * 64],
        input=async_sha,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_sha_wrong.returncode != 0
    assert "digest mismatch" in json.loads(r_sha_wrong.stdout.decode("utf-8"))["error"]

    # Async BLAKE3 fails closed when digest supplied (no BLAKE3 in std Rust).
    async_b3 = encode_kv_frame(
        keys,
        values,
        KvEncoding.AFFINE_K8V4,
        model_id="tiny",
        wire_version=SCHEMA_V2,
        checksum_mode=ChecksumMode.CRC32C_ASYNC_BLAKE3,
    )
    r_b3 = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-", "--expected-digest-hex", "1" * 64],
        input=async_b3,
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_b3.returncode != 0
    assert "blake3" in json.loads(r_b3.stdout.decode("utf-8"))["error"].lower()

    # MAGKV01 header forged with v2-only encoding id 4 rejected.
    v1_forged = bytearray(
        encode_kv_frame(
            keys,
            values,
            KvEncoding.DENSE_FP16,
            model_id="tiny",
            wire_version=SCHEMA_V1,
        )
    )
    struct.pack_into("<I", v1_forged, 12, int(KvEncoding.ROTATED_UNBIASED_K3V2))
    r_forged = subprocess.run(
        [bin_path, "--mode", "verify", "--input", "-"],
        input=bytes(v1_forged),
        capture_output=True,
        check=False,
        timeout=10.0,
    )
    assert r_forged.returncode != 0
    assert "MAGKV01 does not permit" in json.loads(r_forged.stdout.decode("utf-8"))["error"]


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
def test_python_to_rust_crc32c_matches() -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    rng = np.random.default_rng(77)
    payloads = [b"", b"123456789", rng.integers(0, 256, size=262_144, dtype=np.uint8).tobytes()]
    for payload in payloads:
        proc = subprocess.run(
            [bin_path, "--mode", "crc32c", "--input", "-"],
            input=payload,
            capture_output=True,
            check=False,
            timeout=10.0,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
        receipt = json.loads(proc.stdout.decode("utf-8"))
        assert receipt["bytes"] == len(payload)
        assert receipt["crc32c_hex"] == f"{crc32c(payload):08x}"


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
def test_rust_self_test_and_rocev2_fail_closed() -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    st = subprocess.run(
        [bin_path, "--mode", "self-test"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    assert st.returncode == 0, st.stderr
    assert json.loads(st.stdout)["status"] == "OK"

    probe = subprocess.run(
        [bin_path, "--mode", "probe"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    assert probe.returncode == 2
    assert json.loads(probe.stdout)["status"] == "UNAVAILABLE"

    srv_roce = subprocess.run(
        [bin_path, "--mode", "server", "--transport", "rocev2", "--bind", "127.0.0.1:0"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    assert srv_roce.returncode != 0
    roce_json = json.loads(srv_roce.stdout)
    assert roce_json["status"] == "FAIL"
    assert "rocev2" in roce_json["error"].lower()

    srv_ib = subprocess.run(
        [
            bin_path,
            "--mode",
            "server",
            "--transport",
            "tcp",
            "--ib-dev",
            "mlx5_0",
            "--bind",
            "127.0.0.1:0",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    assert srv_ib.returncode != 0
    assert "--ib-dev" in json.loads(srv_ib.stdout)["error"]

    srv_zc = subprocess.run(
        [bin_path, "--mode", "server", "--transport", "tcp_zerocopy", "--bind", "127.0.0.1:0"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10.0,
    )
    assert srv_zc.returncode != 0
    assert "unsupported transport" in json.loads(srv_zc.stdout)["error"].lower()
