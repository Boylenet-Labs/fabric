# SPDX-License-Identifier: Apache-2.0
"""Tests for hardware CRC32C, portable fallbacks, and async digest verifier."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from fabric.checksum import (
    AsyncDigestVerifier,
    crc32c,
    crc32c_backend,
    crc32c_parts,
    crc32c_update,
)

# Canonical Castagnoli CRC32C check value for ASCII "123456789".
_CHECK_VECTOR = 0xE3069283
_LIB_PATH = Path(__file__).resolve().parents[1] / "fabric" / "_crc32c.so"


def test_crc32c_standard_vector_all_backends() -> None:
    payload = b"123456789"
    assert crc32c(payload) == _CHECK_VECTOR
    assert crc32c_update(payload, force_python=True) == _CHECK_VECTOR
    assert crc32c_update(payload, force_slice8=True) == _CHECK_VECTOR
    assert crc32c_backend() in {"sse4.2", "slice8", "python"}


def test_crc32c_unaligned_and_chunked_parity() -> None:
    data = bytearray((i * 73 + 19) & 0xFF for i in range(4109))
    for offset in (0, 1, 3, 7, 8, 15):
        mv = memoryview(data)[offset:]
        fast = crc32c(mv)
        s8 = crc32c_update(mv, force_slice8=True)
        py = crc32c_update(mv, force_python=True)
        assert fast == s8 == py

    split = crc32c_parts([data[:17], data[17:513], data[513:2049], data[2049:]])
    assert split == crc32c(data)


def test_crc32c_detects_single_bit_flip_positive_control() -> None:
    data = bytearray(b"boylenet-fabric-kv-frame-integrity-check" * 32)
    baseline = crc32c(data)
    data[517] ^= 0x04
    mutated = crc32c(data)
    assert mutated != baseline


def _is_ci_env() -> bool:
    return os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")


def test_crc32c_rejects_null_with_nonzero_len() -> None:
    if not _LIB_PATH.is_file() and not _is_ci_env():
        pytest.skip(
            f"missing compiled CRC32C library ({_LIB_PATH}); run `make crc32c` first"
        )
    assert _LIB_PATH.is_file(), f"missing compiled CRC32C library: {_LIB_PATH}"
    lib = ctypes.CDLL(str(_LIB_PATH), use_errno=True)
    for sym_name in ("fabric_crc32c_update_checked", "fabric_crc32c_slice8_update_checked"):
        fn = getattr(lib, sym_name)
        fn.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        fn.restype = ctypes.c_int

        # NULL + len > 0 must fail cleanly with -1 / EINVAL and leave *out untouched.
        out = ctypes.c_uint32(0xCAFEBABE)
        ctypes.set_errno(0)
        rc = fn(0x12345678, None, 16, ctypes.byref(out))
        assert rc == -1
        assert ctypes.get_errno() == errno.EINVAL
        assert out.value == 0xCAFEBABE

        # NULL out pointer must also fail cleanly with -1 / EINVAL.
        ctypes.set_errno(0)
        assert fn(0x12345678, b"123456789", 9, None) == -1
        assert ctypes.get_errno() == errno.EINVAL

        # NULL + len == 0 remains valid and returns seed unchanged.
        out_empty = ctypes.c_uint32(0)
        assert fn(0x12345678, None, 0, ctypes.byref(out_empty)) == 0
        assert out_empty.value == 0x12345678

        # Positive control: valid buffer computes canonical vector.
        out_ok = ctypes.c_uint32(0)
        assert fn(0, b"123456789", 9, ctypes.byref(out_ok)) == 0
        assert out_ok.value == _CHECK_VECTOR

    # Unchecked C entrypoints must abort instead of silently returning seed on NULL + len > 0.
    for sym_name in ("fabric_crc32c_update", "fabric_crc32c_slice8_update"):
        code = (
            "import ctypes; "
            f"lib = ctypes.CDLL({str(_LIB_PATH)!r}); "
            f"fn = getattr(lib, {sym_name!r}); "
            "fn.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]; "
            "fn.restype = ctypes.c_uint32; "
            "fn(0x12345678, None, 16)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            timeout=5.0,
            check=False,
        )
        assert proc.returncode == -signal.SIGABRT, (
            f"{sym_name}(seed, NULL, 16) did not abort: rc={proc.returncode}"
        )


def test_async_digest_verifier_pass_and_mismatch() -> None:
    payload = b"disaggregated-kv-snapshot-bytes" * 64
    expected_sha = hashlib.sha256(payload).hexdigest()
    with AsyncDigestVerifier(max_workers=2) as verifier:
        ok_fut = verifier.submit(payload, algo="sha256", expected_hex=expected_sha)
        bad_fut = verifier.submit(payload, algo="sha256", expected_hex="0" * 64)
        ok = ok_fut.result(timeout=5.0)
        bad = bad_fut.result(timeout=5.0)
    assert ok.matched is True
    assert ok.computed_hex == expected_sha
    assert bad.matched is False
    assert bad.computed_hex == expected_sha


def test_crc32c_python_pin_rejects_null_check_if_tampered() -> None:
    with pytest.raises(TypeError):
        crc32c_update(None)  # type: ignore[arg-type]
