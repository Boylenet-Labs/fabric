# SPDX-License-Identifier: Apache-2.0
"""Fast hardware-accelerated Castagnoli CRC32C and optional async BLAKE3/SHA-256.

Motivation: Synchronous double software SHA-256 on CPUs without SHA-NI limits
KV snapshot transfer throughput to ~155 MB/s (~1.2 Gbps single-core). Using
SSE4.2 hardware CRC32C inline on the wire framing path restores line-rate
integrity checking, while optional async BLAKE3 or SHA-256 runs off the
critical transfer path via a background worker pool.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.util
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Literal

CRC32C_POLY_REVERSED = 0x82F63B78
_LIB_PATH = Path(__file__).with_name("_crc32c.so")

DigestAlgo = Literal["blake3", "sha256"]


class ChecksumMode(IntEnum):
    """Checksum modes carried in the ``MAGKV02\\0`` header flags bits 0..1."""

    NONE = 0
    CRC32C = 1
    CRC32C_ASYNC_SHA256 = 2
    CRC32C_ASYNC_BLAKE3 = 3


def _build_crc32c_table() -> tuple[int, ...]:
    table = []
    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ CRC32C_POLY_REVERSED
            else:
                crc >>= 1
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE = _build_crc32c_table()


def _load_native_lib() -> ctypes.CDLL | None:
    if not _LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH), use_errno=True)
        lib.fabric_crc32c_update.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
        lib.fabric_crc32c_update.restype = ctypes.c_uint32
        lib.fabric_crc32c_update_checked.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.fabric_crc32c_update_checked.restype = ctypes.c_int
        lib.fabric_crc32c_slice8_update.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.fabric_crc32c_slice8_update.restype = ctypes.c_uint32
        lib.fabric_crc32c_slice8_update_checked.argtypes = [
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.fabric_crc32c_slice8_update_checked.restype = ctypes.c_int
        lib.fabric_crc32c_backend.argtypes = []
        lib.fabric_crc32c_backend.restype = ctypes.c_char_p
        return lib
    except (OSError, AttributeError):
        return None


_NATIVE = _load_native_lib()


def crc32c_backend() -> str:
    """Return active CRC32C implementation name (``sse4.2``, ``slice8``, or ``python``)."""
    if _NATIVE is not None:
        raw = _NATIVE.fabric_crc32c_backend()
        return raw.decode("ascii") if raw else "native"
    return "python"


def _crc32c_python_update(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    crc = (~seed) & 0xFFFFFFFF
    table = _CRC32C_TABLE
    mv = memoryview(data)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    for b in mv:
        crc = (crc >> 8) ^ table[(crc ^ b) & 0xFF]
    return (~crc) & 0xFFFFFFFF


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
    ]


ctypes.pythonapi.PyObject_GetBuffer.argtypes = [
    ctypes.py_object,
    ctypes.POINTER(_PyBuffer),
    ctypes.c_int,
]
ctypes.pythonapi.PyObject_GetBuffer.restype = ctypes.c_int
ctypes.pythonapi.PyBuffer_Release.argtypes = [ctypes.POINTER(_PyBuffer)]
ctypes.pythonapi.PyBuffer_Release.restype = None


@contextlib.contextmanager
def _pin_buffer(data: bytes | bytearray | memoryview) -> Iterator[tuple[ctypes.c_void_p, int]]:
    mv = memoryview(data)
    if not mv.c_contiguous:
        owned = mv.tobytes()
        mv = memoryview(owned)
    if mv.nbytes == 0:
        yield ctypes.c_void_p(0), 0
        return
    pb = _PyBuffer()
    rc = ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mv), ctypes.byref(pb), 0)
    if rc != 0:
        raise BufferError("failed to acquire contiguous buffer for CRC32C")
    try:
        if int(pb.len) > 0 and not pb.buf:
            raise BufferError("buffer protocol returned NULL pointer with non-zero length")
        yield ctypes.c_void_p(pb.buf), int(pb.len)
    finally:
        ctypes.pythonapi.PyBuffer_Release(ctypes.byref(pb))


def crc32c_update(
    data: bytes | bytearray | memoryview,
    seed: int = 0,
    *,
    force_python: bool = False,
    force_slice8: bool = False,
) -> int:
    """Update Castagnoli CRC32C over ``data`` starting from ``seed``."""
    if data is None:
        raise TypeError("data must be bytes, bytearray, or memoryview, not None")
    seed &= 0xFFFFFFFF
    if not data:
        return seed
    if not force_python and _NATIVE is not None:
        with _pin_buffer(data) as (ptr, n):
            out = ctypes.c_uint32(0)
            ctypes.set_errno(0)
            if force_slice8:
                rc = int(
                    _NATIVE.fabric_crc32c_slice8_update_checked(
                        seed, ptr, n, ctypes.byref(out)
                    )
                )
            else:
                rc = int(_NATIVE.fabric_crc32c_update_checked(seed, ptr, n, ctypes.byref(out)))
            if rc != 0:
                err = ctypes.get_errno()
                raise ValueError(f"native CRC32C rejected invalid input (rc={rc}, errno={err})")
            return int(out.value)
    return _crc32c_python_update(data, seed)


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute Castagnoli CRC32C over a single buffer."""
    return crc32c_update(data, 0)


def crc32c_parts(parts: Iterable[bytes | bytearray | memoryview]) -> int:
    """Compute streaming Castagnoli CRC32C across multiple byte chunks."""
    acc = 0
    for part in parts:
        acc = crc32c_update(part, acc)
    return acc


def has_blake3() -> bool:
    """Return True when the optional ``blake3`` package is importable."""
    return importlib.util.find_spec("blake3") is not None


def select_digest_algo(preferred: DigestAlgo | None = None) -> DigestAlgo:
    """Return ``blake3`` if requested and installed, else ``sha256``."""
    if preferred == "blake3" and has_blake3():
        return "blake3"
    if preferred is None and has_blake3():
        return "blake3"
    return "sha256"


def compute_digest_bytes(
    data: bytes | bytearray | memoryview,
    algo: DigestAlgo = "sha256",
) -> bytes:
    """Compute raw 32-byte cryptographic digest over ``data``."""
    if algo == "blake3":
        if not has_blake3():
            raise RuntimeError("blake3 digest requested but optional 'blake3' package is missing")
        import blake3

        return bytes(blake3.blake3(data).digest())
    return hashlib.sha256(data).digest()


def compute_digest_hex(
    data: bytes | bytearray | memoryview,
    algo: DigestAlgo = "sha256",
) -> str:
    """Compute lowercase hex cryptographic digest over ``data``."""
    return compute_digest_bytes(data, algo).hex()


@dataclass(frozen=True)
class DigestVerification:
    """Result returned by :class:`AsyncDigestVerifier`."""

    algo: DigestAlgo
    computed_hex: str
    expected_hex: str | None
    matched: bool


class AsyncDigestVerifier:
    """Background-thread cryptographic verifier kept off the RDMA/TCP critical path."""

    def __init__(self, max_workers: int = 2) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="fabric-digest")

    def submit(
        self,
        data: bytes | bytearray | memoryview,
        *,
        algo: DigestAlgo | None = None,
        expected_hex: str | None = None,
    ) -> Future[DigestVerification]:
        """Schedule asynchronous digest calculation over an immutable snapshot copy."""
        chosen = select_digest_algo(algo)
        snapshot = bytes(data) if isinstance(data, (bytearray, memoryview)) else data

        def _work() -> DigestVerification:
            digest = compute_digest_hex(snapshot, chosen)
            matched = True if expected_hex is None else (digest == expected_hex.lower())
            return DigestVerification(
                algo=chosen,
                computed_hex=digest,
                expected_hex=expected_hex.lower() if expected_hex is not None else None,
                matched=matched,
            )

        return self._pool.submit(_work)

    def close(self, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait)

    def __enter__(self) -> AsyncDigestVerifier:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close(wait=True)
