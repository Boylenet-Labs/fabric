# SPDX-License-Identifier: Apache-2.0
"""Optional live wire interoperability test against compiled Rust ``mag-roce-kv-bench``.

Skipped cleanly when ``FABRIC_MAG_ROCE_BIN`` is unset so standalone CI stays
self-contained; run with ``FABRIC_MAG_ROCE_BIN=/path/to/mag-roce-kv-bench`` to
prove byte-for-byte ``MAGKV01\\0`` + ``MAGTCP01`` compatibility.
"""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

from fabric.kv_codec import SCHEMA_V1, KvEncoding, KvShape, encode_kv_frame
from fabric.transport import send_magtcp01_frame


def _rust_bin() -> str | None:
    path = os.environ.get("FABRIC_MAG_ROCE_BIN", "").strip()
    if path and os.path.isfile(path) and os.access(path, os.X_OK):
        return path
    return None


@pytest.mark.skipif(_rust_bin() is None, reason="FABRIC_MAG_ROCE_BIN not configured")
@pytest.mark.parametrize(
    "encoding",
    [KvEncoding.DENSE_FP16, KvEncoding.AFFINE_K8V4, KvEncoding.ROTATED_K4V4],
)
def test_python_to_rust_magkv01_wire_interop(encoding: KvEncoding) -> None:
    bin_path = _rust_bin()
    assert bin_path is not None

    shape = KvShape(num_layers=2, num_kv_heads=2, head_dim=64, seq_len=64)
    rng = np.random.default_rng(17)
    keys = rng.standard_normal(
        (shape.num_layers, shape.num_kv_heads, shape.seq_len, shape.head_dim),
        dtype=np.float32,
    ).astype(np.float16)
    values = rng.standard_normal(keys.shape, dtype=np.float32).astype(np.float16)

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
        assert proc.stdout is not None
        first_line = proc.stdout.readline()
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
