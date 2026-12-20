# SPDX-License-Identifier: Apache-2.0
"""CPU loopback micro-benchmark for CRC32C vs SHA-256, KV codecs, and TCP/loopback."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from typing import Any

import numpy as np

from fabric.checksum import ChecksumMode, crc32c, crc32c_backend
from fabric.decode_worker import run_disaggregated_loopback
from fabric.kv_codec import (
    SCHEMA_V2,
    KvEncoding,
    KvTensors,
    ModelProfile,
    decode_kv_frame,
    encode_kv_frame,
    kv_quality_metrics,
)
from fabric.transport import TcpZeroCopyTransport


def bench_checksums(payload_mib: int = 32, iters: int = 5) -> dict[str, Any]:
    buf = np.random.default_rng(7).integers(0, 256, size=payload_mib * 1024 * 1024, dtype=np.uint8)
    raw = buf.tobytes()

    crc_times: list[float] = []
    sha_times: list[float] = []
    crc_val = 0
    sha_prefix = ""
    for _ in range(iters):
        t0 = time.perf_counter()
        crc_val = crc32c(raw)
        crc_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        sha_prefix = hashlib.sha256(raw).hexdigest()[:16]
        sha_times.append((time.perf_counter() - t1) * 1000.0)

    crc_med = sorted(crc_times)[iters // 2]
    sha_med = sorted(sha_times)[iters // 2]
    mb = float(payload_mib)
    return {
        "payload_mib": payload_mib,
        "iters": iters,
        "crc32c_backend": crc32c_backend(),
        "crc32c_hex": f"{crc_val:08x}",
        "crc32c_median_ms": round(crc_med, 3),
        "crc32c_gb_per_s": round(mb / crc_med, 3),
        "crc32c_gbps": round((len(raw) * 8.0) / (crc_med * 1e6), 3),
        "sha256_prefix": sha_prefix,
        "sha256_median_ms": round(sha_med, 3),
        "sha256_gb_per_s": round(mb / sha_med, 3),
        "sha256_gbps": round((len(raw) * 8.0) / (sha_med * 1e6), 3),
        "speedup_crc32c_vs_sha256": round(sha_med / crc_med, 2),
    }


def bench_codecs(seq_len: int = 512) -> list[dict[str, Any]]:
    shape = ModelProfile.QWEN3_1_7B.shape(seq_len)
    rng = np.random.default_rng(123)
    # Realistic heavy-tailed Layer 0-1 K to validate RotatedK4V4_L01Fp16 improvement.
    keys = rng.standard_normal(
        (shape.num_layers, shape.num_kv_heads, shape.seq_len, shape.head_dim),
        dtype=np.float32,
    )
    keys[:2, :, :, [0, 32, 64]] *= 18.0
    values = rng.standard_normal(keys.shape, dtype=np.float32) * 0.5
    ref = KvTensors(
        keys=np.clip(keys, -65504.0, 65504.0).astype(np.float16),
        values=np.clip(values, -65504.0, 65504.0).astype(np.float16),
    )

    out: list[dict[str, Any]] = []
    dense_bytes = shape.dense_bytes()
    for enc in (
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ):
        t0 = time.perf_counter()
        frame = encode_kv_frame(
            ref.keys,
            ref.values,
            enc,
            model_id="qwen3-1.7b",
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.CRC32C,
        )
        enc_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _hdr, approx = decode_kv_frame(frame, verify_checksum=True)
        dec_ms = (time.perf_counter() - t1) * 1000.0

        q = kv_quality_metrics(ref, approx)
        out.append(
            {
                "encoding": enc.cli_name,
                "identity": enc.identity,
                "shape": {
                    "layers": shape.num_layers,
                    "kv_heads": shape.num_kv_heads,
                    "head_dim": shape.head_dim,
                    "seq_len": shape.seq_len,
                },
                "dense_bytes": dense_bytes,
                "wire_bytes": len(frame),
                "compression_ratio": round(dense_bytes / len(frame), 4),
                "encode_ms": round(enc_ms, 3),
                "decode_ms": round(dec_ms, 3),
                "k_cosine_sim": round(q["k_cosine_sim"], 6),
                "v_cosine_sim": round(q["v_cosine_sim"], 6),
                "k_rel_l2_rmse": round(q["k_rel_l2_rmse"], 6),
                "v_rel_l2_rmse": round(q["v_rel_l2_rmse"], 6),
                "k_l01_max_abs_err": round(q["k_l01_max_abs_err"], 6),
            }
        )
    return out


def bench_tcp_loopback(seq_len: int = 512, iters: int = 5) -> list[dict[str, Any]]:
    shape = ModelProfile.QWEN3_1_7B.shape(seq_len)
    rng = np.random.default_rng(77)
    keys = rng.standard_normal(
        (shape.num_layers, shape.num_kv_heads, shape.seq_len, shape.head_dim),
        dtype=np.float32,
    ).astype(np.float16)
    values = rng.standard_normal(keys.shape, dtype=np.float32).astype(np.float16)

    results: list[dict[str, Any]] = []
    for enc in (
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ):
        frame = encode_kv_frame(
            keys,
            values,
            enc,
            model_id="qwen3-1.7b",
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.CRC32C,
        )
        listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
        errors: list[BaseException] = []

        def _server(
            lst: Any = listener,
            count: int = iters,
            errs: list[BaseException] = errors,
        ) -> None:
            try:
                conn, _ = lst.accept()
                with TcpZeroCopyTransport(conn) as srv:
                    for _ in range(count):
                        srv.recv_frame()
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)
            finally:
                lst.close()

        t = threading.Thread(target=_server, daemon=True)
        t.start()
        times_ms: list[float] = []
        crc_ms: list[float] = []
        with TcpZeroCopyTransport.connect("127.0.0.1", port) as cli:
            for i in range(iters):
                rec = cli.send_frame(f"bench-{enc.cli_name}-{i}", frame)
                times_ms.append(rec.transfer_ms)
                crc_ms.append(rec.crc32c_ms)
        t.join(timeout=10.0)
        if errors:
            raise errors[0]

        med_ms = sorted(times_ms)[iters // 2]
        med_crc = sorted(crc_ms)[iters // 2]
        results.append(
            {
                "encoding": enc.cli_name,
                "wire_bytes": len(frame),
                "wire_mib": round(len(frame) / (1024.0 * 1024.0), 3),
                "iters": iters,
                "median_transfer_ms": round(med_ms, 3),
                "median_crc32c_ms": round(med_crc, 3),
                "median_throughput_gbps": round((len(frame) * 8.0) / (med_ms * 1e6), 3),
                "all_crc32c_ok": True,
            }
        )
    return results


def bench_e2e_mock() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for enc in (
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    ):
        p_res, d_res = run_disaggregated_loopback(
            request_id=f"e2e-{enc.cli_name}",
            profile=ModelProfile.TINY,
            seq_len=128,
            encoding=enc,
            max_new_tokens=8,
        )
        rows.append(
            {
                "encoding": enc.cli_name,
                "wire_bytes": p_res.wire_bytes,
                "compression_ratio": round(p_res.compression_ratio, 4),
                "prefill_ms": round(p_res.prefill_ms, 3),
                "encode_ms": round(p_res.encode_ms, 3),
                "transfer_ms": round(d_res.transfer_ms, 3),
                "ttft_ms": round(d_res.ttft_ms, 3),
                "decode_tok_s": round(d_res.decode_tok_s, 2),
                "tokens_generated": d_res.tokens_generated,
            }
        )
    return rows


def run_all_benchmarks(*, checksum_mib: int = 32, seq_len: int = 512) -> dict[str, Any]:
    return {
        "schema": "fabric.loopback_bench.v1",
        "checksum": bench_checksums(payload_mib=checksum_mib),
        "codecs_qwen3_1_7b": bench_codecs(seq_len=seq_len),
        "tcp_zerocopy_loopback_qwen3_1_7b": bench_tcp_loopback(seq_len=seq_len),
        "e2e_mock_disaggregated": bench_e2e_mock(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Boylenet Fabric CPU loopback benchmarks")
    parser.add_argument("--checksum-mib", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    report = run_all_benchmarks(checksum_mib=args.checksum_mib, seq_len=args.seq_len)
    body = json.dumps(report, indent=2) + "\n"
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(body)
    print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
