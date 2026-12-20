# Quick Start — Boylenet Fabric

Reproducible setup and verification steps for CPU-only CI/mock runs and optional GPU execution.

## Prerequisites

- Python `>= 3.11`, `gcc`/`make` (for optional SSE4.2 CRC32C native helper with pure-Python/slicing-by-8 fallbacks).
- Optional GPU execution: NVIDIA CUDA GPU (`sm_75+`), PyTorch `>= 2.3`, `transformers >= 4.45`, and Triton.

## 1. Local Install (CPU-Only)

```bash
git clone https://github.com/Boylenet-Labs/fabric.git
cd fabric
python3 -m venv .venv
.venv/bin/python -m pip install ".[dev]"
```

## 2. Build, Lint, Type-Check & Test

```bash
make crc32c
.venv/bin/ruff check fabric tests scripts
.venv/bin/mypy fabric scripts
.venv/bin/pytest -v
.venv/bin/python scripts/opsec_hygiene_check.py
```

## 3. Verify Receipts, SHA-256 Integrity & OPSEC

```bash
.venv/bin/python scripts/verify_benchmarks.py --self-test
.venv/bin/python scripts/verify_benchmarks.py
```

## 4. Dry-Run 256 MiB Chunk Plan & CPU Mock Verification

```bash
.venv/bin/python scripts/run_live_dual_t4_fabric_bench.py --dry-run
.venv/bin/python scripts/run_live_dual_t4_fabric_bench.py --mock-cpu
```

## 5. Optional Live Disaggregated Run (RFC 5737 Example Addresses)

Install GPU extras with `pip install ".[torch]"` on two hosts with CUDA/Triton. Replace RFC 5737 addresses (`192.0.2.1`, `192.0.2.2`) with isolated lab endpoints:

```bash
# Decode receiver
fabric-decode --transport tcp_zerocopy --bind 192.0.2.2:43900 \
  --model-id qwen3-1.7b --backend mock --max-new-tokens 16

# Prefill exporter
fabric-prefill --transport tcp_zerocopy --connect 192.0.2.2:43900 \
  --encoding k8v4 --wire-version 2 --profile tiny --seq-len 256
```

> **Transport notice:** Live dual-T4 benchmarks in `live_receipts/` ran over direct 10GbE MTU 9000 TCP. Native 25GbE `RoCEv2` Arms 4-7 fail closed as `BLOCKED_TOPOLOGY_AND_STUB` with zero silent TCP fallback. See [`docs/HARDWARE_COMPATIBILITY.md`](HARDWARE_COMPATIBILITY.md).
