# Boylenet Fabric

*Distributed inference on hardware you already own.*

[![CI](https://github.com/Boylenet-Labs/fabric/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Boylenet-Labs/fabric/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Apache-2.0 disaggregated LLM serving runtime connecting **Prefill ->
GPU-Accelerated Quantized KV Codec (`AffineK8V4` / `RotatedK4V4_L01Fp16`) ->
Validated `<=256 MiB` Chunked Transport -> Decode**.

- **Hardened wire cap:** `max_frame_bytes = 256 MiB` (never raised; `448 MiB`
  `S=4096` `FP16` snapshots stream as validated `2 × 14-layer` `MAGKV02\0` chunks).
- **Zero-copy GPU codec:** Fused Triton `sm_75+` kernels (with pure PyTorch
  CUDA/CPU fallback) producing **byte-for-byte identical `MAGKV02\0` wire frames**
  to the NumPy CPU reference (`32/32` tests across `D ∈ {64, 128, 256, 512}`).
- **Honest transport status:** Live dual-T4 benchmarks run over direct 10GbE
  MTU 9000 TCP (`FABTCP02` / `FABCHK01`). Native 25GbE `RoCEv2` Arms 4–7 fail
  closed as **`BLOCKED_TOPOLOGY_AND_STUB`** with **zero silent TCP fallback**.

## Codec Quality & Wire Sizing

Measured on `Qwen/Qwen3-1.7B` FP16 (`S_ctx=2048, S_eval=512`):

| Codec | Wire ID | Qwen3-32B 4K Size | Shrink vs FP16 | `ΔPPL` | 128-Tok Greedy Match | Status |
| --- | :---: | ---: | ---: | ---: | :---: | --- |
| `DenseFp16` (`fp16`) | `0` | `1024.0 MiB` | `1.00×` | `0.00%` | `128/128` | Baseline |
| **`AffineK8V4` (`k8v4`)** | `1` | **`448.0 MiB`** | **`2.29×`** | **`-0.07%`** | **`128/128`** | Recommended default |
| `RotatedK4V4` (`k4v4`) | `2` | `268.0 MiB` | `3.82×` | `+14.97%` | `43/128` | Ablation only |
| **`RotatedK4V4_L01Fp16` (`k4v4_l01`)** | `3` | **`279.875 MiB`** | **`3.47×–3.66×`** | **`+1.35%`** | `56/128` | Rescues Layer-0/1 kurtosis (`11×` lower `ΔPPL`) |

*Why `RotatedK4V4_L01Fp16` works:* Raw Layer-0 Keys exhibit extreme kurtosis
(`~191.0`). After randomized Hadamard rotation (RHT), Layer-0 Keys become
platykurtic/bimodal (`kurtosis ~1.54`, far from Gaussian `3.0`), violating the
`N(0, 1)` Lloyd-Max assumption. Keeping just Layers `0–1` Keys in exact FP16
cuts `ΔPPL` from `+14.97%` to `+1.35%` and KL divergence by `8.8×`.

*Why `MAGKV02\0` uses hardware CRC32C:* Synchronous double software SHA-256 on
CPUs without SHA-NI capped `mag-roce-kv-bench` TCP throughput to `~155 MB/s`
(`~0.58 Gbps` end-to-end). `MAGKV02\0` puts SSE4.2 hardware Castagnoli CRC32C
inline on the critical path (`fabric/_crc32c.c`) and moves optional BLAKE3 or
SHA-256 verification onto an off-path background thread pool.

## Standalone Tesla T4 GPU-Codec Microbenchmark (`Qwen3-1.7B`, `L=28, H=8, D=128`)

Median of 5 warm runs per config on a single Tesla T4 (`sm_75`) with a reusable
pinned host staging buffer (eliminating `cudaHostAlloc` per frame):

| `S` | Codec | Backend | Quant (ms) | D2H Pack (ms) | CRC32C (ms) | **Full ENC (ms)** | H2D (ms) | Dequant (ms) | **Full DEC (ms)** | **GPU Kernels Q+D (ms)** |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | `fp16` | `triton` | 2.09 | 18.19 | 37.66 | **58.38** | 21.21 | 0.08 | **21.32** | **2.18** |
| 2048 | `k8v4` | `torch` | 52.57 | 10.04 | 20.70 | 85.46 | 9.43 | 20.56 | 29.99 | 73.13 |
| 2048 | **`k8v4`** | **`triton`** | **2.35** | **7.97** | **18.84** | **29.32** | **9.48** | **2.19** | **11.65** | **4.54** |
| 2048 | `k4v4_l01` | `torch` | 47.43 | 6.44 | 14.63 | 69.19 | 6.20 | 28.84 | 35.04 | 76.27 |
| 2048 | **`k4v4_l01`** | **`triton`** | **2.61** | **5.27** | **12.97** | **20.99** | **6.36** | **3.26** | **9.62** | **5.87** |
| 4096 | `k8v4` | `torch` | 105.45 | 18.94 | 35.26 | 159.17 | 18.51 | 41.29 | 59.93 | 146.74 |
| 4096 | **`k8v4`** | **`triton`** | **4.64** | **16.86** | **35.72** | **57.75** | **18.72** | **4.07** | **22.79** | **8.71** |
| 4096 | `k4v4_l01` | `torch` | 94.32 | 11.96 | 24.84 | 132.17 | 12.23 | 57.73 | 70.07 | 152.05 |
| 4096 | **`k4v4_l01`** | **`triton`** | **5.12** | **11.43** | **28.72** | **45.52** | **12.31** | **6.31** | **18.70** | **11.43** |

Triton `sm_75` kernels use IEEE-754 `tl.div_rn` rounding, bit-exact 1-ULP FP16
overflow guards, and register-resident butterfly FWHT stages (`D ≤ 512`) to stay
**18–22× faster than vectorized PyTorch CUDA** and **byte-for-byte identical** to
CPU NumPy (`32/32` wire checks passed).

## Live Dual-T4 A/B Benchmark: CPU NumPy vs Triton GPU Codec (`Qwen3-1.7B` FP16)

Both runs used identical thermal-purity gates (`cool_p8(68°C)` before opening
CUDA, model + codec warmup outside `ThermalMonitor`, `SwThermalSlowdown==0`,
`max_temp_c < 82°C`, `0` rejected attempts across all 16 GPU runs), direct
10GbE MTU 9000 TCP, `gen_len=64` greedy, and hardened `max_frame_bytes=256 MiB`.
Full receipts: [`live_receipts/dual_t4_live_matrix.json`](live_receipts/dual_t4_live_matrix.json)
(BEFORE), [`live_receipts/dual_t4_live_summary.md`](live_receipts/dual_t4_live_summary.md),
and [`live_receipts/dual_t4_gpu_codec_ab.json`](live_receipts/dual_t4_gpu_codec_ab.json)
(AFTER + A/B ratios).

### Baselines (FRESH GPU-codec run)

| Arm | `S` | Prefill (ms) | TTFT (ms) | ITL p50 (ms) | Dec tok/s | E2E tok/s | `J/tok` | Greedy Match | `T_max` (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `arm1a_single_node_a` | 2048 | 1136.6 | 1136.6 | 84.5 | 11.82 | 9.77 | 5.95 | 64/64 | 63 |
| `arm1a_single_node_a` | 4096 | 3661.7 | 3661.7 | 84.7 | 12.13 | 7.16 | 8.23 | 64/64 | 67 |
| `arm1b_single_node_b` | 2048 | 1269.1 | 1269.1 | 50.5 | 20.20 | 14.42 | **4.04** | 64/64 | 72 |
| `arm1b_single_node_b` | 4096 | 4054.0 | 4054.0 | 65.7 | 15.20 | 7.74 | **7.52** | 64/64 | 73 |
| `arm2_dual_independent` | 2048 | — | — | — | — | **24.72**\* | **4.81** | — | 67 / 73 |
| `arm2_dual_independent` | 4096 | — | — | — | — | **14.72**\* | **7.92** | — | 70 / 74 |

\* Steady-state concurrent sum `e2e_a + e2e_b` (raw orchestrator wall including `cool_p8` + load was `2.64` / `1.76 tok/s`).

### Disaggregated A/B: BEFORE (CPU NumPy) vs AFTER (Fused Triton GPU Codec)

| Arm | `S` | Codec | Ch | CPU → GPU ENC (ms) | ENC Speedup | Wire (ms) / Gbps | CPU → GPU DEC (ms) | DEC Speedup | CPU → GPU TTFT (ms) | CPU → GPU E2E tok/s | `comb_J/tok` | Greedy Match |
| --- | ---: | --- | ---: | --- | ---: | --- | --- | ---: | --- | --- | ---: | :---: |
| `arm3_disagg_tcp_fp16` (A→B) | 2048 | `fp16` | 1 | `18351.0 → 59.9` | **307×** | `326.8` / `5.75` | `124.3 → 67.1` | 1.9× | `19957.3 → 1603.2` | `2.78 → 13.19` | `10.40` | **64/64** |
| `arm3_disagg_tcp_fp16` (A→B) | 4096 | `fp16` | **2** | `10008.7 → 126.0` | **79×** | `767.8` / `4.89` | `493.5 → 311.6` | 1.6× | `14709.3 → 4795.5` | `3.38 → 7.08` | `15.82` | **64/64** |
| **`arm3b_disagg_tcp_k8v4` (A→B)** | **2048** | **`k8v4`** | 1 | `7169.6 → 32.3` | **222×** | **`135.1` / `6.08`** | `1477.3 → 35.6` | **41.5×** | `9916.5 → 1330.2` | `5.02 →` **`14.75`** | `10.01` | **64/64** |
| **`arm3b_disagg_tcp_k8v4` (A→B)** | **4096** | **`k8v4`** | 1 | `16976.9 → 66.3` | **256×** | **`270.8` / `6.07`** | `3011.4 → 76.9` | **39.2×** | `23822.9 →` **`3901.4`** | `2.28 →` **`7.91`** | `14.47` | **64/64** |
| `arm3c_disagg_tcp_k4v4_l01` (A→B) | 2048 | `k4v4_l01` | 1 | `10411.8 → 24.9` | **418×** | `112.3` / `4.82` | `1966.8 → 27.8` | **70.9×** | `13628.0 → 1291.3` | `3.86 → 14.71` | `9.83` | **64/64** |
| `arm3c_disagg_tcp_k4v4_l01` (A→B) | 4096 | `k4v4_l01` | 1 | **`66442.0 → 48.8`** | **1363×** | `232.4` / `4.66` | `3736.5 → 52.4` | **71.3×** | `74003.4 → 3892.6` | `0.82 → 7.86` | `14.49` | `33/64` |
| `arm3d_ctrl_reversed_tcp` (B→A) | 2048 | `fp16` | 1 | `2975.5 → 61.0` | 49× | `488.2` / `3.85` | `618.8 → 39.5` | 15.7× | `5373.8 → 1853.2` | `5.93 → 9.57` | `38.44`† | **64/64** |
| `arm3d_ctrl_reversed_tcp` (B→A) | 2048 | `k8v4` | 1 | `3966.8 → 33.5` | **118×** | `264.4` / `3.11` | **`15644.1 → 35.7`** | **438.7×** | `21086.5 → 1604.2` | `2.39 → 8.27` | `19.27` | **64/64** |
| `arm3d_ctrl_reversed_tcp` (B→A) | 4096 | `fp16` | **2** | `5671.8 → 130.9` | 43× | `1111.0` / `3.38` | `4789.6 → 283.7` | 16.9× | `15354.5 → 5544.2` | `3.06 → 5.60` | `23.34` | **64/64** |
| `arm3d_ctrl_reversed_tcp` (B→A) | 4096 | `k8v4` | 1 | `8044.3 → 69.9` | **115×** | `449.6` / `3.66` | `6129.2 → 59.8` | **102.5×** | `18534.0 → 4597.0` | `2.64 → 6.45` | `16.06` | **64/64** |

† `arm3d S=2048 fp16` decoder bound first and waited `60.8 s` in idle `P0` inside `accept()` while the prefill node completed its `cool_p8` cooldown (275 samples, `2369 J`).

### Honest Takeaways (Wins & Trade-offs)

1. **Before (CPU NumPy negative result):** Network wire time (`111–1014 ms`) and CRC32C (`12–85 ms`) were small; CPU NumPy encode (`3.0–66.4 s`) and decode (`0.12–15.6 s`) completely overwhelmed TTFT (`5.4–74.0 s`), making disaggregated serving `1.3–18×` slower than Single-T4 and burning `17.3–82.0 J/tok`.
2. **After (Triton GPU codec flips single-request disaggregated ahead of Single-T4):** Porting the codec to fused Triton `sm_75` kernels cut encode by **`43×–1,363×`** and decode by **`1.6×–438.7×`**. Combining Node A's faster prefill with Node B's faster decode via `AffineK8V4` (`arm3b`) now **beats both Single-T4 baselines on E2E tok/s** at both `S=2048` (`14.75` vs `9.77` / `14.42 tok/s`) and `S=4096` (`7.91` vs `7.16` / `7.74 tok/s`), **beats Single-T4 Node B TTFT at `S=4096` (`3,901 ms` vs `4,054 ms`)**, beats chunked `FP16` by **`894 ms` TTFT** and **`+11.7%` E2E**, and maintains **`64/64` exact greedy match across all 4 `AffineK8V4` runs**.
3. **Where Single-T4 and Dual-Independent still win:** For unbatched single-request runs, **Dual-Independent (`24.72` / `14.72 tok/s`)** still wins aggregate two-GPU throughput (disaggregation only beats aggregate throughput when prefill/decode are pipelined across concurrent requests), and **Single-T4 (`4.04–8.23 J/tok`)** / **Dual-Independent (`4.81–7.92 J/tok`)** remain more energy-efficient than sequential two-GPU disaggregation (`9.83–15.82 J/tok`, improved up to `5.7×` vs CPU codec).
4. **Codec parity confirmed on real activations:** `RotatedK4V4_L01Fp16` at `S=4096` reproduced the exact same `33/64` greedy match as CPU NumPy (inherent 4-bit quantization drift at long context, not a kernel discrepancy).
5. **RoCEv2 status (`arm4`–`arm7`):** **`BLOCKED_TOPOLOGY_AND_STUB`** — separate L2 `/30` subnets without direct RDMA routing, stubbed RC-QP helper data path, and `8192 KiB` `RLIMIT_MEMLOCK`. Zero silent TCP fallback occurred.

## Architecture & Validated `<=256 MiB` Chunking

- `fabric/_crc32c.c` + `fabric/checksum.py`: Hardened SSE4.2 `_mm_crc32_u64`
  CRC32C (`-Wall -Wextra -Werror -fstack-protector-strong -D_FORTIFY_SOURCE=2`),
  checked `NULL`/`EINVAL` entrypoints, aborting unchecked wrappers, slicing-by-8
  and pure-Python fallbacks, plus `AsyncDigestVerifier`.
- `fabric/kv_codec.py`: Zero-GPU NumPy reference for `DenseFp16`, `AffineK8V4`,
  `RotatedK4V4`, and `RotatedK4V4_L01Fp16`, strict `MAGKV01\0` / `MAGKV02\0`
  192-byte cacheline-aligned framing, balanced `plan_kv_chunks` (`<=256 MiB`),
  and fail-closed `KvChunkAssembler`.
- `fabric/kv_codec_gpu.py`: Lazy-imported PyTorch CUDA + fused Triton `sm_75+`
  encode/decode, reusable `PinnedFrameBuffer`, streaming `send_kv_gpu` (peaks at
  `<= 256 MiB` pinned host RAM even for `448 MiB` `2×14` snapshots), and
  fail-closed `GpuKvChunkAssembler` decoding straight into GPU VRAM and HF
  `DynamicCache` with zero CPU round-trips.
- `fabric/transport.py`: `LoopbackTransport`, `TcpZeroCopyTransport`
  (`FABTCP02`/`FABTCP2H` single frames, `FABCHK01`/`FABCHK1H` validated chunks,
  `recv_snapshot_gpu` sharing the exact hardened ingress path), and fail-closed
  `RoceV2Transport` (**zero silent TCP fallback**).
- `fabric/prefill_worker.py` & `fabric/decode_worker.py`: Disaggregated
  `Qwen3` workers supporting both zero-GPU `mock` mode and GPU-accelerated
  PyTorch/Transformers mode (`codec_device="cuda"`).
- `fabric/observatory_emitter.py`: Optional non-blocking JSON/HTTPS telemetry
  emitter (disabled by default via `--observatory-url ""`).
- `rust/kv_v2_compat.rs`: Rust wire-format compatibility definitions mirroring
  `MAGKV01\0` / `MAGKV02\0`.

## Quick Start

```sh
# CPU build, lint, type-check, unit + security + chunking tests, OPSEC gate
make crc32c
ruff check fabric tests scripts
mypy fabric scripts
pytest -v
python3 scripts/opsec_hygiene_check.py

# Dry-run 7-arm 256 MiB chunk plan & CPU mock verification
python3 scripts/run_live_dual_t4_fabric_bench.py --dry-run
python3 scripts/run_live_dual_t4_fabric_bench.py --mock-cpu
```

Optional GPU dependencies (`pip install ".[torch]"` with CUDA + Triton) enable
`fabric.kv_codec_gpu` and `--codec-device cuda --codec-backend triton`.

## Example Disaggregated Session (RFC 5737 Documentation Addresses)

```sh
# Decode receiver (host 192.0.2.2)
fabric-decode --transport tcp_zerocopy --bind 192.0.2.2:43900 \
  --model-id qwen3-1.7b --backend mock --max-new-tokens 16

# Prefill exporter (host 192.0.2.1 -> 192.0.2.2)
fabric-prefill --transport tcp_zerocopy --connect 192.0.2.2:43900 \
  --encoding k8v4 --wire-version 2 --profile tiny --seq-len 256
```

## Security Hardening (Daybreak Blue)

- **Native CRC32C safety:** Checked `fabric_crc32c_*_checked` entrypoints reject
  `NULL` buffers with non-zero length and `NULL` out-pointers (`-1` / `EINVAL`);
  unchecked C wrappers call `abort()` rather than silently returning `seed`.
- **Cleartext vs authenticated TCP:** `FABTCP02`/`FABCHK01` and `MAGTCP01` are
  cleartext and unauthenticated by default (CRC32C detects accidental corruption
  only). Restrict cleartext mode to loopback or isolated lab interconnects, or
  pass `ssl_context=...` (verified TLS) and/or `auth_key=...` (HMAC-SHA256
  `FABTCP2H`/`FABCHK1H`).
- **Pre-allocation bounds & deadlines:** Fixed 192-byte `MAGKV` headers are
  parsed before payload buffer allocation; `max_frame_bytes` is enforced at
  `256 MiB` (hard ceiling `1 GiB`) alongside an inflight admission budget,
  `max_decoded_bytes` working-memory caps, `head_dim <= 512` Hadamard cap
  (`1 MiB` matrix), and finite per-operation read/write socket deadlines.
- **Chunk integrity:** `KvChunkAssembler` and `GpuKvChunkAssembler` enforce
  strict sequential `chunk_index`, contiguous non-overlapping layers, matching
  `request_id`/`model_hash`/`encoding`/`checksum_mode`, per-chunk envelope &
  payload CRC32C, and poison the assembler on any failure.
- **Fail-closed checksums:** `MAGKV02\0` rejects `ChecksumMode.NONE` by default
  (`allow_unverified=True` opt-in only) and requires out-of-band digest
  verification for `CRC32C_ASYNC_SHA256` / `CRC32C_ASYNC_BLAKE3`.
- **Observatory emitter isolation:** Disabled when URL is empty; non-loopback
  endpoints require `https://` + explicit `allowed_hosts`; all HTTP redirects
  are refused fail-closed; IDs are HMAC-pseudonymized per session, fields are
  allowlisted, `extra` payloads are stripped, and `flush()` uses a condition
  variable without spawning waiter threads.

## Documentation & Governance

- [Quick Start](docs/QUICKSTART.md)
- [Hardware Compatibility](docs/HARDWARE_COMPATIBILITY.md)
- [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

Apache License, Version 2.0. See [`LICENSE`](LICENSE).
