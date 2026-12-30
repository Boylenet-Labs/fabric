# Boylenet Fabric

*Distributed inference on hardware you already own.*

[![CI](https://github.com/Boylenet-Labs/fabric/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Boylenet-Labs/fabric/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Apache-2.0 disaggregated LLM serving runtime connecting **Prefill ->
GPU-Accelerated Quantized KV Codec (`AffineK8V4` / `RotatedK4V4_L01Fp16`) ->
Validated `<=256 MiB` Chunked Transport -> Decode**.

- **Hardened wire cap:** `max_frame_bytes = 256 MiB` (never raised; `448 MiB`
  `S=4096` `FP16` snapshots stream as validated `2 × 14-layer` `MAGKV02\0` chunks).
- **GPU-resident codec kernels:** Fused Triton `sm_75+` kernels with pinned
  host staging for wire transport (and pure PyTorch CUDA/CPU fallback) for
  `MAGKV02\0` encodings `0–3`. In separately reported Tesla T4 hardware runs
  (`HARDWARE-MEASURED`: `live_receipts/dual_t4_gpu_codec_ab.json`), `32/32`
  GPU/CPU interop tests passed across `D ∈ {64, 128, 256, 512}`: `8/32`
  `DenseFp16` tests assert exact raw wire byte equality, and `24/32` compressed
  encodings assert decoded tolerance parity (`≤1` FP16 ULP on `AffineK8V4` and
  values, exact Layer-0/1 FP16 keys where preserved, `<1e-3` relative L2 on
  rotated keys). `0/32` GPU tests run in CPU-only CI.
- **Honest transport status:** Live dual-T4 benchmarks run over direct 10GbE
  MTU 9000 TCP (`FABTCP02` / `FABCHK01`). Native 25GbE `RoCEv2` Arms 4–7 fail
  closed as **`BLOCKED_TOPOLOGY_AND_STUB`** with **zero silent TCP fallback**.

## Benchmark Summary

Configuration-specific min–max speedup ranges from [`live_receipts/dual_t4_gpu_codec_ab.json`](live_receipts/dual_t4_gpu_codec_ab.json) (**ENC** = encode/compress, **DEC** = decode/decompress; larger is better). These are measured single-card/dual-card hardware ranges across tested configurations, not confidence intervals, CPU CI results, or end-to-end serving speedups.

| Benchmark group | Comparison (`T_baseline / T_candidate`) | Scope | ENC speedup | DEC speedup | Notes |
| --- | --- | --- | ---: | ---: | --- |
| **Compressed codec** (`k8v4`, `k4v4_l01`, `S ∈ {2048, 4096}`) | PyTorch CUDA → fused Triton `sm_75` | Primary GPU microbench (Tesla T4, median of 5 warm runs) | **2.8–3.3×** (`2.76–3.30×`) | **2.6–3.7×** (`2.57–3.75×`) | Full ENC/DEC incl. D2H/H2D/CRC32C; Q+D kernels **13.0–16.8×** |
| **FP16 baseline** (`DenseFp16`, `S=2048`) | PyTorch CUDA → fused Triton `sm_75` | Control config (Tesla T4 microbench) | **1.11×** (`65.01 → 58.38 ms`) | **1.00×** (`21.31 → 21.32 ms`) | Uncompressed control config; keep separate from compressed-codec gains |
| **CPU reference** (live dual-T4 A/B, `n=10` pairs) | NumPy host → fused Triton GPU codec | Secondary cross-environment result | **43×–1,363×** (`43.34–1,362.73×`) | **1.6×–438.7×** (`1.58–438.67×`) | Separate CPU-vs-GPU comparison; do not merge with PyTorch CUDA ratios |

> **Reporting rules:** Keep the **PyTorch CUDA** primary microbenchmark (`2.8–3.3× ENC / 2.6–3.7× DEC`), the **FP16 control** (`1.11× ENC / 1.00× DEC`), and the secondary **NumPy CPU reference** (`43×–1,363× ENC / 1.6×–438.7× DEC`) strictly separate. Interop verification in the hardware receipt records `32/32` checks (`8/32` FP16 raw wire-exact, `24/32` compressed within documented tolerance; `0/32` run in CPU-only CI).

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

## Sub-3-Bit Unbiased-IP Wire Codecs (`MAGKV02\0` only)

Encodings `4`–`6` rotate every vector with the SplitMix64 sign flip plus
Walsh-Hadamard transform and quantize with 4- or 8-level Gaussian Lloyd-Max
centroids, one FP16 scale per vector, plus one FP16 per-`(layer, kv_head)` key
mean `mu_k` in the metadata slab. `MAGKV01\0` rejects them.

| Codec | Wire ID | K / V bits | Per-token-head bytes (`D=128`) | Constant `mu_k` / `(L, H)` | Asymptotic shrink vs FP16 |
| --- | :---: | :---: | ---: | ---: | ---: |
| `RotatedUnbiasedK3V2` (`k3v2`) | `4` | 3 / 2 | `84` = (48+2) + (32+2) | `256 B` (`0.125 B/kv` @ `S=2048`) | `6.10×` |
| `RotatedUnbiasedK2V3` (`k2v3`) | `5` | 2 / 3 | `84` = (32+2) + (48+2) | `256 B` (`0.125 B/kv` @ `S=2048`) | `6.10×` |
| `RotatedUnbiasedK2V2` (`k2v2`) | `6` | 2 / 2 | `68` = (32+2) + (32+2) | `256 B` (`0.125 B/kv` @ `S=2048`) | `7.53×` |

Shrink figures exclude the 192-byte header and 64-byte slab padding (`mu_k`
adds `2 × D` bytes per `(layer, kv_head)`, i.e. `0.125 B/kv` at `S=2048` and
`0.0005 B/kv` at `512K`, giving `6.09×` / `6.09×` / `7.52×` at `S=2048`).
2-bit codes pack 4 per byte (`D/4` bytes); 3-bit codes are a 2-bit plane of
the low bits (`D/4`) followed by a 1-bit plane of the high bit (`D/8`).

> **No model-quality claim.** `ΔPPL`, greedy match and latency have **not** been
> measured for encodings `4`–`6` on any model. The evidence in this repository
> is synthetic (`tests/test_kv_codec_sub3bit.py`). Do not extrapolate from the
> measured table above.

**Per-head key mean-centering with wire `mu_k` restoration (autoregressive-safe).**
Before rotation, keys are centered per `(layer, kv_head)` by subtracting the
FP16 token mean `mu_k_fp16 = mean_t(K).astype(fp16)` in FP32 so a large
`k_proj` bias or DC offset consumes zero quantization bits. `mu_k_fp16` is
carried in the `MAGKV02\0` metadata slab right after the per-vector K/V scales,
and the decoder adds it back (`K_hat = K_centered_hat + mu_k_fp16`) to restore
the exact original uncentered coordinate frame. Decoded prefill keys therefore
work end-to-end for both attention and autoregressive decode generation (newly
appended uncentered keys share the same frame in `fabric-decode` and the
benchmark runners). Values are never centered.

**Lossy, with a stated trade-off.** With `rho = cos(k, c)` between a rotated
vector and its code (`rho² ≈ 0.88` at 2 bits, `0.97` at 3 bits on Gaussian
data):

- Keys use the Unbiased-IP scale `||k||² / <k, c>`: `<k, k̂> = ||k||²` up to
  FP16 rounding, so inner products are not systematically shrunk. The price is
  an RMS norm of `1/rho` times the original (`1/rho²` second moment) and more
  squared error.
- Values use the L2/MMSE scale `<v, c> / ||c||²`: least squared error, inner
  products along `v` shrunk by `rho²`.
- Unbiasedness for arbitrary queries is exact only in expectation over a
  uniformly random rotation; the fixed sign-Hadamard rotation approximates it.

**Spend the extra bit on keys.** `k3v2` and `k2v3` are the same size, but only
key error enters the attention logits. On synthetic isotropic keys (`D=128`,
256 keys, 3 seeds), the enforced acceptance thresholds in
`tests/test_kv_codec_sub3bit.py` are `< 0.7 ×` logit RMSE and `< 0.6 ×`
attention KL of `k2v3` (illustrative observation on that fixture: roughly half
the logit RMSE and KL `≈0.12` vs `≈0.42`).

**Prior art.** The estimator ideas are not new here: random rotation with
per-vector unbiasing scales comes from [EDEN](https://arxiv.org/abs/2108.08842)
(ICML 2022, building on DRIVE) and [RaBitQ](https://arxiv.org/abs/2405.12497)
(SIGMOD 2024). [RaBitQCache](https://arxiv.org/abs/2606.31519) (ICML 2026)
applies rotated binary quantization to the KV cache as a sparse-attention proxy,
and [TurboQuant](https://arxiv.org/abs/2504.19874) (ICLR 2026) applies rotation
plus scalar quantization to KV-cache compression. No parity with any of those
implementations is claimed.

There are no Triton or PyTorch kernels for `4`–`6`: `fabric.kv_codec_gpu` runs
the NumPy reference on the host and reports backend `numpy`.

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
overflow guards, and register-resident butterfly FWHT stages (`D ≤ 512`). With
speedup defined as `S = T_baseline / T_candidate` over the vectorized PyTorch
CUDA baseline (`live_receipts/dual_t4_gpu_codec_ab.json`, median of 5 warm runs
per config on a single Tesla T4), the **configuration-specific min–max ranges**
across the 4 compressed configs (`k8v4`, `k4v4_l01` × `S ∈ {2048, 4096}`) are:
**18.2–22.7×** quantize kernel, **8.8–10.1×** dequantize kernel,
**13.0–16.8×** combined Q+D, **2.8–3.3×** full ENC, and **2.6–3.7×** full DEC
(including D2H/H2D/CRC32C). These are microbenchmark ranges across
configurations, not confidence intervals, CPU CI results, or end-to-end serving
speedups. The separately reported hardware receipt records `32/32` GPU/CPU
interop checks (`8/32` FP16 wire-exact, `24/32` compressed within documented
tolerance; `0/32` execute in CPU-only CI).

## Live Dual-T4 A/B Benchmark: CPU NumPy vs Triton GPU Codec (`Qwen3-1.7B` FP16)

<!-- FABRIC_85E289D1_RECLASS -->
> **Reclassification note (V2.1):** The `85e289d1` receipts below (`dual_t4_live_matrix.json` and `dual_t4_gpu_codec_ab.json`, SHA-256 verified byte-for-byte untouched) are reclassified as **synthetic transport & deterministic wire-parity validation** (their deterministic synthetic prompt produced 3-unique-token `[198, 220, 195, ...]` outputs across `n=1` E2E trials). Natural-language quality, staged crossover, fresh `N=10` paired CIs, and sustained-load results are reported in the V2.1 section below.

Both runs used identical thermal-purity gates (`cool_p8(68°C)` before opening
CUDA, model + codec warmup outside `ThermalMonitor`, `SwThermalSlowdown==0`,
`max_temp_c < 82°C`, `0` rejected attempts across all 16 GPU runs), direct
10GbE MTU 9000 TCP, `gen_len=64` greedy, and hardened `max_frame_bytes=256 MiB`.
Full receipts: [`live_receipts/dual_t4_live_matrix.json`](live_receipts/dual_t4_live_matrix.json)
(BEFORE), [`live_receipts/dual_t4_live_summary.md`](live_receipts/dual_t4_live_summary.md),
and [`live_receipts/dual_t4_gpu_codec_ab.json`](live_receipts/dual_t4_gpu_codec_ab.json)
(AFTER + A/B ratios; note its legacy `"wire_byte_exact_vs_cpu_numpy": "32/32 passed..."`
field is preserved verbatim inside the SHA-256-locked receipt — see structured
erratum [`live_receipts/dual_t4_gpu_codec_ab.erratum.json`](live_receipts/dual_t4_gpu_codec_ab.erratum.json)
for the exact breakdown: `8/32` FP16 wire-exact and `24/32` compressed within
documented tolerance).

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
2. **After (Triton GPU codec flips single-request disaggregated ahead of Single-T4):** Porting the codec to fused Triton `sm_75` kernels cut encode by **`43×–1,363×`** and decode by **`1.6×–438.7×`**. Combining Node A's faster prefill with Node B's faster decode via `AffineK8V4` (`arm3b`) now **beats both Single-T4 baselines on E2E tok/s** at both `S=2048` (`14.75` vs `9.77` / `14.42 tok/s`) and `S=4096` (`7.91` vs `7.16` / `7.74 tok/s`), *(synthetic `n=1`, `G=64`; on NL `S=4096, G=256`, see V2.1 `OP2` `REGRESSION_CONFIRMED`)* **beats Single-T4 Node B TTFT at `S=4096` (`3,901 ms` vs `4,054 ms`)**, beats chunked `FP16` by **`894 ms` TTFT** and **`+11.7%` E2E**, and maintains **`64/64` exact greedy match across all 4 `AffineK8V4` runs**.
3. **Where Single-T4 and Dual-Independent still win:** For unbatched single-request runs, **Dual-Independent (`24.72` / `14.72 tok/s`)** still wins aggregate two-GPU throughput (disaggregation only beats aggregate throughput when prefill/decode are pipelined across concurrent requests), and **Single-T4 (`4.04–8.23 J/tok`)** / **Dual-Independent (`4.81–7.92 J/tok`)** remain more energy-efficient than sequential two-GPU disaggregation (`9.83–15.82 J/tok`, improved up to `5.7×` vs CPU codec).
4. **Codec parity confirmed on real activations:** `RotatedK4V4_L01Fp16` at `S=4096` reproduced the exact same `33/64` greedy match as CPU NumPy (inherent 4-bit quantization drift at long context, not a kernel discrepancy).
5. **RoCEv2 status (`arm4`–`arm7`):** **`BLOCKED_TOPOLOGY_AND_STUB`** — separate L2 `/30` subnets without direct RDMA routing, stubbed RC-QP helper data path, and `8192 KiB` `RLIMIT_MEMLOCK`. Zero silent TCP fallback occurred.

<!-- FABRIC_V21_SECTION_START -->
## Fabric V2.1 — Natural-Language Quality, Staged Crossover, Fresh N=10 CIs & Sustained Load


All V2.1 runs preserve `max_frame_bytes = 256 MiB` (`268435456` bytes), binary `GiB = MiB / 1024`, strict RFC 8259 JSON (`allow_nan=False`), and untouched `85e289d1` receipts (`dual_t4_gpu_codec_ab.json` SHA-256 `db8bd5ed32d1...`, `dual_t4_live_matrix.json` SHA-256 `b8e003d278d6...`). Stage separation audit: `zero_pooling_verified=True`, `stage2_n_pairs=10`, `overlapping_trial_signatures=0`.

### Part 1A — Tesla T4 Quality, Diversity, NIAH & Held-Out PPL (`Qwen3-1.7B` FP16)

Codec backend: `triton`, `enable_thinking=False`, `max_frame_bytes=268435456` (`256 MiB`), `max_decoded_bytes=2.00 GiB`.

| Workload | `S` | Codec | Ch | Status | Score / Recall | Match@128 | Loop Flag |
| --- | ---: | --- | ---: | --- | --- | ---: | :---: |
| `chat` | 202 | `fp16` | 1 | `ok` | — | `128/128` | YES |
| `chat` | 202 | `k8v4` | 1 | `ok` | — | `128/128` | YES |
| `chat` | 202 | `k4v4_l01` | 1 | `ok` | — | `75/128` | no |
| `coding` | 115 | `fp16` | 1 | `ok` | — | `128/128` | no |
| `coding` | 115 | `k8v4` | 1 | `ok` | — | `128/128` | no |
| `coding` | 115 | `k4v4_l01` | 1 | `ok` | — | `13/128` | YES |
| `reasoning` | 146 | `fp16` | 1 | `ok` | acc=`1.00` | `128/128` | YES |
| `reasoning` | 146 | `k8v4` | 1 | `ok` | acc=`1.00` | `128/128` | YES |
| `reasoning` | 146 | `k4v4_l01` | 1 | `ok` | acc=`0.00` | `128/128` | YES |
| `summarization` | 2045 | `fp16` | 1 | `ok` | recall=`7/8` (`0.875`) | `128/128` | no |
| `summarization` | 2045 | `k8v4` | 1 | `ok` | recall=`8/8` (`1.000`) | `5/128` | no |
| `summarization` | 2045 | `k4v4_l01` | 1 | `ok` | recall=`8/8` (`1.000`) | `56/128` | YES |
| `summarization` | 4096 | `fp16` | 2 | `ok` | recall=`8/8` (`1.000`) | `128/128` | no |
| `summarization` | 4096 | `k8v4` | 1 | `ok` | recall=`3/8` (`0.375`) | `19/128` | YES |
| `summarization` | 4096 | `k4v4_l01` | 1 | `ok` | recall=`3/8` (`0.375`) | `14/128` | YES |
| `retrieval` | 512 | `fp16` | 1 | `ok` | acc=`1.00` | `42/42` | no |
| `retrieval` | 512 | `k8v4` | 1 | `ok` | acc=`1.00` | `42/42` | no |
| `retrieval` | 512 | `k4v4_l01` | 1 | `ok` | acc=`1.00` | `7/42` | no |
| `retrieval` | 2048 | `fp16` | 1 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 2048 | `k8v4` | 1 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 2048 | `k4v4_l01` | 1 | `ok` | acc=`1.00` | `6/52` | no |
| `retrieval` | 4096 | `fp16` | 2 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 4096 | `k8v4` | 1 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 4096 | `k4v4_l01` | 1 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 8189 | `fp16` | 4 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 8189 | `k8v4` | 2 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 8189 | `k4v4_l01` | 2 | `ok` | acc=`1.00` | `52/52` | no |
| `retrieval` | 16383 | `fp16` | — | `SKIPPED_VRAM_SPILL` | — | — | — |
| `retrieval` | 16383 | `k8v4` | — | `SKIPPED_VRAM_SPILL` | — | — | — |
| `retrieval` | 16383 | `k4v4_l01` | — | `SKIPPED_VRAM_SPILL` | — | — | — |

| `S_ctx` | Codec | Held-Out PPL (`eval_tokens=255`) | `Delta-PPL%` | Mean KL (nats) |
| ---: | --- | ---: | ---: | ---: |
| 512 | `fp16` | `10.5076` | `+0.00%` | `0.000000` |
| 512 | `k8v4` | `10.6445` | `+1.30%` | `0.001039` |
| 512 | `k4v4_l01` | `11.6023` | `+10.42%` | `0.030309` |
| 2048 | `fp16` | `4.4661` | `+0.00%` | `0.000000` |
| 2048 | `k8v4` | `4.4617` | `-0.10%` | `0.000719` |
| 2048 | `k4v4_l01` | `4.6699` | `+4.56%` | `0.026648` |
| 4096 | `fp16` | `3.1450` | `+0.00%` | `0.000000` |
| 4096 | `k8v4` | `3.1466` | `+0.05%` | `0.000468` |
| 4096 | `k4v4_l01` | `3.3132` | `+5.35%` | `0.024640` |
| 8192 | `fp16` | `2.9139` | `+0.00%` | `0.000000` |
| 8192 | `k8v4` | `2.9315` | `+0.60%` | `0.000447` |
| 8192 | `k4v4_l01` | `3.1402` | `+7.77%` | `0.036394` |

> **Part 1A notes:** `Loop Flag` also fired on `fp16` baselines (`chat`, `reasoning`) due to repeated Markdown formatting/terms (`max_repeat_4gram >= 8`), not 195/198 degeneration. `chat` `k8v4` matched `128/128` at `G=128`, then diverged to `172/256` (`G=256`) and `182/512` (`G=512`). `summarization S=4096` (`k8v4`/`k4v4_l01` `3/8` recall) ran inside the `summarization` subset that hit `94.0 C` (`sw+hw thermal slowdown`); logits are mathematically clock-invariant (outputs stopped at the 512-token limit).

### Stage 1 — Crossover Scout

> Purpose: `discovery_scout_only_never_pooled_with_stage2` (`n=2` per cell; strictly **never pooled** with Stage 2 confirmatory trials).

> **Recovery note:** 123 of 128 planned scout trials completed and logged; final s=4096 c=16 dual_indep_work_conserving hit BrokenPipeError on worker OOM exit before final JSON dump. Per-trial TTFT/ITL/energy omitted because stdout summary recorded status/tok_s/attempts only. Fresh full-telemetry Stage 2 runs separately with zero pooling.

| Arm | `S` | `G` | `C` | Status | Median tok/s | TTFT p50 (ms) | `J/tok` |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `disagg_ab_fp16` | 512 | 128 | 1 | `ok` | `18.55` | — | — |
| `disagg_ab_k4v4_l01` | 512 | 128 | 1 | `ok` | `18.37` | — | — |
| `disagg_ab_k8v4` | 512 | 128 | 1 | `ok` | `18.11` | — | — |
| `disagg_ba_k8v4` | 512 | 128 | 1 | `ok` | `14.10` | — | — |
| `single_a` | 512 | 128 | 1 | `ok` | `13.49` | — | — |
| `single_b` | 512 | 128 | 1 | `ok` | `19.39` | — | — |
| `disagg_ab_fp16` | 2048 | 128 | 1 | `ok` | `14.78` | — | — |
| `disagg_ab_k4v4_l01` | 2048 | 128 | 1 | `ok` | `15.30` | — | — |
| `disagg_ab_k8v4` | 2048 | 128 | 1 | `ok` | `15.38` | — | — |
| `disagg_ba_k8v4` | 2048 | 128 | 1 | `ok` | `9.58` | — | — |
| `single_a` | 2048 | 128 | 1 | `ok` | `10.77` | — | — |
| `single_b` | 2048 | 128 | 1 | `ok` | `16.08` | — | — |
| `disagg_ab_fp16` | 4096 | 128 | 1 | `ok` | `8.40` | — | — |
| `disagg_ab_k4v4_l01` | 4096 | 128 | 1 | `ok` | `9.12` | — | — |
| `disagg_ab_k8v4` | 4096 | 128 | 1 | `ok` | `8.91` | — | — |
| `disagg_ba_k8v4` | 4096 | 128 | 1 | `ok` | `7.79` | — | — |
| `single_a` | 4096 | 128 | 1 | `ok` | `8.22` | — | — |
| `single_b` | 4096 | 128 | 1 | `ok` | `9.19` | — | — |
| `disagg_ab_fp16` | 8192 | 128 | 1 | `ok` | `3.50` | — | — |
| `disagg_ab_k4v4_l01` | 8192 | 128 | 1 | `ok` | `3.83` | — | — |
| `disagg_ab_k8v4` | 8192 | 128 | 1 | `ok` | `3.76` | — | — |
| `disagg_ba_k8v4` | 8192 | 128 | 1 | `ok` | `3.79` | — | — |
| `single_a` | 8192 | 128 | 1 | `ok` | `4.04` | — | — |
| `single_b` | 8192 | 128 | 1 | `thermal_rejected` | — | — | — |
| `disagg_ab_fp16` | 16384 | 128 | 1 | `SKIPPED_VRAM_SPILL` | — | — | — |
| `disagg_ab_k4v4_l01` | 16384 | 128 | 1 | `SKIPPED_VRAM_SPILL` | — | — | — |
| `disagg_ab_k8v4` | 16384 | 128 | 1 | `SKIPPED_VRAM_SPILL` | — | — | — |
| `disagg_ba_k8v4` | 16384 | 128 | 1 | `SKIPPED_VRAM_SPILL` | — | — | — |
| `single_a` | 16384 | 128 | 1 | `SKIPPED_VRAM_SPILL` | — | — | — |
| `single_b` | 16384 | 128 | 1 | `SKIPPED_VRAM_SPILL` | — | — | — |

#### Stage 1 Generation-Length Sweep (`S=4096, C=1`, Coding)

| Arm | `G` | Status | Median tok/s |
| --- | ---: | --- | ---: |
| `disagg_ab_k8v4` | 128 | `ok` | `9.05` |
| `single_a` | 128 | `ok` | `8.43` |
| `single_b` | 128 | `ok` | `9.25` |
| `disagg_ab_k8v4` | 256 | `ok` | `10.09` |
| `single_a` | 256 | `ok` | `9.57` |
| `single_b` | 256 | `ok` | `10.32` |
| `disagg_ab_k8v4` | 512 | `thermal_rejected` | — |
| `single_a` | 512 | `ok` | `9.66` |
| `single_b` | 512 | `ok` | `11.96` |

#### Stage 1 Concurrency & Pipelining Sweep (`G=128`)

| `S` | `C` | Arm | Status | Median System tok/s |
| ---: | ---: | --- | --- | ---: |
| 2048 | 1 | `dual_indep_50_50` | `ok` | `16.31` |
| 2048 | 1 | `pipelined_disagg_k8v4` | `ok` | `15.51` |
| 2048 | 2 | `dual_indep_50_50` | `ok` | `19.30` |
| 2048 | 2 | `dual_indep_work_conserving` | `ok` | `20.29` |
| 2048 | 2 | `pipelined_disagg_k8v4` | `ok` | `23.94` |
| 2048 | 4 | `dual_indep_50_50` | `ok` | `33.86` |
| 2048 | 4 | `dual_indep_work_conserving` | `ok` | `32.12` |
| 2048 | 4 | `pipelined_disagg_k8v4` | `ok` | `32.57` |
| 2048 | 8 | `dual_indep_50_50` | `ok` | `45.01` |
| 2048 | 8 | `dual_indep_work_conserving` | `ok` | `44.98` |
| 2048 | 8 | `pipelined_disagg_k8v4` | `ok` | `40.02` |
| 2048 | 16 | `dual_indep_50_50` | `thermal_rejected` | — |
| 2048 | 16 | `dual_indep_work_conserving` | `thermal_rejected` | — |
| 2048 | 16 | `pipelined_disagg_k8v4` | `SKIPPED_VRAM_SPILL` | — |
| 4096 | 1 | `dual_indep_50_50` | `ok` | `9.22` |
| 4096 | 1 | `pipelined_disagg_k8v4` | `ok` | `8.97` |
| 4096 | 2 | `dual_indep_50_50` | `ok` | `16.85` |
| 4096 | 2 | `dual_indep_work_conserving` | `ok` | `16.54` |
| 4096 | 2 | `pipelined_disagg_k8v4` | `ok` | `13.41` |
| 4096 | 4 | `dual_indep_50_50` | `ok` | `19.53` |
| 4096 | 4 | `dual_indep_work_conserving` | `ok` | `19.51` |
| 4096 | 4 | `pipelined_disagg_k8v4` | `ok` | `17.61` |
| 4096 | 8 | `dual_indep_50_50` | `thermal_rejected` | — |
| 4096 | 8 | `dual_indep_work_conserving` | `thermal_rejected` | — |
| 4096 | 8 | `pipelined_disagg_k8v4` | `ok` | `21.42` |
| 4096 | 16 | `pipelined_disagg_k8v4` | `thermal_rejected` | — |

> **Stage 1 table notes:** At `C=1`, `dual_indep_50_50` runs Node B alone. `S=2048 C=16` `pipelined_disagg_k8v4` rep 0 was `thermal_rejected` (`43.20 tok/s`, `att=4`) and rep 1 was `SKIPPED_VRAM_SPILL`. For `S=4096 C=16`, `pipelined_disagg_k8v4` rep 0 was `thermal_rejected` (`19.27 tok/s`), and both dual-independent arms plus `pipelined_disagg_k8v4` rep 1 (5 trials total) are absent after the `BrokenPipeError` on worker OOM exit.

### Stage 2 — Verified Operating-Region Map (Fresh N=10, Holm-Bonferroni)

**Fresh N=10 paired confirmation** (`holm_bonferroni`, `alpha=0.05`, `0` pooled Stage 1 trials, max Holm diff `0.00e+00`, max Wilcoxon diff `0.00e+00`): `WIN_STAT_AND_PRACTICAL=4`, `WIN_STAT_MARGINAL=1`, `INCONCLUSIVE=3`, `REGRESSION_CONFIRMED=6`.

| Comparison | Metric | Cand Med | Base Med | Mean Delta (95% Boot CI) | Signed % (Thresh) | Raw `p` / `p_holm` | `J/tok` (C vs B)* | Verdict | Interpretation |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- | --- |
| `op1_e2e_ab_vs_single_b` (Short S=512 G=128: A->B K8V4 vs Single B) | `end_to_end_tok_s` | `18.280` | `18.888` | `-0.543` `[-0.882, -0.112]` | `-2.88%` (`3%`) | `0.0645` / `0.1934` | `3.12` vs `3.07` | **`INCONCLUSIVE`** | Inconclusive (insufficient evidence at N=10; NOT confirmed regression) |
| `op1_ttft_ab_vs_single_b` (Short S=512 G=128 TTFT: A->B K8V4 vs Single B) | `ttft_p50_ms` | `410.092` | `197.522` | `+211.712` `[+206.177, +217.103]` | `-107.36%` (`3%`) | `0.0020` / `0.0273` | `3.12` vs `3.07` | **`REGRESSION_CONFIRMED`** | Confirmed regression (95% CI strictly worse) |
| `op1_energy_ab_vs_single_b` (Short S=512 G=128 J/tok: A->B K8V4 vs Single B) | `energy_j_per_tok` | `3.124` | `3.071` | `+0.029` `[-0.036, +0.080]` | `-0.95%` (`5%`) | `0.2324` / `0.2324` | `3.12` vs `3.07` | **`INCONCLUSIVE`** | Inconclusive (insufficient evidence at N=10; NOT confirmed regression) |
| `op2_e2e_ab_vs_single_b` (Crossover S=4096 G=256: A->B K8V4 vs Single B) | `end_to_end_tok_s` | `10.824` | `11.241` | `-0.344` `[-0.443, -0.229]` | `-3.07%` (`3%`) | `0.0039` / `0.0273` | `5.87` vs `5.30` | **`REGRESSION_CONFIRMED`** | Confirmed regression (95% CI strictly worse) |
| `op2_ttft_ab_vs_single_b` (Crossover S=4096 G=256 TTFT: A->B K8V4 vs Single B) | `ttft_p50_ms` | `4396.422` | `3652.755` | `+694.062` `[+584.864, +784.959]` | `-18.89%` (`3%`) | `0.0020` / `0.0273` | `5.87` vs `5.30` | **`REGRESSION_CONFIRMED`** | Confirmed regression (95% CI strictly worse) |
| `op2_e2e_ab_vs_ba_reversed` (Placement S=4096 G=256: A->B vs Reversed B->A) | `end_to_end_tok_s` | `10.824` | `8.839` | `+2.108` `[+1.935, +2.287]` | `+24.12%` (`3%`) | `0.0020` / `0.0273` | `5.87` vs `7.13` | **`WIN_STAT_AND_PRACTICAL`** | Stat + practical win (>=3%) |
| `op2_energy_ab_vs_single_b` (Crossover S=4096 G=256 J/tok: A->B K8V4 vs Single B) | `energy_j_per_tok` | `5.868` | `5.296` | `+0.565` `[+0.493, +0.635]` | `-10.64%` (`5%`) | `0.0020` / `0.0273` | `5.87` vs `5.30` | **`REGRESSION_CONFIRMED`** | Confirmed regression (95% CI strictly worse) |
| `op3_e2e_ab_vs_single_b` (Long S=8192 G=128: A->B K8V4 vs Single B) | `end_to_end_tok_s` | `3.954` | `3.901` | `+0.053` `[+0.032, +0.075]` | `+1.37%` (`3%`) | `0.0039` / `0.0273` | `18.59` vs `15.18` | **`WIN_STAT_MARGINAL`** | Stat win, <3% practical (end_to_end_tok_s) |
| `op3_ttft_ab_vs_single_b` (Long S=8192 G=128 TTFT: A->B K8V4 vs Single B) | `ttft_p50_ms` | `15824.050` | `15341.743` | `+488.345` `[+301.312, +709.838]` | `-3.19%` (`3%`) | `0.0020` / `0.0273` | `18.59` vs `15.18` | **`REGRESSION_CONFIRMED`** | Confirmed regression (95% CI strictly worse) |
| `op3_energy_ab_vs_single_b` (Long S=8192 G=128 J/tok: A->B K8V4 vs Single B) | `energy_j_per_tok` | `18.588` | `15.178` | `+3.346` `[+3.207, +3.457]` | `-22.01%` (`5%`) | `0.0020` / `0.0273` | `18.59` vs `15.18` | **`REGRESSION_CONFIRMED`** | Confirmed regression (95% CI strictly worse) |
| `op4_toks_pipe_vs_wc` (Conc S=2048 C=2: Pipelined vs Work-Cons) | `system_tok_s` | `23.756` | `19.039` | `+4.957` `[+4.210, +5.789]` | `+26.15%` (`3%`) | `0.0020` / `0.0273` | `2.89` vs `4.82` | **`WIN_STAT_AND_PRACTICAL`** | Stat + practical win (>=3%) |
| `op4_toks_pipe_vs_5050` (Conc S=2048 C=2: Pipelined vs Static 50/50) | `system_tok_s` | `23.756` | `19.967` | `+3.973` `[+3.253, +4.756]` | `+19.93%` (`3%`) | `0.0020` / `0.0273` | `2.89` vs `4.72` | **`WIN_STAT_AND_PRACTICAL`** | Stat + practical win (>=3%) |
| `op4_itl99_pipe_vs_wc` (Conc S=2048 C=2 ITL p99: Pipelined vs Work-Cons) | `itl_p99_ms` | `112.503` | `122.082` | `-10.700` `[-20.232, -0.628]` | `+8.54%` (`3%`) | `0.0645` / `0.1934` | `2.89` vs `4.82` | **`INCONCLUSIVE`** | Inconclusive (insufficient evidence at N=10; NOT confirmed regression) |
| `op4_energy_pipe_vs_wc` (Conc S=2048 C=2 J/tok: Pipelined vs Work-Cons) | `energy_j_per_tok` | `2.886` | `4.817` | `-1.974` `[-2.096, -1.856]` | `+40.78%` (`5%`) | `0.0020` / `0.0273` | `2.89` vs `4.82` | **`WIN_STAT_AND_PRACTICAL`** | Stat + practical win (>=5%) |

> **\*Energy accounting scope (`OP1`–`OP4`):** In `OP1`–`OP3` (`C=1`), `single_b` integrates active energy on Node B alone, whereas `disagg_ab_k8v4` / `disagg_ba_k8v4` sum both GPUs. In `OP4` (`C=2`), `combined_energy_j` sums each worker's **active execution window only** (`2.91 s` of `10.78 s` for pipelined Node A; `7.82 s` of `13.45 s` for work-conserving Node B) — idle time after a worker finishes is excluded.

| `OP4` Energy Sensitivity (median `J/tok`) | Pipelined | Work-Conserving | Reduction (med ratio) |
| --- | ---: | ---: | ---: |
| As published (active windows only) | `2.8865` | `4.8173` | `40.1%` |
| `+10 W` idle tail | `3.1978` | `5.0420` | `36.6%` |
| `+25 W` idle tail | `3.6643` | `5.3790` | `31.9%` |
| Active power over full wave (upper bound) | `4.5039` | `6.1042` | `26.2%` |
| Sustained Mins 1–2 (matched dual-GPU mean) | `3.412` | `4.294` | `20.5%` |

> **`OP4` finite-wave `C=2` scope:** `OP4` is a single two-request burst wave. At `C=2` (`max_b=1`), `dual_indep_work_conserving` dispatched `(node_a_reqs=1, node_b_reqs=1)` in `10/10` pairs (no queued work left to rebalance, equivalent to static 50/50), so wall time was straggler-bound by Node A (`13.41 s` vs `7.82 s`). Under continuous load both arms delivered identical `25.60 tok/s` (`24` requests each) in Mins 1–2. In Stage 1, pipelining trailed static 50/50 at `S=2048 C=4/8` (`32.57` vs `33.86`, `40.02` vs `45.01 tok/s`) and `S=4096 C=2/4` (`13.41` vs `16.85`, `17.61` vs `19.53 tok/s`).

### Sustained-Load Thermal & Throughput Stability

Duration per arm: `900 s`, telemetry `1.0 Hz`, abort threshold `90.0 C`, cooldown target `68.0 C` (`P8`), `n = 1` run per arm.

#### Matched Valid Dual-GPU Window (Minutes 1–2, pre-abort)

| Arm | Requests | Mean tok/s | Mean Dual-GPU `J/tok` | Node A Start Temp (C) |
| --- | ---: | ---: | ---: | ---: |
| `dual_indep_work_conserving (S=2048, G=128, C=2)` | `24` | `25.60` | `4.294` | `59.0` |
| `pipelined_disagg_k8v4 (S=2048, G=128, C=2)` | `24` | `25.60` | `3.412` | `46.0` |

#### Right-Censored 15-Min Exposure (`0..900 s`; baseline includes ~12 min Node B solo)

| Arm | Overall tok/s* | Min1 -> Last | Decay % | `J/tok`* | A/B Steady Temp (C) | A/B SM Drift % | SW Onset (A/B, s) | Abort |
| --- | ---: | --- | ---: | ---: | --- | --- | --- | :---: |
| `dual_indep_work_conserving (S=2048, G=128, C=2)` (includes ~12 min Node B solo) | `14.65` | `25.60` -> `12.80` | `-50.00%` | `4.71` | N/A (aborted @ t=153s) / `84.0` | N/A (aborted) / `-56.0`% | `101.8` / `480.5` | `True` |
| `pipelined_disagg_k8v4 (S=2048, G=128, C=2)` | `22.33` | `25.60` -> `19.20` | `-25.00%` | `4.36` | `88.0` / `83.0` | `-58.5`% / `-46.1`% | `295.1` / `None` | `False` |

> **Sustained-load disclosures:** (1) Under `dual_indep_work_conserving`, Node A hit the `90.0 C` abort at `t=153 s` (`samples_count=153`), so Mins 4–15 ran Node B solo and omit Node A's post-abort idle power (Mins 7–15 mean `J/tok`: `dual_indep_work_conserving` `4.77 J/tok`, `pipelined_disagg_k8v4` `4.73 J/tok`). (2) Under `pipelined_disagg_k8v4`, Node A was throttled in `567/853` `~1 Hz` samples (pinned at `300 MHz` from Min 7) and `ttft_p50_ms` surged `2.4x` (`1668 ms` Min 5 -> `3930–3995 ms` Mins 6–15); decode Node B stayed below `SW Thermal Slowdown` (`0` throttled samples, max `83.0 C`). (3) `n = 1` run per arm. (4) Arm 2 Node A started `13 C` cooler (`46.0 C` vs `59.0 C`) after Arm 1's early abort. `sw_thermal_duration_s` records a `~1 Hz` **sample count** (not exact wall seconds). Post-900s drain accounting: `dual_indep_work_conserving` `102` in buckets (`14.51 tok/s`) vs `103` total (`14.65 tok/s`, `13184` tokens incl. post-900s drain); `pipelined_disagg_k8v4` `155` in buckets (`22.04 tok/s`) vs `157` total (`22.33 tok/s`, `20096` tokens incl. post-900s drain).

### Failures, VRAM Spills, Thermal Rejections & Exploratory Observations

- **Quality VRAM spills:** `3` (retrieval S=16383 `fp16`, retrieval S=16383 `k8v4`, retrieval S=16383 `k4v4_l01`)
- **Quality thermal-purity flags:** `1` (`summarization` max=94.0C (sw_thermal_slowdown_0x20;hw_thermal_slowdown_0x40))
- **Stage 1 VRAM spills:** `7`; thermal retries/rejects: `18`
- **Stage 2 VRAM spills:** `0`; thermal retries/rejects: `0`
- **Sustained emergency aborts:** `1`
- **Exploratory observation only (NOT confirmatory):** At `S=8192`, first-attempt thermal passes were: Stage 1, `single_b` `0/2` (`2/2` thermal rejections) vs `disagg_ab_k8v4` `2/2`; Stage 2, `single_b` `10/10` vs `disagg_ab_k8v4` `10/10` (`0` rejections on both arms). The Stage 1 contrast did not recur in Stage 2.

### Future Optimizations (Deferred — Not Mutated Mid-Benchmark)

- **Eliminate redundant 3x multi-chunk Rx `crc32c(mv)`:** An independent RTX 2080 Ti wire-parity audit (`32/32` parity, `512/512` exact `AffineK8V4` reasoning match, `12/12` NIAH) identified that multi-chunk receive computes `crc32c(mv)` three times per chunk (`~55–190 ms` latency opportunity at `S=4K..8K`). Deferred intentionally so all V2.1 receipts measure one frozen runtime.
- **No adaptive scheduler yet:** This PR delivers the empirical operating-region map and policy findings only; zero production scheduler code is added.
- **Passive-cooling / SDPA limits:** Unfused math SDPA on `sm_75` Tesla T4 requires `16 GiB` for attention logits at `S=16384` (`SKIPPED_VRAM_SPILL`); Flash/MemEff attention or chunked prefill is needed beyond `S=8192`.

Charts: [`v21_quality_ppl_retrieval.svg`](live_receipts/charts/v21_quality_ppl_retrieval.svg), [`v21_stage1_crossover.svg`](live_receipts/charts/v21_stage1_crossover.svg), [`v21_stage2_paired_ci.svg`](live_receipts/charts/v21_stage2_paired_ci.svg), [`v21_sustained_load.svg`](live_receipts/charts/v21_sustained_load.svg).
<!-- FABRIC_V21_SECTION_END -->

## Orchestra Multi-System Receipts (2026-12-21)

Sanitized, hash-verified multi-system follow-up results are documented in [`docs/orchestra_20261221_receipts.md`](docs/orchestra_20261221_receipts.md) with machine-readable summary [`live_receipts/orchestra_20261221_summary.json`](live_receipts/orchestra_20261221_summary.json):

- **Asymmetric `1P:2D` (`H3A`, `VERIFICATION` / `BOARD`):** Workstation RTX 2080 Ti (11 GiB) GPU `AffineK8V4` prefill → 2× Tesla T4 decode (`28/28` exact split-arm wire requests / `3,584/3,584` tokens; `C=2: 22.703 tok/s`, `req1` TTFT `2009.57 ms`, all-req p50 `1534.39 ms` vs `1P:1D` `4662.82 ms`; `C=4: 23.479 tok/s`, `1.27×` vs `1P:1D`, `0.85–0.91×` vs `2×T4 indep`, all-req TTFT p50 `5192.25 ms` vs `1P:1D` `10672.48 ms`; `2×T4` TTFT excludes queue wait; pinpoints sequential `DecodeWorker` HoL queuing `3,564.1 ms` p50 at `C=4`).
- **Fabric V2.2 Gen 3 (`H2A`, `EXPLORATION` — NOT pooled into confirmation):** `n=24` complete pairs across 8 archived `op4` partial JSONs (`persistent_workers=false`; `pipelined_disagg_k8v4` median `40.79 tok/s`, `47.64 ms` P99 ITL, `1.804 J/tok` vs V2.1 `23.76 tok/s`, `112.50 ms`, `2.89 J/tok`; CUDA Graph `dual_indep_work_conserving` `54.57 tok/s` / `2.059 J/tok` matched, `54.68 tok/s` / `2.057 J/tok` `n=25` all-ok).
- **Communication Avoidance `F02` Block A (`BOARD`):** `9/9 ok`, `21.6901 tok/s` (`disagg_ab_k8v4`), `app_crc32c_verified=true` (`6/6`), plus two live-only bugs caught on `50%/75%` prefix arms (`_MAX_RECEIPT_BYTES=4096` vs `>=5,314 B` metadata, operator-log observation; and `C=1` `prefix_cache.clear()`).
- **Synchronized Thermal Study (`H2B` R4, `BOARD`) & Live `F60` Event (`ABORTED`, `live_measurement_eligible=false`):** 1 Hz + BMC/IPMI cooling curves (`RMSE 0.392°C / 0.274°C`), passive-T4 `P0` idle self-heating (`+1.0°C/min` vs `-3.0°C/min` active, operator-log observation), and passive-T4 overheat (`48°C → 88°C`, `13.43 → 4.60 tok/s`, confounded with differing prompts/proxy 14B model) with batch-level guard-lag disclosure (at least `~82 s` after first `>85°C` reading; rows `12–14` heat-affected).

## Architecture & Validated `<=256 MiB` Chunking

- `fabric/_crc32c.c` + `fabric/checksum.py`: Hardened SSE4.2 `_mm_crc32_u64`
  CRC32C (`-Wall -Wextra -Werror -fstack-protector-strong -D_FORTIFY_SOURCE=2`),
  checked `NULL`/`EINVAL` entrypoints, aborting unchecked wrappers, slicing-by-8
  and pure-Python fallbacks, plus `AsyncDigestVerifier`.
- `fabric/kv_codec.py`: Zero-GPU NumPy reference for `DenseFp16`, `AffineK8V4`,
  `RotatedK4V4`, `RotatedK4V4_L01Fp16`, and the Unbiased-IP `k3v2` / `k2v3` /
  `k2v2` codecs, strict `MAGKV01\0` / `MAGKV02\0`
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
- `fabric/ring_guard.py`: Pure-stdlib unidirectional ring mesh reboot-pause
  safety validator, partition-free failover simulator (Tarjan SCC, widest-path
  bottleneck bandwidth, SRLG fate-sharing, and KV-flow capacity checks), and
  deterministic SHA-256 maintenance planner (`fabric.ring_maintenance_plan.v1`).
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

- [Boylenet Labs Portfolio](https://boylenet-labs.github.io/portfolio.html)
- [Quick Start](docs/QUICKSTART.md)
- [Hardware Compatibility](docs/HARDWARE_COMPATIBILITY.md)
- [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

Apache License, Version 2.0. See [`LICENSE`](LICENSE).
