# Live Dual-T4 Boylenet Fabric Benchmark Summary (`Qwen3-1.7B` FP16)

- **Schema:** `fabric.dual_t4_matrix.v1` (strict RFC 8259 JSON, `allow_nan=False`)
- **Receipt:** `live_receipts/dual_t4_live_matrix.json`
- **Hardened wire cap:** `max_frame_bytes = 268435456` (`256 MiB`, never raised)
- **Chunking:** `S=4096` `FP16` (`448 MiB`) transferred via validated `2 × 14-layer` `MAGKV02\0` chunks (`224 MiB + 192 B` each); `S=2048` `FP16` (`224 MiB`), `AffineK8V4` (`98 / 196 MiB`), and `RotatedK4V4_L01Fp16` (`64.56 / 129.13 MiB`) transferred as single `FABTCP02` frames.
- **Thermal purity:** `cool_p8(target_c=68.0)` executed *before* opening CUDA context on every worker; model load + 1 tiny warmup (`S=32`, 2 decode steps) executed *outside* `ThermalMonitor`. All 16 live GPU arm-runs passed with `sw_thermal_slowdown=false`, `max_temp_c <= 79°C` (`< 82°C` reject limit), and `0` rejected attempts.
- **Network used:** Direct 10GbE MTU 9000 TCP fabric (`NODE_A_10G_IP <-> NODE_B_10G_IP`).
- **RoCEv2 status (Arms 4–7):** **`BLOCKED_TOPOLOGY_AND_STUB`** (zero silent TCP fallback; production hosts untouched).
- **Post-run service restoration:** the standalone inference service on Node B restored and verified `active`.

## Measured Results (`gen_len=64` greedy)

| Arm | `S` | Codec | Chunks | Wire (MiB) | Shrink | Prefill (ms) | Encode (ms) | Xfer (ms) | CRC32C (ms) | DecKV (ms) | Gbps | TTFT (ms) | ITL p50/p95/p99 (ms) | Dec tok/s | E2E tok/s | `comb_J/tok` | Greedy Match | `T_max` P/D (°C) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | :---: | :---: |
| `arm1a_single_node_a` | 2048 | `fp16` | 0 | 0 | 1.00× | 1149.0 | — | — | — | — | — | 1149.0 | 85.5 / 102.7 / 108.8 | 11.68 | 9.66 | 6.160 | 64/64 | 67 |
| `arm1a_single_node_a` | 4096 | `fp16` | 0 | 0 | 1.00× | 3691.9 | — | — | — | — | — | 3691.9 | 82.3 / 100.0 / 104.5 | 12.06 | 7.11 | 8.243 | 64/64 | 70 |
| `arm1b_single_node_b` | 2048 | `fp16` | 0 | 0 | 1.00× | 1282.9 | — | — | — | — | — | 1282.9 | 45.8 / 62.0 / 64.2 | 21.30 | 14.93 | 3.970 | 64/64 | 73 |
| `arm1b_single_node_b` | 4096 | `fp16` | 0 | 0 | 1.00× | 3992.9 | — | — | — | — | — | 3992.9 | 65.7 / 69.0 / 73.0 | 15.34 | 7.84 | 7.565 | 64/64 | 74 |
| `arm2_dual_independent` | 2048 | `fp16` | 0 | 0 | 1.00× | 1166.4 / 1265.8 | — | — | — | — | — | 1166.4 / 1265.8 | — | 11.68 / 20.83 | 9.63 + 14.75 = **24.38**\* | **5.039** | — | 65 / 73 |
| `arm2_dual_independent` | 4096 | `fp16` | 0 | 0 | 1.00× | 3626.6 / 4020.7 | — | — | — | — | — | 3626.6 / 4020.7 | — | 12.22 / 15.32 | 7.22 + 7.81 = **15.03**\* | **7.863** | — | 66 / 74 |
| `arm3_disagg_tcp_fp16` (A→B) | 2048 | `fp16` | 1 | 224.00 | 1.00× | 1136.3 | 18351.0 | 345.6 | 42.8 | 124.3 | 5.44 | 19957.3 | 47.9 / 51.9 / 57.7 | 21.16 | 2.78 | 28.015 | **64/64** | 60 / 75 |
| `arm3_disagg_tcp_fp16` (A→B) | 4096 | `fp16` | **2** | 448.00 | 1.00× | 3543.0 | 10008.7 | 664.1 | 83.0 | 493.5 | 5.66 | 14709.3 | 66.3 / 73.2 / 86.6 | 15.10 | 3.38 | 25.233 | **64/64** | 60 / 75 |
| `arm3b_disagg_tcp_k8v4` (A→B) | 2048 | `k8v4` | 1 | 98.00 | 2.29× | 1134.5 | 7169.6 | **135.1** | 17.1 | 1477.3 | **6.09** | 9916.5 | 44.4 / 48.7 / 52.1 | **22.66** | 5.02 | 17.345 | **64/64** | 60 / 74 |
| `arm3b_disagg_tcp_k8v4` (A→B) | 4096 | `k8v4` | 1 | 196.00 | 2.29× | 3541.7 | 16976.9 | **292.9** | 35.7 | 3011.4 | 5.61 | 23822.9 | 66.2 / 75.2 / 76.8 | 14.98 | 2.28 | 32.496 | **64/64** | 60 / 75 |
| `arm3c_disagg_tcp_k4v4_l01` (A→B) | 2048 | `k4v4_l01` | 1 | 64.56 | 3.47× | 1138.1 | 10411.8 | **111.4** | 11.8 | 1966.8 | 4.86 | 13628.0 | 46.6 / 50.2 / 54.5 | 21.75 | 3.86 | 21.219 | **64/64** | 60 / 74 |
| `arm3c_disagg_tcp_k4v4_l01` (A→B) | 4096 | `k4v4_l01` | 1 | 129.13 | 3.47× | 3558.1 | 66442.0 | **266.8** | 23.5 | 3736.5 | 4.06 | 74003.4 | 69.2 / 85.5 / 92.0 | 14.20 | 0.82 | 82.025 | 33/64 | 65 / 79 |
| `arm3d_ctrl_reversed_tcp` (B→A) | 2048 | `fp16` | 1 | 224.00 | 1.00× | 1265.5 | 2975.5 | 514.1 | 41.5 | 618.8 | 3.66 | 5373.8 | 85.9 / 99.9 / 101.9 | 11.83 | 5.93 | 48.946 | **64/64** | 71 / 74 |
| `arm3d_ctrl_reversed_tcp` (B→A) | 2048 | `k8v4` | 1 | 98.00 | 2.29× | 1260.7 | 3966.8 | 214.9 | 20.6 | 15644.1 | 3.83 | 21086.5 | 90.1 / 115.4 / 125.6 | 11.28 | 2.39 | 22.512 | **64/64** | 70 / 74 |
| `arm3d_ctrl_reversed_tcp` (B→A) | 4096 | `fp16` | **2** | 448.00 | 1.00× | 3879.6 | 5671.8 | 1013.6 | 85.3 | 4789.6 | 3.71 | 15354.5 | 87.1 / 109.6 / 114.2 | 11.52 | 3.06 | 25.763 | **64/64** | 69 / 74 |
| `arm3d_ctrl_reversed_tcp` (B→A) | 4096 | `k8v4` | 1 | 196.00 | 2.29× | 3897.3 | 8044.3 | 463.2 | 34.5 | 6129.2 | 3.55 | 18534.0 | 90.7 / 106.0 / 112.9 | 11.22 | 2.64 | 26.265 | **64/64** | 69 / 74 |

\* Raw `combined_end_to_end_tok_s` in the JSON (`1.48` / `1.65 tok/s`) divided total tokens by orchestrator wall time including `cool_p8` (~32 s on Node B) + model load (~5 s) + warmup (~1 s); steady-state concurrent sum `e2e_a + e2e_b` is `24.38 tok/s` (`S=2048`) and `15.03 tok/s` (`S=4096`).

## Key Findings (Positive & Negative Results)

1. **Wire transport, chunking, and integrity worked flawlessly:** All 10 disaggregated 10GbE TCP transfers passed `crc32c_ok=true`, including both `S=4096` `448 MiB` `FP16` validated **`2 × 14-layer` `<= 256 MiB` chunked** runs (`64/64` exact greedy match in both directions). `AffineK8V4` achieved **`2.29×` shrink**, **`2.27×–2.56×` faster transfer** (`135.1 ms` / `292.9 ms`), **`17.1–35.7 ms` CRC32C**, and **`64/64` exact greedy match** across all 4 runs (both directions, both `S=2048` and `S=4096`). `RotatedK4V4_L01Fp16` achieved **`3.47×` shrink** (`111.4 ms` / `266.8 ms` transfer, `11.8–23.5 ms` CRC32C) with `64/64` match at `S=2048` and **`33/64` at `S=4096`**.
2. **Real hardware asymmetry detected by the reversed control (`arm3d`):** Node A is slightly faster at prefill (`1.12×` at `S=2048`, `1.08×` at `S=4096`), Node B is substantially faster at decode (`1.82×` at `S=2048`, `1.27×` at `S=4096`), and TCP throughput is asymmetric (`5.44–6.09 Gbps` A→B vs `3.55–3.83 Gbps` B→A).
3. **Negative result — Single-T4 and Dual-Independent decisively beat CPU-codec disaggregated E2E:** Network transfer (`111–1014 ms`) and CRC32C (`12–85 ms`) were small; **CPU NumPy encode (`3.0–66.4 s`) + CPU decode (`0.12–15.6 s`) completely dominated TTFT (`5.4–74.0 s`), E2E tok/s (`0.82–5.93` vs `7.11–14.93` single / `15.03–24.38` dual-independent), and `J/tok` (`17.3–82.0` vs `3.97–8.24` single / `5.04–7.86` dual-independent)** while keeping both GPUs burning idle `P0` power waiting for CPU codec threads. Host CPU jitter also caused large run-to-run spikes on CPU encode/decode (`fp16 S=2048` encode `18.35 s` vs `10.01 s` at `S=4096`; `k4v4_l01 S=4096` encode `66.44 s`; `k8v4 S=2048` B→A decode `15.64 s`).
4. **Arms 4–7 (`rocev2`) failed closed as `BLOCKED_TOPOLOGY_AND_STUB`:**
   - Separate L2 `/30` subnets with no direct RDMA route between Node A and Node B (traffic routes via management gateway).
   - Native helper binary missing on Node B and `RoceV2Transport` RC-QP data path remains a fail-closed stub.
   - `RLIMIT_MEMLOCK` is `8192 KiB` on both nodes (below `224 / 448 MiB` MR registration size).
   - Zero silent TCP fallback executed; production hosts untouched.
5. **Next engineering lever:** Port `DenseFp16` / `AffineK8V4` / `RotatedK4V4_L01Fp16` encode/decode off CPU NumPy onto GPU kernels (eliminating `float32` CPU clamping & host copies), then pair with direct L2 25GbE RoCEv2 pinned-MR transport.
