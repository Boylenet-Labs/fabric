# Orchestra Multi-System Receipts (2026-12-21)

This note records sanitized, hash-verified multi-system receipts collected after Fabric V2.1 under strict provenance separation (`VERIFICATION`, `EXPLORATION`, and `ABORTED / live_measurement_eligible=false`). Machine-readable summary: [`live_receipts/orchestra_20261221_summary.json`](../live_receipts/orchestra_20261221_summary.json).

All internal addresses, hostnames, UPS unit labels, and local filesystem paths are scrubbed; hardware is referenced solely by generic device class. Existing V1 and V2.1 receipts and `SHA256SUMS` entries remain untouched.

---

## 1. Live Asymmetric `1P:2D` Disaggregated Serving (`H3A`, `BOARD` — `VERIFICATION`)

- **Topology:** Workstation RTX 2080 Ti (11 GiB) GPU `AffineK8V4` prefill → 10GbE TCP (`crc32c_singlepass`, SSE4.2) → two Tesla T4 (15 GiB) decode workers (`decode0`: active-cooled Tesla T4, `decode1`: passive-cooled Tesla T4).
- **Workload:** `Qwen/Qwen3-1.7B` FP16, `S=2048`, `G=128`, `codec_device=cuda`, `decode_attn_impl=eager`, `queue_depth_aware` dispatch, seed `20261221`.
- **Execution design:** Two separate zero-edit blocks with `P8` cooldown between blocks: Block 1 (`C=2`, `n=3`) and Block 2 (`C=4`, `n=2` fallback after a `C=4, n=3` attempt tripped the passive T4 `85.0°C` thermal guard at `5m47s`). Classified `VERIFICATION` (not `CONFIRMATION`) because `n < 10`.
- **Raw receipt SHA-256 prefixes:** summary `a06b593fb91a`, `C=2` `d06261277d8d`, `C=4` `d4b6d5b39757`.

| Concurrency | Arm | `n` | Mean Aggregate `tok/s` (Median) | 95% Student-t CI (`tok/s`) | `req1` Mean TTFT (ms) (`req1` Median)\* | All-Req TTFT p50 (ms) (Min–Max)\* | Load Split (`decode0` / `decode1`) | Exact Greedy Parity |
| :---: | --- | ---: | ---: | --- | ---: | ---: | :---: | :---: |
| `C=2` | **`1P:2D` (RTX 2080 Ti → 2×T4)** | 3 | **`22.703`** (`23.449`) | `[18.831, 26.574]` | `2009.57` (`1565.09`) | **`1534.39`** (`1327.50–3284.35`) | `3 / 3` (50/50) | `6/6` (100%) |
| `C=2` | `1P:1D` (RTX 2080 Ti → 1×T4) | 3 | `17.901` (`17.932`) | `[17.580, 18.223]` | `1663.74` (`1597.96`) | **`4662.82`** (`1595.40–7767.93`) | — | `6/6` (100%) |
| `C=2` | `2×T4` independent† | 3 | `26.838` (`27.255`) | `[24.723, 28.953]` | `890.45` (`880.21`) | `898.23` (`842.00–949.15`) | `3 / 3` (50/50) | `3/6` |
| `C=4` | **`1P:2D` (RTX 2080 Ti → 2×T4)** | 2 | **`23.479`** (`23.479`) | `[12.437, 34.522]` | `2280.80` (`2280.80`) | **`5192.25`** (`1221.92–11971.43`) | `4 / 4` (50/50) | `8/8` (100%) |
| `C=4` | `1P:1D` (RTX 2080 Ti → 1×T4) | 2 | `18.552` (`18.552`) | `[17.829, 19.276]` | `1731.79` (`1731.79`) | **`10672.48`** (`1528.27–20039.21`) | — | `8/8` (100%) |
| `C=4` | `2×T4` independent† | 2 | `25.866` (`25.866`) | `[19.446, 32.286]` | `943.36` (`943.36`) | `943.36` (`861.98–995.68`) | `4 / 4` (50/50) | `6/8` |

\* *`req1` vs all-request TTFT scope:* The raw summary fields `2009.57` / `1663.74` / `2280.80` / `1731.79 ms` measure **first request per trial only (`req1_ttft_ms`)**, where Trial 0 of `1P:2D` also carried `~1.36 s` cold-start T4 initialization (`t4_init_ms`, raising `C=2` `req1` mean `2009.57 ms` above `req1` median `1565.09 ms`). Across **all requests**, `1P:2D` is roughly **3× faster at `C=2`** (`1534.39` vs `4662.82 ms` p50) and **~2× faster at `C=4`** (`5192.25` vs `10672.48 ms` p50) than `1P:1D`.
† *Queue-wait asymmetry:* `2×T4 independent` TTFT **excludes queue wait**, whereas split arms (`1P:2D`, `1P:1D`) **include queue wait inside `transfer_ms`** (`req1` matches the scored definition; cross-arm all-request TTFT is not directly comparable without queue wait on `2×T4`).

- **Paired throughput ratios:**
  - `1P:2D / 1P:1D`: **`1.268×`** (`C=2`, 95% CI `[1.044, 1.493]`) and **`1.266×`** (`C=4`, 95% CI `[0.621, 1.910]`).
  - `1P:2D / 2×T4 independent`: **`0.847×`** (`C=2`) and **`0.907×`** (`C=4`).
- **Root cause of `1P:2D` ceiling:** Prefill on the Workstation RTX 2080 Ti was `2.18×` faster than Tesla T4 at `C=4` (`408 ms` vs `888 ms` median), `2.03×` faster at `C=2`. However, single-connection sequential `DecodeWorker` acceptance created head-of-line (HoL) queuing inside `transfer_ms`:
  - At `C=4`, `1P:2D` `transfer_ms` p50 across all 8 requests was **`3,564.1 ms`** (range `597.1–11,326.4 ms`); queued requests `2–3` waited median **`8,714.6 ms`** (range `6,461.2–11,326.4 ms`).
  - `1P:1D` `transfer_ms` p50 was `10,078.4 ms` (queued requests `2–3` median `16,282.3 ms`, range `13,145.9–19,440.2 ms`).
- **Parity & audit disclosures (`exit_code=4`, `status=parity_failed` retained honestly):**
  - Split arms (`1P:2D` and `1P:1D`) achieved **`28/28` exact wire requests (`3,584/3,584` tokens)** against both `AffineK8V4` and FP16 references, with SSE4.2 CRC32C OK on every frame and zero non-finite values.
  - All 5 mismatches (`3` at `C=2`, `2` at `C=4`) occurred on `2×T4 independent` (`prompt_index=0`, local T4 FP16 prefill vs Workstation RTX 2080 Ti FP16 reference), diverging at `first_mismatch_index=0` (position-shifted `125/128` matches reflect repeated output tokens, not near-match accuracy).
  - Prompts were synthetic sequences that collapsed into repetitive output (e.g., `126/128` identical tokens), so exact greedy parity validates wire transport rather than natural-language quantization quality. Reference token lists were not archived inside the receipt JSONs.
  - At `n=2` or `n=3`, exact Student-t 95% CIs span wide intervals (including negative lower bounds for TTFT); treat as small-sample descriptive intervals.

---

## 2. Fabric V2.2 Gen 3 Exploration (`H2A` — `EXPLORATION`, NOT POOLED INTO CONFIRMATION)

> **Status: `EXPLORATION — NOT POOLED INTO CONFIRMATION`.** External UPS load surges prevented completion of an uninterrupted `N=10` confirmatory run. Values below are recomputed directly from the 8 archived `op4_concurrent_s2048_c2_g128` partial JSON receipts (`9` archived attempt records total, including `1` UPS-guard-only abort with no trial JSON). Do not pool with V2.1 Stage 2 or treat as confirmatory evidence.

- **Workload:** `op4_concurrent_s2048_c2_g128` (`S=2048, G=128, C=2`) with CUDA Graph decode (`persistent_workers=false` on every raw trial; non-persistent workers) and `crc32c_singlepass`.
- **Source partial receipt SHA-256 prefixes (8 JSON files):** `27e6d60d46de`, `6d29d392575f`, `3b05a9108579`, `8e0e2d67232a`, `65b5e32a4933`, `d4e85dd1cb3a`, `39548240a490`, `b7df5b0636c5`.
- **Matched complete 3-arm pairs (`n=24`; 1 additional `ups_abort` on `pipelined_disagg_k8v4` leaves `n=25` ok trials for `dual_indep_*`):**

| Arm | `n` | Median System `tok/s` (Range) | Median ITL p99 (ms) | Median Active-Window `J/tok`\* |
| --- | ---: | ---: | ---: | ---: |
| `pipelined_disagg_k8v4` (Gen 3 exploration) | 24 | **`40.79`** (`40.20–42.08`) | **`47.64`** | **`1.804`** |
| `dual_indep_work_conserving` (CUDA Graph, matched pairs) | 24 | `54.57` (`53.14–56.52`) | `30.82` | `2.059` |
| `dual_indep_work_conserving` (CUDA Graph, all ok trials) | 25 | `54.68` | `30.22` | `2.057` |
| `dual_indep_50_50` (CUDA Graph, matched pairs) | 24 | `55.00` (`53.03–56.52`) | `31.98` | `2.056` |
| *Reference: Fabric V2.1 `pipelined_disagg_k8v4` (Stage 2, `N=10`)* | *10* | *`23.76`* | *`112.50`* | *`2.886`* |

\* *Energy scope:* Sums each GPU's active execution window only (consistent with V2.1 `OP4` active-window accounting; excludes post-completion idle tails). Note that CUDA Graph decoding lifted `dual_indep_work_conserving` (`54.57–54.68 tok/s`) above `pipelined_disagg_k8v4` (`40.79 tok/s`) on raw throughput while `pipelined_disagg_k8v4` retained lower active-window `J/tok` (`1.804` vs `2.057–2.059`).

---

## 3. Communication Avoidance `F02` Block A (`BOARD`)

- **Configuration:** `op2_crossover_s4096_g256_rcbd` (`S=4096, G=256, C=1`), `prefix_reuse_pct=0`, `decode_engine=cudagraph`, `codec_backend=triton`, `wire_integrity_mode=crc32c_singlepass`, `max_frame_bytes=268,435,456` (`256 MiB`).
- **Raw receipt SHA-256 prefix:** `9146b517ced1`.
- **Measured Block A results (`9/9 ok`, `9/9 cudagraph_active=true`, `6/6` disaggregated `app_crc32c_verified=true`):**
  - `disagg_ab_k8v4` (`n=3`): median **`21.6901 tok/s`** (`[21.8686, 21.6749, 21.6901]`), median combined `3.0782 J/tok`, `full_encoded_wire_bytes == delta_wire_bytes == 205,521,088` (`cached_tokens=0`).
  - `disagg_ba_k8v4` (`n=3`): median **`21.2140 tok/s`** (`[21.3463, 21.2140, 20.9351]`), median combined `3.1067 J/tok`, `full_encoded_wire_bytes == delta_wire_bytes == 205,521,088` (`cached_tokens=0`).
  - `single_b` (`n=3`): median **`22.5079 tok/s`** (`[22.4959, 22.7984, 22.5079]`).
- **Operational disclosures:** Two pre-trial pauses fired cleanly at the external UPS headroom gate (peak `88.0%` vs `90.0%` abort threshold). NVML throttle flag `0x4` (software power cap) appeared on every trial (outside the `0xe0` thermal reject mask). `prefill.thermal.joules_per_token` divides by 1 prefill token and equals total `energy_j`; it is not cited as a per-token decode efficiency metric.
- **Two live-only bugs caught on `50% / 75%` prefix-reuse arms (no partial receipt fabricated):**
  1. `TransportError: receipt exceeds 4096 bytes` — the `4,096 B` metadata receipt cap (`_MAX_RECEIPT_BYTES=4096`) was exceeded by `S=4096` block metadata (`>=5,314 B`, **operator-log / registry observation** — aborted attempt wrote no JSON receipt), crashing the `50%` arm before pair completion.
  2. `op2` uses `concurrency=1` and invokes `prefix_cache.clear()` per trial, forcing `cached_tokens == 0` even after fixing the metadata frame cap. Follow-up prefix-reuse testing requires raising the metadata frame cap and running at `C>=2`.

---

## 4. Synchronized Thermal Study (`H2B` R4, `BOARD`) & Live `F60` Passive-T4 Event (`ABORTED`)

### 4a. 1 Hz GPU + BMC/IPMI Cooling Recovery Curves (`H2B` R4, `BOARD`)

- **Setup:** Dual-T4 paired cooling study (`OP4: S=2048, G=128, C=2`), `1 Hz` NVML sampling synchronized with BMC/IPMI inlet sensors (TLS skip-verify disclosed in runner logs; no fan-control writes).
- **Raw receipt SHA-256 prefixes:** window 0 `82b54729ea3c`, matched-start rerun `e92f7fe58dc2`.
- **Window 0 completed cooling recovery (`28.02 s`, `29` samples; `18.0°C` / `20.0°C` BMC inlet ambient):**
  - **Passive-cooled Tesla T4:** `74.0°C → 68.0°C` in `28.02 s` (mean idle `19.943 W`, fixed-peak mono-exp diagnostic fit `tau=19.6 s`, `T_inf=66.7°C`, **`RMSE=0.392°C`**; note a floating-start fit gives `tau=14.6 s`, `RMSE=0.356°C`, so `tau` is diagnostic only, not a physical constant).
  - **Active-cooled Tesla T4:** `68.0°C → 61.0°C` in `28.02 s` (mean idle `14.344 W`, fixed-peak mono-exp diagnostic fit `tau=41.59 s`, `T_inf=53.39°C`, **`RMSE=0.274°C`**).
- **Matched-start follow-up status:** Window 0 exited `4` (`START_CONDITION_UNMATCHED`: `56°C < 59°C - 2°C`). The matched-start rerun (`54°C / 55°C` verified in `24.189 s`) ran `21.946 s` (`512` tokens) before external UPS load reached `94.0%` (`exit_code=2`), leaving `n_cohorts=1` (`INSUFFICIENT_COHORTS` for held-out ODE CV).

### 4b. `P0` Idle Self-Heating Observation (Passive vs Active Tesla T4 — Operator Log / Registry)

During the aborted `H3A` diagnostic cooldown archive (SHA-256 prefix `82532ea5841d`; `180 s` idle with PyTorch CUDA context resident in `P0`, `~28 W`, **recorded in operator log / registry notes rather than completed trial arrays**), opposite thermal slopes emerged:

- **Passive-cooled Tesla T4:** **heated** `73°C → 76°C` (`+3°C / 180 s` = **`+1.0°C/min`** net self-heating; also heated `55°C → 61°C` during `69.1 s` pre-trial warmup, then cooled immediately on exit to `P8`).
- **Active-cooled Tesla T4:** **cooled** `66°C → 57°C` (`-9°C / 180 s` = **`-3.0°C/min`** net cooling).

Operational takeaway: inter-trial cooldown on passive-cooled T4s must release the CUDA context (return to `P8`, `~11 W`) rather than idling in `P0`.

### 4c. Live `F60` System A Passive-T4 Thermal Overheat (`ABORTED`, `live_measurement_eligible=false`)

- **Raw receipt SHA-256 prefix:** `4dfb746bd88f`.
- **Run status:** **`ABORTED_GUARD_BREACH` (`live_measurement_eligible=false`)**. Static default routing completed System A (`16/16` requests, `7/16` qualified, `12/16` SLO pass, `252.824 s` makespan, `8.413 tok/s` overall) and tripped `passive_t4_temp_breach: 88.00°C >= 85.0°C` at `sys_B_batch_0`. Systems B and C executed `0/16` requests (`c_vs_b_qualified_speedup_x=null`).
- **Observed passive-T4 throughput drop (confounded with proxy model & prompt differences):** Passive T4 temperature climbed **`48.0°C → 88.0°C`** across System A, while per-request decode throughput dropped from **`13.43 tok/s`** (`A[0]`, `48–55°C`, `1471`-tok summarization) to **`7.21 tok/s`** (`A[12]`, `490`-tok coding), **`4.62 tok/s`** (`A[13]`, `434`-tok reasoning), and **`4.60 tok/s`** (`A[14]`, `487`-tok coding). **Important confounder disclosure:** System A used **different prompts across rows** (`76–255` char frozen prompt strings) and registry disclosures note **proxy model serving (`Qwen2.5-Coder 7B Q8_0 / 14B Q4_K_M` proxies vs frozen `qwen3_1.7b..14b` request labels)** — `A[0]` requested `4B`, `A[2]/[13]/[14]` requested `14B`, and `A[10]–[12]` requested `8B`. Therefore, the `2.92×` drop (`13.43 → 4.60 tok/s`) is **not purely thermal**.
- **Mandatory guard-timing disclosure (independent Opus 5.5 audit):** Because the runner used **batch-level guard polling (`batch_size=4`)** with up to **`~40 s` snapshot lag** checked only between batches, the passive T4 **crossed the `85°C` abort threshold mid-batch — at least `~82 s` after the first `>85°C` reading (`86°C`; prior reading `80°C` was `46 s` earlier) before tripping at `88°C` on the next batch boundary (`sys_B_batch_0`)**. Consequently, the final System A requests (`rows 12–14`) were **heat-affected**, System A is **not** uncontaminated, and the abort was **not** instantaneous. Future live retries must check passive-T4 temperature per request or on a dedicated timer.
- **Process disclosures:** Receipt recorded `exit_code=3` while the process exited `1`; `t6_f60_c_oracle_relative_pct` and `c_vs_a_qualified_speedup_x` were emitted as `0.0` (treat as `null` given `live_measurement_eligible=false`); pre-run safety snapshot noted a second UPS offline (`CRITICAL` scoped clearance); teardown race cleared cleanly post-exit (GPU back to `P8`, `0 MiB` used).

---

## Reproducibility & Provenance Notes

- All numeric summaries in this document and [`live_receipts/orchestra_20261221_summary.json`](../live_receipts/orchestra_20261221_summary.json) were recomputed from raw trial arrays and audited read-only.
- No production serving code or V2.1 benchmark artifacts were mutated in this documentation addition.
