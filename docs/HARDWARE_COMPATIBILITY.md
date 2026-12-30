# Hardware Compatibility Matrix — Boylenet Fabric

Every entry is strictly grounded in `README.md` and JSON receipts under `live_receipts/`. Workflow configuration is distinguished from receipt-backed hardware results. Hardware without live receipts in this repository is explicitly marked **UNTESTED**.

## Evidence Labels

- **`CI-CONFIGURED`:** Checked by `.github/workflows/ci.yml` on `ubuntu-latest` CPU runners (`0/32` GPU interop tests run in CPU-only CI).
- **`HARDWARE-MEASURED`:** Backed by a SHA-256-verified historical receipt under `live_receipts/`; not continuously re-executed in CI.
- **`HARDWARE-VERIFICATION-ONLY`:** Narrow functional verification receipt, not a general codec compatibility or performance certification.
- **`BLOCKED_TOPOLOGY_AND_STUB` / `UNTESTED`:** Not currently runnable or lacking bundled receipts.

## Covered Configurations

| Platform / Component | Configuration / Details | Evidence Status | Source |
| --- | --- | :---: | --- |
| CPU-only mock & unit suite | SSE4.2 CRC32C (`fabric/_crc32c.c`) with slicing-by-8 & pure-Python fallbacks; NumPy KV codec; `pytest -v -rs`; Rust wire-compat tests; `dry-run` / `--mock-cpu` (`0/32` GPU tests execute) | **`CI-CONFIGURED`** | `.github/workflows/ci.yml` (`ubuntu-latest`, Python 3.12 / 3.13) |
| Dual NVIDIA Tesla T4 (`sm_75`) | Standalone GPU codec microbenchmark + live dual-T4 `Qwen3-1.7B` FP16 A/B (`S=2048, 4096`, `gen_len=64`, `max_frame_bytes=256 MiB`, Triton `sm_75` & PyTorch CUDA; `32/32` interop = `8` wire-exact + `24` tolerance-bounded) | **`HARDWARE-MEASURED`** | `live_receipts/dual_t4_gpu_codec_ab.json` (+ `.erratum.json`), `live_receipts/dual_t4_live_matrix.json` |
| NVIDIA GeForce RTX 2080 Ti (`sm_75`) | Asymmetric `H3A` `1P:2D` (`n=2..3`): RTX 2080 Ti `AffineK8V4` GPU prefill -> 2x Tesla T4 decode (`28/28` split-arm requests completing with exact greedy token-ID parity, `3,584/3,584` tokens; `S=2048, G=128`; not raw wire-byte equality or general codec certification) | **`HARDWARE-VERIFICATION-ONLY`** (`H3A 1P:2D`) | `live_receipts/orchestra_20261221_summary.json`, `docs/orchestra_20261221_receipts.md` |
| Direct 10GbE MTU 9000 TCP | `FABTCP02` / `FABCHK01` framing, validated `2 x 14-layer` `MAGKV02\0` chunking for `S=4096` FP16 (`448 MiB`), `cool_p8(68°C)` thermal gate (`<82°C`, `0` rejected attempts) | **`HARDWARE-MEASURED`** | `live_receipts/dual_t4_gpu_codec_ab.json`, `live_receipts/dual_t4_live_summary.md` |

## Blocked / Known Limitations

| Configuration | Status | Documented Reason |
| --- | :---: | --- |
| Native 25GbE `RoCEv2` (Arms 4-7) | **BLOCKED_TOPOLOGY_AND_STUB** | Separate L2 `/30` subnets without direct RDMA routing, stubbed RC-QP helper data path, and `8192 KiB` `RLIMIT_MEMLOCK`; fails closed with zero silent TCP fallback. |
| `RotatedK4V4_L01Fp16` at `S=4096` | **QUALIFIED LIMITATION** | Reproduces `33/64` greedy match (identical between CPU NumPy and Triton GPU codec) due to 4-bit quantization drift at long context, not a kernel error. |

## Untested Hardware (PRs Welcome)

| Platform / Component | Status | Notes |
| --- | :---: | --- |
| NVIDIA Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell | **UNTESTED** | Triton kernels target `sm_75+`, but no receipts are bundled here. |
| AMD ROCm / Intel Arc / Apple Silicon GPUs | **UNTESTED** | CPU NumPy fallback works without CUDA; GPU codec path is untested. |
| Routed 25GbE/100GbE `RoCEv2` or InfiniBand RDMA | **UNTESTED** | Blocked pending RC-QP implementation and RDMA-routable lab topology. |
