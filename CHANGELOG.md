# Changelog

All notable changes to **Boylenet Fabric** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `MAGKV02\0` wire encodings `4 = RotatedUnbiasedK3V2`, `5 = RotatedUnbiasedK2V3` and `6 = RotatedUnbiasedK2V2`: bit-packed 3/2-bit Lloyd-Max codes after sign-Hadamard rotation, one FP16 scale per vector (`84`, `84` and `68` bytes per K+V head vector at `D=128`), plus FP16 per-`(layer, kv_head)` key mean `mu_k` (`2 * D` bytes per layer-head, `0.125 B/kv` at `S=2048`) in the metadata slab. `MAGKV01\0` rejects them; encodings `0`–`3` are unchanged.
- Per-`(layer, kv_head)` key mean-centering (`K - mu_k_fp16`) on encode with exact `mu_k_fp16` restoration (`K_hat = K_centered_hat + mu_k_fp16`) on decode for encodings `4`–`6`, keeping decoded prefill keys in the original uncentered coordinate frame so they work end-to-end for both attention and autoregressive decode generation.
- Unbiased-IP key scale and L2/MMSE value scale, lossy by design (`1/rho` RMS norm inflation versus `rho²` shrinkage). Prior art: EDEN, RaBitQ, RaBitQCache (ICML 2026) and TurboQuant.
- NumPy host fallback for the new encodings in `fabric.kv_codec_gpu`, Rust slab-sizing constants, and `tests/test_kv_codec_sub3bit.py`. Model-level quality for these encodings has not been measured.
- Reproducible quick-start guide (`docs/QUICKSTART.md`), receipt-grounded hardware compatibility matrix (`docs/HARDWARE_COMPATIBILITY.md`), benchmark verification script (`scripts/verify_benchmarks.py`) with SHA-256 manifest (`live_receipts/SHA256SUMS`), and `.github/workflows/benchmark-verify.yml`.
- Repository-local governance and metadata pack: `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, YAML GitHub issue forms (`.github/ISSUE_TEMPLATE/`), and `.github/PULL_REQUEST_TEMPLATE.md`.
- Initial `Boylenet-Labs/fabric` implementation (`d177a0c`) with fused Triton `sm_75+` quantized KV codecs (`AffineK8V4`, `RotatedK4V4_L01Fp16`), pure PyTorch CPU/CUDA fallback, validated `<=256 MiB` chunked `MAGKV02\0` framing, SSE4.2 hardware CRC32C library, Rust interop compatibility test, and live dual-T4 A/B benchmark receipts.
- CI pipeline running SSE4.2 CRC32C build, OPSEC hygiene gate, `ruff`, `mypy`, `pytest`, and dry-run `256 MiB` chunk plan checks.

### Changed

- Added the standardized Boylenet Fabric tagline to `README.md` (PR #1, `42a59d4`).
- Added CI and Apache-2.0 license badges alongside documentation navigation links in `README.md`.

### Fixed

- Replaced `assert` statements in `fabric/` codec paths with explicit `CodecError` checks so they survive `python -O`.
- Accepted and snapshotted `memoryview` inputs in `AsyncDigestVerifier.submit` (`85e289d`).

[Unreleased]: https://github.com/Boylenet-Labs/fabric/compare/main...HEAD
