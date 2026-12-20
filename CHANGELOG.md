# Changelog

All notable changes to **Boylenet Fabric** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Reproducible quick-start guide (`docs/QUICKSTART.md`), receipt-grounded hardware compatibility matrix (`docs/HARDWARE_COMPATIBILITY.md`), benchmark verification script (`scripts/verify_benchmarks.py`) with SHA-256 manifest (`live_receipts/SHA256SUMS`), and `.github/workflows/benchmark-verify.yml`.
- Repository-local governance and metadata pack: `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, YAML GitHub issue forms (`.github/ISSUE_TEMPLATE/`), and `.github/PULL_REQUEST_TEMPLATE.md`.
- Initial `Boylenet-Labs/fabric` implementation (`d177a0c`) with fused Triton `sm_75+` quantized KV codecs (`AffineK8V4`, `RotatedK4V4_L01Fp16`), pure PyTorch CPU/CUDA fallback, validated `<=256 MiB` chunked `MAGKV02\0` framing, SSE4.2 hardware CRC32C library, Rust interop compatibility test, and live dual-T4 A/B benchmark receipts.
- CI pipeline running SSE4.2 CRC32C build, OPSEC hygiene gate, `ruff`, `mypy`, `pytest`, and dry-run `256 MiB` chunk plan checks.

### Changed

- Added the standardized Boylenet Fabric tagline to `README.md` (PR #1, `42a59d4`).
- Added CI and Apache-2.0 license badges alongside documentation navigation links in `README.md`.

### Fixed

- Accepted and snapshotted `memoryview` inputs in `AsyncDigestVerifier.submit` (`85e289d`).

[Unreleased]: https://github.com/Boylenet-Labs/fabric/compare/main...HEAD
