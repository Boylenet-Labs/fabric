# Contributing to Boylenet Fabric

Thank you for contributing to **Boylenet Fabric**. Follow the organization-wide guidelines in [`Boylenet-Labs/.github/CONTRIBUTING.md`](https://github.com/Boylenet-Labs/.github/blob/main/CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](https://github.com/Boylenet-Labs/.github/blob/main/CODE_OF_CONDUCT.md).

## Development Workflow

1. Branch from `main` using a descriptive name (`feat/...`, `fix/...`, `docs/...`, `chore/...`). Keep unrelated cleanup in separate pull requests.
2. For bug fixes, show how to reproduce the original failure (RED) before the fix (GREEN), and add a targeted regression test.
3. For performance or hardware-behavior claims, follow [`BENCHMARK_METHODOLOGY.md`](https://github.com/Boylenet-Labs/.github/blob/main/BENCHMARK_METHODOLOGY.md):
   - Hold inputs, precision, driver, and topology constant between baseline and candidate revisions.
   - Report binary `GiB` / `MiB` / `KiB` units and explicit denominators.
   - Separate on-package power telemetry (`Intel RAPL pkg/psys`, `nvidia-smi` board power) from external wall-meter watts.
   - Preserve negative, throttled, skipped, inconclusive, and blocked results verbatim.
   - Label untested hardware explicitly — never extrapolate untested SKUs as verified.
4. Check dependency licensing for compatibility with `Apache-2.0` before adding code or dependencies.

## Local Verification Commands

See [`docs/QUICKSTART.md`](docs/QUICKSTART.md) for setup details. Before opening a pull request, run:

```bash
# Lint & static checks
ruff check fabric tests scripts && mypy fabric scripts

# Unit / integrity tests
pytest -v

# Automated benchmark/receipt & OPSEC verification (with positive-control self-test)
python3 scripts/verify_benchmarks.py --self-test
python3 scripts/verify_benchmarks.py

# Repository OPSEC hygiene gate
python3 scripts/opsec_hygiene_check.py
```

## OPSEC & Hygiene Rules

- Use a GitHub noreply email in git commits.
- Never commit credentials, tokens, private keys, RFC 1918 private IPv4 addresses, internal hostnames, real MAC addresses, personal home directory paths, or absolute symlinks.
- Use RFC 5737 documentation IP ranges (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`) in examples and fixtures.

## Transparent AI-Assisted Development

Contributors remain fully responsible for code, claims, licenses, and test results they submit. Disclose material AI assistance using the section in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), and distinguish automated test runs from human review and bare-metal hardware verification. See [`AI_ASSISTED_DEVELOPMENT.md`](https://github.com/Boylenet-Labs/.github/blob/main/AI_ASSISTED_DEVELOPMENT.md).
