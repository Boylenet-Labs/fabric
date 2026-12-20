## What changed and why?

<!-- Link the issue (if any) and explain the concrete problem, root cause, and change. Keep unrelated cleanup in separate PRs. -->

## Verification (RED -> GREEN)

<!-- List exact commands, hardware (GPU/CPU SKU, driver/kernel if relevant), pass/fail results, and any skipped tests. For bug fixes, explain or show how the original failure (RED) was reproduced before the fix (GREEN). -->

- [ ] Tests/checks added or updated for the changed behavior
- [ ] Untested hardware/paths explicitly labeled

```text
# Paste sanitized command outputs / summaries here
```

## Performance & units (if applicable)

<!-- For performance claims, provide baseline and candidate revisions, matched timing windows, repeated-run spread, explicit denominators, and machine-readable receipts. -->

- [ ] All memory/storage/bandwidth sizes use binary **`GiB` / `MiB` / `KiB`** units (not ambiguous `GB`/`MB` where binary is meant)
- [ ] On-package power telemetry (e.g., Intel RAPL `pkg`/`psys`, `nvidia-smi` board power) is labeled separately from external wall-meter watts
- [ ] Negative, throttled, skipped, inconclusive, or blocked results remain explicitly documented (no silent fallback or omission)

## OPSEC, security & license checklist

- [ ] Diff, tests, fixtures, and logs contain **zero** credentials, API keys, tokens, private keys, or personal data
- [ ] Zero RFC 1918 private IPv4 addresses, internal hostnames, real MAC/interface IDs, or personal home directory paths
- [ ] Zero absolute symlinks committed (`git ls-files` / CI OPSEC hygiene gate passes)
- [ ] New dependencies, copied code, and licenses are checked for SPDX compatibility and proper attribution

## AI assistance disclosure

AI-assisted tools were used during development, testing, and review. I take responsibility for the submitted changes.

<!-- Adjust the disclosure above only if your workflow differed, accurately distinguishing automated test runs from human review/hardware verification. -->
