# Security Policy — Boylenet Fabric

## Reporting a Vulnerability

**Do not open a public GitHub issue, pull request, or discussion for security vulnerabilities or leaked secrets.**

Report security concerns privately using one of the following channels:

1. **GitHub Private Vulnerability Reporting** via this repository's **Security** tab (if enabled).
2. **Organization Security Contact:** Follow the canonical private contact instructions in [`Boylenet-Labs/.github/SECURITY.md`](https://github.com/Boylenet-Labs/.github/blob/main/SECURITY.md).

## What to Include

- Affected component, release tag (if any), or commit SHA.
- Impact summary and required preconditions.
- A minimal, sanitized reproducer using synthetic inputs and RFC 5737 documentation addresses (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`).

## Hygiene & Disclosure Boundaries

- Never send live credentials, API tokens, private keys, personal data, RFC 1918 network details, or unsanitized host logs.
- Reports are reviewed and coordinated privately on a best-effort basis; remediation timelines depend on severity and hardware reproduction availability.
- Supported versions: latest commit on `main`.
