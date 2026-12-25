#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone OPSEC and secret-hygiene scanner for Boylenet-Labs/fabric."""

from __future__ import annotations

import ipaddress
import os
import re
import sys
from pathlib import Path

ALLOWED_IPV4_NETS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("127.0.0.1/32"),
)

IPV4_RE = re.compile(
    r"(?<![0-9.])(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![0-9.])"
)

# Split literal prefixes so this scanner passes its own check.
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("host-home-path", re.compile(r"(?:^|[\s'\"=(])/(?:home|Users)/[A-Za-z0-9._-]+")),
    ("internal-local-domain", re.compile(r"\b[A-Za-z0-9-]+\." + r"local\b", re.IGNORECASE)),
    ("personal-email-domain", re.compile(r"@" + r"(?:gmail|me|pm)\.(?:com|me)\b", re.IGNORECASE)),
    ("private-key-header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE " + r"KEY-----")),
    ("ssh-public-key", re.compile(r"\bssh-" + r"(?:ed25519|rsa|ecdsa)\s+[A-Za-z0-9+/]{16,}")),
    (
        "token-prefix",
        re.compile(
            r"\b(?:"
            + r"gh[pousr]_[A-Za-z0-9]{20,}"
            + r"|github_pat_[A-Za-z0-9_]{20,}"
            + r"|pk-" + r"lf-[A-Za-z0-9_-]{8,}"
            + r"|sk-" + r"lf-[A-Za-z0-9_-]{8,}"
            + r")\b"
        ),
    ),
)

IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"})


def _allowed_ip(addr_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(addr_str)
    except ValueError:
        return True
    return any(addr in net for net in ALLOWED_IPV4_NETS)


def scan_tree(root: Path) -> list[str]:
    findings: list[str] = []
    root_resolved = root.resolve()
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for name in sorted(files):
            path = Path(cur) / name
            rel = path.relative_to(root).as_posix()
            if rel == ".git" and not path.is_symlink() and path.is_file():
                gitdir_lines = path.read_bytes().splitlines()
                if len(gitdir_lines) == 1 and gitdir_lines[0].startswith(b"gitdir: "):
                    continue
            if path.is_symlink():
                target = os.readlink(path)
                if os.path.isabs(target):
                    findings.append(f"{rel}: absolute symlink target {target!r}")
                    continue
                try:
                    resolved = path.resolve(strict=True)
                except OSError as exc:
                    findings.append(f"{rel}: broken symlink ({exc})")
                    continue
                if not resolved.is_relative_to(root_resolved):
                    findings.append(f"{rel}: symlink escapes repository root")
                    continue
            if not path.is_file():
                continue
            raw = path.read_bytes()
            if b"\0" in raw:
                continue
            text = raw.decode("utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                for m in IPV4_RE.finditer(line):
                    ip = m.group(0)
                    if not _allowed_ip(ip):
                        findings.append(f"{rel}:{lineno}: disallowed IPv4 address {ip}")
                for rule, rx in FORBIDDEN_PATTERNS:
                    if rx.search(line):
                        findings.append(f"{rel}:{lineno}: forbidden pattern ({rule})")
    return findings


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parents[1]
    findings = scan_tree(root)
    if findings:
        for item in findings:
            print(f"OPSEC-FAIL: {item}", file=sys.stderr)
        return 1
    print("OPSEC-PASS: repository scan clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
