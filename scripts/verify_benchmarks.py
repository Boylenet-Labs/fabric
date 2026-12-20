#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Automated benchmark receipt, SHA-256, binary-unit, and OPSEC verifier (stdlib only).

Validates:
1. Strict RFC 8259 JSON parsing (no NaN/Infinity/-Infinity, recursive finiteness,
   no duplicate object keys) for all JSON receipts under configured receipt directories.
2. SHA-256 integrity against pinned digests and checked-in SHA256SUMS manifests.
3. Binary unit discipline (MiB/GiB pair consistency within +-0.02 GiB) in docs.
4. OPSEC and symlink hygiene (no absolute/escaping symlinks, RFC 1918 IPv4,
   personal home paths, private keys, or API tokens): ALWAYS runs the built-in
   scan_opsec_text() across non-binary repo files PLUS delegates to the
   repository's own OPSEC gate when configured.

Usage:
  python3 scripts/verify_benchmarks.py --self-test
  python3 scripts/verify_benchmarks.py [--json] [--check-yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_DIRS: tuple[str, ...] = ('live_receipts',)
DOC_CHECK_PATHS: tuple[str, ...] = ('README.md', 'live_receipts/dual_t4_live_summary.md', 'docs')
PINNED_SHA256: tuple[tuple[str, str], ...] = ()
MANIFEST_FILES: tuple[str, ...] = ('live_receipts/SHA256SUMS',)
CHECK_YAML_DEFAULT: bool = False
OPSEC_SCRIPT: str | None = 'scripts/opsec_hygiene_check.py'
OPSEC_ARGS: tuple[str, ...] = ()

IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".venv", "target"}
)
SKIP_BUILTIN_OPSEC_FILES: frozenset[str] = frozenset(
    {".github/scripts/opsec_hygiene_check.py", "scripts/opsec_hygiene_check.py"}
)
PRIVATE_IPV4_NETS = (
    ipaddress.ip_network((0x0A000000, 8)),  # RFC 1918 /8
    ipaddress.ip_network((0xAC100000, 12)),  # RFC 1918 /12
    ipaddress.ip_network((0xC0A80000, 16)),  # RFC 1918 /16
    ipaddress.ip_network((0x64400000, 10)),  # RFC 6598 CGNAT
    ipaddress.ip_network((0xA9FE0000, 16)),  # RFC 3927 link-local
)
IPV4_RE = re.compile(
    r"(?<![0-9.])(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![0-9.])"
)
PAIR_MIB_GIB_RE = re.compile(
    r"(?<!\d)(\d[\d,]*(?:\.\d+)?)\s*MiB[`*\s]*(?:=|\(|/|≈)\s*(?:[-+~`*\s]*)(\d+(?:\.\d+)?)\s*GiB",
    re.IGNORECASE,
)
REV_GIB_MIB_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*GiB[)`*\s]*(?:=|\(|/|≈)\s*(?:[-+~`*\s]*)(\d[\d,]*(?:\.\d+)?)\s*MiB",
    re.IGNORECASE,
)

# Split token literals dynamically so this verifier passes its own OPSEC scan.
OPSEC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_home_path",
        re.compile(r"(?:^|[\s'\"=(])/" + r"(?:ho" + r"me|Us" + r"ers)/[A-Za-z0-9._-]+"),
    ),
    ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE " + r"KEY-----")),
    (
        "secret_token",
        re.compile(
            r"\b(?:"
            + r"gh" + r"[pousr]_[A-Za-z0-9]{20,}"
            + r"|github_" + r"pat_[A-Za-z0-9_]{20,}"
            + r"|AK" + r"IA[0-9A-Z]{16}"
            + r")\b"
        ),
    ),
)

REQUIRED_CFF_FIELDS: tuple[str, ...] = (
    "cff-version",
    "title",
    "message",
    "authors",
    "repository-code",
)


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON object key: {key!r}")
        out[key] = val
    return out


def _assert_finite(obj: Any, loc: str) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} at {loc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_finite(item, f"{loc}[{idx}]")


def validate_strict_json_text(raw: str, label: str) -> Any:
    """Parse JSON strictly per RFC 8259 and reject duplicate keys or non-finite floats."""
    data = json.loads(
        raw,
        parse_constant=_reject_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )
    _assert_finite(data, label)
    return data


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sha256_pair(path: Path, expected_hex: str) -> str | None:
    if not path.is_file():
        return f"Missing file for SHA-256 verification: {path}"
    actual = sha256_file(path)
    if actual != expected_hex.lower():
        return f"SHA-256 mismatch for {path}: actual={actual} expected={expected_hex}"
    return None


def verify_sha256_manifest(root: Path, manifest_rel: str) -> tuple[int, list[str]]:
    manifest = root / manifest_rel
    if not manifest.is_file():
        return 0, [f"Missing SHA-256 manifest: {manifest_rel}"]
    checked = 0
    errors: list[str] = []
    for lineno, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) != 2:
            errors.append(f"{manifest_rel}:{lineno}: malformed manifest line")
            continue
        expected, target_rel = parts[0], parts[1].lstrip("*")
        err = verify_sha256_pair(root / target_rel, expected)
        checked += 1
        if err:
            errors.append(f"{manifest_rel}:{lineno}: {err}")
    return checked, errors


def check_binary_units_text(text: str, label: str) -> tuple[int, list[str]]:
    checked = 0
    errors: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in PAIR_MIB_GIB_RE.finditer(line):
            mib = float(m.group(1).replace(",", ""))
            gib = float(m.group(2))
            expected = mib / 1024.0
            checked += 1
            if abs(gib - expected) > 0.02:
                errors.append(
                    f"{label}:{lineno}: {mib:.2f} MiB paired with {gib:.3f} GiB "
                    f"(expected {expected:.3f} GiB binary)"
                )
        for m in REV_GIB_MIB_RE.finditer(line):
            gib = float(m.group(1))
            mib = float(m.group(2).replace(",", ""))
            expected = mib / 1024.0
            checked += 1
            if abs(gib - expected) > 0.02:
                errors.append(
                    f"{label}:{lineno}: {gib:.3f} GiB paired with {mib:.2f} MiB "
                    f"(expected {expected:.3f} GiB binary)"
                )
    return checked, errors


def _is_forbidden_ipv4(addr_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(addr_str)
    except ValueError:
        # Fail closed on malformed IPv4 candidates such as leading-zero octets.
        return True
    return any(addr in net for net in PRIVATE_IPV4_NETS)


def scan_opsec_text(text: str, label: str) -> list[str]:
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in IPV4_RE.finditer(line):
            ip = m.group(0)
            if _is_forbidden_ipv4(ip):
                findings.append(f"{label}:{lineno}: disallowed IPv4 {ip}")
        for rule_name, rx in OPSEC_RULES:
            if rx.search(line):
                findings.append(f"{label}:{lineno}: matched {rule_name}")
    return findings


def _iter_repo_files(root: Path) -> list[Path]:
    if (root / ".git").exists():
        proc = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "--cached",
                "--others",
                "--exclude-standard",
                "-z",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            entries = sorted({p for p in proc.stdout.decode("utf-8").split("\0") if p})
            return [root / rel for rel in entries]
    out: list[Path] = []
    for cur, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for name in sorted(files):
            out.append(Path(cur) / name)
    return out


def check_symlinks(root: Path) -> list[str]:
    findings: list[str] = []
    root_resolved = root.resolve()
    for cur, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
        for entry in sorted(dirs + files):
            p = Path(cur) / entry
            if not p.is_symlink():
                continue
            rel = p.relative_to(root).as_posix()
            target = os.readlink(p)
            if os.path.isabs(target):
                findings.append(f"{rel}: absolute symlink target {target!r}")
                continue
            try:
                resolved = p.resolve(strict=True)
            except OSError as exc:
                findings.append(f"{rel}: broken symlink ({exc})")
                continue
            if not resolved.is_relative_to(root_resolved):
                findings.append(f"{rel}: symlink escapes repository root")
    return findings


def check_yaml_and_cff(root: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    checked = 0
    try:
        import yaml
    except ImportError:
        return 0, ["PyYAML not installed; cannot run --check-yaml"]

    yaml_targets: list[Path] = []
    for sub in (".github/ISSUE_TEMPLATE", ".github/workflows"):
        d = root / sub
        if d.is_dir():
            yaml_targets.extend(sorted(d.glob("*.yml")))
            yaml_targets.extend(sorted(d.glob("*.yaml")))
    cff_path = root / "CITATION.cff"
    if cff_path.is_file():
        yaml_targets.append(cff_path)

    for path in yaml_targets:
        rel = path.relative_to(root).as_posix()
        checked += 1
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError) as exc:
            errors.append(f"{rel}: YAML parse error: {exc}")
            continue
        if rel == "CITATION.cff":
            if not isinstance(loaded, dict):
                errors.append("CITATION.cff: root must be a YAML mapping")
                continue
            for field in REQUIRED_CFF_FIELDS:
                if field not in loaded or not loaded[field]:
                    errors.append(f"CITATION.cff: missing required field {field!r}")
            cff_ver = loaded.get("cff-version")
            if str(cff_ver) != "1.2.0":
                errors.append(f"CITATION.cff: expected cff-version 1.2.0, got {cff_ver!r}")
    return checked, errors


def run_self_test() -> list[str]:
    """Positive and negative controls proving every verifier class fires."""
    errors: list[str] = []

    # 1. RFC 8259 NaN rejection
    try:
        validate_strict_json_text('{"x": NaN}', "self-test-nan")
        errors.append("RFC 8259 NaN positive control did not fire")
    except ValueError:
        pass

    # 2. Duplicate JSON key rejection
    try:
        validate_strict_json_text('{"a": 1, "a": 2}', "self-test-dup")
        errors.append("Duplicate JSON key positive control did not fire")
    except ValueError:
        pass

    # 3. Clean JSON negative control
    try:
        validate_strict_json_text('{"ok": true, "v": 1.5}', "self-test-clean")
    except ValueError as exc:
        errors.append(f"Clean JSON negative control failed: {exc}")

    # 4. SHA-256 mismatch detection + clean match
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sample = tmp / "sample.json"
        sample.write_text('{"v": 1}', encoding="utf-8")
        if verify_sha256_pair(sample, "0" * 64) is None:
            errors.append("SHA-256 mismatch positive control did not fire")
        if verify_sha256_pair(sample, sha256_file(sample)) is not None:
            errors.append("SHA-256 match negative control failed")

        # 5. Absolute symlink positive control
        bad_link = tmp / "abs_link"
        bad_link.symlink_to("/etc/hosts")
        if not check_symlinks(tmp):
            errors.append("Absolute symlink positive control did not fire")

    # 6. Binary unit mismatch positive controls (plain, backtick, bold) + clean controls
    for bad_unit in (
        "1024 MiB = 1.15 GiB",
        "`1024 MiB` (`1.15 GiB`)",
        "**1024 MiB** (**1.15 GiB**)",
    ):
        _, unit_errs = check_binary_units_text(bad_unit, "self-test-unit")
        if not unit_errs:
            errors.append(f"Binary unit mismatch positive control did not fire: {bad_unit!r}")
    for ok_unit in ("1024 MiB = 1.00 GiB", "`1024 MiB` (`1.00 GiB`)"):
        _, unit_ok = check_binary_units_text(ok_unit, "self-test-unit-ok")
        if unit_ok:
            errors.append(f"Binary unit negative control failed for {ok_unit!r}: {unit_ok}")

    # 7. OPSEC positive controls (synthesized dynamically)
    a, b, c, d = 10, 42, 0, 9
    bad_ip = f"{a}.{b}.{c}.{d}"
    if not scan_opsec_text(f"host={bad_ip}", "self-test-ip"):
        errors.append("OPSEC RFC 1918 IPv4 positive control did not fire")
    bad_octal_ip = f"{10}.{0}.{0}.0{1}"
    if not scan_opsec_text(f"host={bad_octal_ip}", "self-test-malformed-ip"):
        errors.append("OPSEC malformed leading-zero IPv4 positive control did not fire")
    bad_home = "/" + "ho" + "me/" + "demo" + "/work"
    if not scan_opsec_text(bad_home, "self-test-home"):
        errors.append("OPSEC private home path positive control did not fire")
    bad_tok = "gh" + "p_" + ("A1b2C3d4" * 4)
    if not scan_opsec_text(bad_tok, "self-test-tok"):
        errors.append("OPSEC token prefix positive control did not fire")
    if scan_opsec_text("RFC 5737 198.51.100.1 and 192.0.2.2", "self-test-clean-ip"):
        errors.append("OPSEC RFC 5737 negative control failed")

    return errors


def _iter_doc_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for rel in DOC_CHECK_PATHS:
        target = root / rel
        if target.is_file() and target.suffix.lower() == ".md":
            found.append(target)
        elif target.is_dir():
            found.extend(sorted(target.rglob("*.md")))
    return sorted(set(found))


def verify_repo(root: Path, check_yaml: bool) -> dict[str, Any]:
    errors: list[str] = []
    json_checked = 0
    sha_checked = 0
    unit_pairs_checked = 0
    yaml_checked = 0
    opsec_files_checked = 0

    # 1. Strict RFC 8259 JSON receipt checks
    for rel_dir in RECEIPT_DIRS:
        d = root / rel_dir
        if not d.is_dir():
            continue
        for path in sorted(d.glob("*.json")):
            json_checked += 1
            rel = path.relative_to(root).as_posix()
            try:
                validate_strict_json_text(path.read_text(encoding="utf-8"), rel)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"json:{rel}: {exc}")

    # 2. SHA-256 integrity (pinned + manifest files)
    for rel, digest in PINNED_SHA256:
        sha_checked += 1
        err = verify_sha256_pair(root / rel, digest)
        if err:
            errors.append(f"sha256:{err}")
    for manifest_rel in MANIFEST_FILES:
        count, m_errs = verify_sha256_manifest(root, manifest_rel)
        sha_checked += count
        errors.extend(f"manifest:{e}" for e in m_errs)

    # 3. Binary unit checks across markdown docs
    for md in _iter_doc_files(root):
        rel = md.relative_to(root).as_posix()
        pairs, u_errs = check_binary_units_text(md.read_text(encoding="utf-8"), rel)
        unit_pairs_checked += pairs
        errors.extend(f"units:{e}" for e in u_errs)

    # 4. Symlink check, built-in OPSEC scan (always executed), and repo OPSEC gate delegation
    errors.extend(f"symlink:{e}" for e in check_symlinks(root))
    for p in _iter_repo_files(root):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel in SKIP_BUILTIN_OPSEC_FILES:
            continue
        raw = p.read_bytes()
        if b"\0" in raw:
            continue
        opsec_files_checked += 1
        decoded = raw.decode("utf-8", errors="replace")
        errors.extend(f"opsec:{e}" for e in scan_opsec_text(decoded, rel))
    if OPSEC_SCRIPT:
        script_path = root / OPSEC_SCRIPT
        if script_path.is_file():
            proc = subprocess.run(
                [sys.executable, str(script_path), *OPSEC_ARGS],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            opsec_files_checked += 1
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout).strip()
                errors.append(f"opsec_gate:{msg}")
        else:
            errors.append(f"opsec_gate: configured script missing: {OPSEC_SCRIPT}")

    # 5. Optional YAML / CFF validation
    if check_yaml:
        yaml_checked, y_errs = check_yaml_and_cff(root)
        errors.extend(f"yaml:{e}" for e in y_errs)

    return {
        "status": "PASS" if not errors else "FAIL",
        "json_receipts_checked": json_checked,
        "sha256_entries_checked": sha_checked,
        "binary_unit_pairs_checked": unit_pairs_checked,
        "opsec_checks_executed": opsec_files_checked,
        "yaml_files_checked": yaml_checked,
        "error_count": len(errors),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify benchmark receipts, units, YAML, and OPSEC."
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run positive and negative controls."
    )
    parser.add_argument(
        "--check-yaml",
        action="store_true",
        help="Validate YAML issue forms, workflows, and CITATION.cff.",
    )
    parser.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    args = parser.parse_args(argv)

    if args.self_test:
        st_errors = run_self_test()
        if st_errors:
            for e in st_errors:
                print(f"SELF-TEST FAIL: {e}", file=sys.stderr)
            return 1
        print(
            "SELF-TEST PASS "
            "(RFC 8259, dup-key, SHA-256, symlink, binary-unit, OPSEC controls fired)"
        )
        return 0

    result = verify_repo(REPO_ROOT, check_yaml=(args.check_yaml or CHECK_YAML_DEFAULT))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(
            f"VERIFY-{result['status']}: "
            f"json={result['json_receipts_checked']} "
            f"sha256={result['sha256_entries_checked']} "
            f"unit_pairs={result['binary_unit_pairs_checked']} "
            f"opsec={result['opsec_checks_executed']} "
            f"yaml={result['yaml_files_checked']} "
            f"errors={result['error_count']}"
        )
        for err in result["errors"]:
            print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if result["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
