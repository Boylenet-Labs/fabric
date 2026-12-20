# SPDX-License-Identifier: Apache-2.0
"""OPSEC hygiene test ensuring zero private IPs, host paths, or secret literals."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SCANNER_PATH = _ROOT / "scripts" / "opsec_hygiene_check.py"


def _load_scanner():
    spec = importlib.util.spec_from_file_location("opsec_hygiene_check", _SCANNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_repository_is_opsec_clean() -> None:
    scanner = _load_scanner()
    findings = scanner.scan_tree(_ROOT)
    assert findings == [], f"OPSEC findings: {findings}"
