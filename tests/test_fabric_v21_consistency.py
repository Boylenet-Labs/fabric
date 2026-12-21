# SPDX-License-Identifier: Apache-2.0
"""Consistency, integrity, statistics, SVG, and OPSEC tests for Fabric V2.1."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest

_THIS_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(os.environ.get("FABRIC_V21_REPO_ROOT", str(_THIS_ROOT)))
_RECEIPTS_DIR = Path(os.environ.get("FABRIC_V21_RECEIPTS_DIR", str(_REPO_ROOT / "live_receipts")))
_SCRIPTS_DIR = Path(os.environ.get("FABRIC_V21_SCRIPTS_DIR", str(_THIS_ROOT / "scripts")))
_LIB_DIR = Path(os.environ.get("FABRIC_V21_LIB_DIR", str(_SCRIPTS_DIR)))
_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "v21_mock_receipts"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_RENDER = _load_module("render_fabric_v21_report", _SCRIPTS_DIR / "render_fabric_v21_report.py")
_OPSEC = _load_module("opsec_hygiene_check", _REPO_ROOT / "scripts" / "opsec_hygiene_check.py")


def _all_v21_receipts_present() -> bool:
    return all(
        (_RECEIPTS_DIR / _RENDER.RECEIPT_FILENAMES[k]).is_file()
        for k in ("quality", "stage1", "stage2", "sustained")
    )


def test_pr1_branding_verbatim_intact() -> None:
    readme_text = (_REPO_ROOT / "README.md").read_text(encoding="utf-8")
    _RENDER.verify_pr1_branding(readme_text)
    with pytest.raises(ValueError, match="PR #1 branding"):
        _RENDER.verify_pr1_branding("# Wrong Title\n\n*Wrong tagline.*\n")


def test_legacy_85e289d1_receipts_sha256_untouched() -> None:
    verified = _RENDER.verify_legacy_receipts([_RECEIPTS_DIR, _REPO_ROOT / "live_receipts"])
    assert set(verified.keys()) == {"dual_t4_gpu_codec_ab.json", "dual_t4_live_matrix.json"}


def test_binary_gib_conversion_exact() -> None:
    assert _RENDER.mib_to_gib(1024.0) == 1.0
    assert _RENDER.mib_to_gib(11264.0) == 11.0
    assert _RENDER.mib_to_gib(256.0) == 0.25
    assert _RENDER.bytes_to_mib(_RENDER.MAX_FRAME_BYTES_CAP) == 256.0
    assert _RENDER.bytes_to_gib(_RENDER.MAX_FRAME_BYTES_CAP) == 0.25
    assert _RENDER.mib_to_gib(1024.0) != 1024.0 / 1000.0


def test_strict_json_rejects_nan_infinity_and_duplicate_keys(tmp_path: Path) -> None:
    p_nan = tmp_path / "nan.json"
    p_nan.write_text('{"x": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-RFC-8259"):
        _RENDER.load_strict_json(p_nan)

    p_inf = tmp_path / "inf.json"
    p_inf.write_text('{"x": Infinity}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-RFC-8259"):
        _RENDER.load_strict_json(p_inf)

    p_dup = tmp_path / "dup.json"
    p_dup.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        _RENDER.load_strict_json(p_dup)


def test_four_state_verdict_distinguishes_inconclusive_vs_regression() -> None:
    assert (
        _RENDER.independent_classify_four_state(
            p_holm=0.01,
            ci_95_mean=[2.0, 5.0],
            mean_delta=3.5,
            baseline_mean=10.0,
            higher_is_better=True,
            practical_threshold_pct=3.0,
        )
        == "WIN_STAT_AND_PRACTICAL"
    )
    assert (
        _RENDER.independent_classify_four_state(
            p_holm=0.01,
            ci_95_mean=[0.1, 0.25],
            mean_delta=0.18,
            baseline_mean=10.0,
            higher_is_better=True,
            practical_threshold_pct=3.0,
        )
        == "WIN_STAT_MARGINAL"
    )
    assert (
        _RENDER.independent_classify_four_state(
            p_holm=0.40,
            ci_95_mean=[-1.0, 2.0],
            mean_delta=0.5,
            baseline_mean=10.0,
            higher_is_better=True,
            practical_threshold_pct=3.0,
        )
        == "INCONCLUSIVE"
    )
    assert (
        _RENDER.independent_classify_four_state(
            p_holm=0.02,
            ci_95_mean=[-5.0, -1.5],
            mean_delta=-3.2,
            baseline_mean=10.0,
            higher_is_better=True,
            practical_threshold_pct=3.0,
        )
        == "REGRESSION_CONFIRMED"
    )


def test_holm_bonferroni_and_zero_pooling_positive_controls() -> None:
    adj = _RENDER.independent_holm_bonferroni([0.04, 0.01, 0.03])
    assert adj == [0.06, 0.03, 0.06]

    with pytest.raises(ValueError, match="max_frame_bytes"):
        _RENDER.verify_max_frame_caps({"stage1": {"max_frame_bytes": 268_435_457}})

    if _FIXTURES_DIR.is_dir():
        s1 = _RENDER.load_strict_json(_FIXTURES_DIR / "fabric_v21_stage1_crossover.json")
        s2 = _RENDER.load_strict_json(_FIXTURES_DIR / "fabric_v21_stage2_ci10.json")
        sep = _RENDER.verify_stage_separation(s1, s2, expected_n_pairs=10)
        assert sep["zero_pooling_verified"] is True
        assert sep["overlapping_trial_signatures"] == 0

        # Positive control: injecting a Stage 1 OK trial into Stage 2 must fail loudly.
        s2_tampered = json.loads(json.dumps(s2))
        s1_ok = next(r for r in s1["raw_context_trials"] if r.get("status") == "ok")
        first_op = next(iter(s2_tampered["operating_points"].values()))
        first_op["pairs"][0]["trials"]["single_b"] = dict(s1_ok)
        with pytest.raises(ValueError, match="pooling detected"):
            _RENDER.verify_stage_separation(s1, s2_tampered, expected_n_pairs=10)

        # Positive control: tampering Holm p-value must fail loudly.
        s2_bad_holm = json.loads(json.dumps(s2))
        s2_bad_holm["comparisons"][0]["stats"]["wilcoxon_p_holm"] = 0.9999
        with pytest.raises(ValueError, match="Holm-Bonferroni mismatch"):
            _RENDER.verify_stage2_statistics(s2_bad_holm)

        # Positive control: tampering Stage 1 purpose must fail loudly.
        s1_bad = dict(s1, purpose="pooled_with_stage2")
        with pytest.raises(ValueError, match="Stage 1 purpose mismatch"):
            _RENDER.verify_stage_separation(s1_bad, s2, expected_n_pairs=10)


def test_svg_validator_and_deconflict_positive_control() -> None:
    overlapping_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="320" height="180" '
        'viewBox="0 0 320 180">'
        '<rect x="0" y="0" width="320" height="180" fill="#0f172a"/>'
        '<text x="100" y="100" font-size="12" text-anchor="middle">ALPHA_LABEL</text>'
        '<text x="108" y="100" font-size="12" text-anchor="middle">BETA_LABEL</text>'
        "</svg>\n"
    )
    raw = _RENDER.audit_svg_xml(overlapping_svg)
    assert raw["valid_xml"] is True
    assert len(raw["overlaps"]) == 1

    fixed_svg, audit = _RENDER.deconflict_svg_labels(overlapping_svg)
    assert audit["post"]["valid_xml"] is True
    assert len(audit["post"]["overlaps"]) == 0
    assert len(audit["post"]["out_of_bounds"]) == 0
    assert "ALPHA_LABEL" in fixed_svg and "BETA_LABEL" in fixed_svg


def test_opsec_scanner_positive_control_and_clean_tree(tmp_path: Path) -> None:
    # Rule 7 positive control: build synthetic leaks dynamically so this test file stays clean.
    dirty_file = tmp_path / "synthetic_leak.txt"
    dirty_file.write_text(
        "\n".join(
            [
                f"ip = 10.{0}.42.9",
                "path = " + "/" + "home" + "/alice/secret",
                "tok = " + "gh" + "p_" + "A" * 24,
                "host = devbox." + "local",
                "mail = owner@" + "gmail" + ".com",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    pos_findings = _OPSEC.scan_tree(tmp_path)
    joined = "\n".join(pos_findings)
    assert "disallowed IPv4" in joined
    assert "host-home-path" in joined
    assert "token-prefix" in joined
    assert "internal-local-domain" in joined
    assert "personal-email-domain" in joined

    assert _OPSEC.scan_tree(_REPO_ROOT) == []
    assert _OPSEC.scan_tree(_THIS_ROOT) == []


@pytest.mark.skipif(not _all_v21_receipts_present(), reason="waiting for all 4 V2.1 receipts")
def test_receipts_dir_end_to_end_and_render_smoke(tmp_path: Path) -> None:
    receipts = _RENDER.load_receipts(_RECEIPTS_DIR)
    caps = _RENDER.verify_max_frame_caps(receipts)
    assert all(0 < v <= _RENDER.MAX_FRAME_BYTES_CAP for v in caps.values())

    sep = _RENDER.verify_stage_separation(
        receipts["stage1"], receipts["stage2"], expected_n_pairs=10
    )
    assert sep["zero_pooling_verified"] is True

    stats = _RENDER.verify_stage2_statistics(receipts["stage2"])
    assert stats["all_verified"] is True

    # Ensure every receipt is clean for OPSEC.
    opsec_hits = _OPSEC.scan_tree(_RECEIPTS_DIR)
    assert opsec_hits == [], f"OPSEC findings in receipts: {opsec_hits}"

    out_readme = tmp_path / "README.md"
    out_pr = tmp_path / "pr2.md"
    out_map = tmp_path / "op_map.md"
    out_charts = tmp_path / "charts"
    out_audit = tmp_path / "svg_audit.json"
    rc = _RENDER.main(
        [
            "--receipts-dir",
            str(_RECEIPTS_DIR),
            "--repo-root",
            str(_REPO_ROOT),
            "--lib-dir",
            str(_LIB_DIR),
            "--readme-out",
            str(out_readme),
            "--pr-body-out",
            str(out_pr),
            "--op-map-out",
            str(out_map),
            "--charts-dir",
            str(out_charts),
            "--svg-audit-out",
            str(out_audit),
            "--png-mode",
            "auto",
        ]
    )
    assert rc == 0

    readme_txt = out_readme.read_text(encoding="utf-8")
    _RENDER.verify_pr1_branding(readme_txt)
    assert "synthetic transport & deterministic wire-parity validation" in readme_txt
    assert "exploratory observation only" in readme_txt.lower()

    pr_txt = out_pr.read_text(encoding="utf-8")
    assert re.search(r"\b(?:TBD|TODO|XXX)\b|<fill>", pr_txt) is None
    assert "exploratory observation only" in pr_txt.lower()
    assert _OPSEC.scan_tree(tmp_path) == []

    audit = json.loads(out_audit.read_text(encoding="utf-8"))
    assert audit["all_valid_xml"] is True
    assert audit["post_total_overlaps"] == 0
    assert audit["post_total_oob"] == 0
