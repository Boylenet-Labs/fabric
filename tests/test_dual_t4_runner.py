# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the 7-arm live dual-T4 Fabric benchmark runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_live_dual_t4_fabric_bench.py"


def _load_runner() -> Any:
    spec = importlib.util.spec_from_file_location("run_live_dual_t4_fabric_bench", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dry_run_seven_arm_matrix_and_256_mib_chunk_plan(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = _load_runner()
    out_file = tmp_path / "dry_run.json"
    rc = runner.main(["--dry-run", "--json-out", str(out_file)])
    assert rc == 0
    _ = capsys.readouterr()

    data = json.loads(out_file.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert data["mode"] == "dry_run"
    assert data["gpu_touched"] is False
    assert data["max_frame_bytes"] == 256 * 1024 * 1024
    assert data["roce_zero_silent_fallback"] is True

    arm_ids = [a["arm_id"] for a in data["arms"]]
    assert arm_ids == [
        "arm1a_single_node_a",
        "arm1b_single_node_b",
        "arm2_dual_independent",
        "arm3_disagg_tcp_fp16",
        "arm3b_disagg_tcp_k8v4",
        "arm3c_disagg_tcp_k4v4_l01",
        "arm3d_ctrl_reversed_tcp",
        "arm4_disagg_roce_fp16",
        "arm5_disagg_roce_k8v4",
        "arm6_disagg_roce_k4v4_l01",
        "arm7_ctrl_reversed_roce",
    ]
    assert data["chunk_plans"]["fp16_s2048"]["chunk_count"] == 1
    assert data["chunk_plans"]["fp16_s4096"]["chunk_count"] == 2
    assert [c["layer_count"] for c in data["chunk_plans"]["fp16_s4096"]["chunks"]] == [14, 14]
    assert data["chunk_plans"]["k8v4_s4096"]["chunk_count"] == 1
    assert data["chunk_plans"]["k4v4_l01_s4096"]["chunk_count"] == 1


def _reject_const(val: str) -> None:
    raise AssertionError(f"non-RFC-8259 JSON constant emitted: {val}")


def test_runner_refuses_max_frame_bytes_above_256_mib() -> None:
    runner = _load_runner()
    with pytest.raises(SystemExit, match="must never be raised"):
        runner.main(["--dry-run", "--max-frame-bytes", str(256 * 1024 * 1024 + 1)])


def test_mock_cpu_end_to_end_chunked_tcp_and_roce_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = _load_runner()
    out_file = tmp_path / "mock.json"
    rc = runner.main(["--mock-cpu", "--json-out", str(out_file)])
    assert rc == 0
    _ = capsys.readouterr()

    data = json.loads(out_file.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert data["mode"] == "mock_cpu"
    assert data["gpu_touched"] is False
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in data["results"]:
        by_arm.setdefault(row["arm_id"], []).append(row)

    # Disaggregated TCP S=128 forces 2 chunks under mock_cap=256 KiB and matches baseline exactly.
    tcp_rows = by_arm["arm3_disagg_tcp_fp16"]
    assert any(r["chunk_count"] == 2 for r in tcp_rows)
    assert all(r["status"] == "ok" for r in tcp_rows)
    assert all(r["crc32c_ok"] is True for r in tcp_rows)
    assert all(r["greedy_match_exact"] is True for r in tcp_rows)
    assert all(r["thermal"]["pure"] is True for r in tcp_rows)

    # Arms 4-7 MUST fail closed (never silently fall back to TCP).
    for roce_arm in (
        "arm4_disagg_roce_fp16",
        "arm5_disagg_roce_k8v4",
        "arm6_disagg_roce_k4v4_l01",
        "arm7_ctrl_reversed_roce",
    ):
        assert all(r["status"] == "BLOCKED_TOPOLOGY_AND_STUB" for r in by_arm[roce_arm])

    # TCP codec matrix + reversed control arms all succeed with exact CRC32C.
    for tcp_arm in (
        "arm3b_disagg_tcp_k8v4",
        "arm3c_disagg_tcp_k4v4_l01",
        "arm3d_ctrl_reversed_tcp",
    ):
        assert all(r["status"] == "ok" for r in by_arm[tcp_arm])
        assert all(r["crc32c_ok"] is True for r in by_arm[tcp_arm])

    # Arm 2 reports combined dual-independent throughput and energy.
    dual_rows = by_arm["arm2_dual_independent"]
    assert all(r["combined_end_to_end_tok_s"] > 0.0 for r in dual_rows)
    assert all(r["combined_joules_per_token"] >= 0.0 for r in dual_rows)


def test_thermal_guard_cool_p8_reject_retry_and_strict_json() -> None:
    runner = _load_runner()

    # Parser catches SwThermalSlowdown via hex mask (0x20) and 5th explicit column.
    clean = runner.parse_gpu_telemetry_line("65, P8, 0x0000000000000000, 28.5, Not Active")
    assert clean.sw_thermal_slowdown is False
    assert clean.pstate == "P8"
    hot_sw = runner.parse_gpu_telemetry_line("79, P0, 0x0000000000000020, 69.0")
    assert hot_sw.sw_thermal_slowdown is True
    hot_col5 = runner.parse_gpu_telemetry_line("75, P0, 0x0, 65.0, Active")
    assert hot_col5.sw_thermal_slowdown is True

    # cool_p8 polls until <= 68C and P8.
    seq = iter(
        [
            runner.GpuTelemetrySample(0.0, 74.0, "P0", 0, False, 40.0),
            runner.GpuTelemetrySample(1.0, 69.0, "P8", 0, False, 20.0),
            runner.GpuTelemetrySample(2.0, 67.5, "P8", 0, False, 15.0),
        ]
    )
    info = runner.cool_p8(
        target_c=68.0,
        sample_fn=lambda: next(seq),
        sleep_fn=lambda _s: None,
    )
    assert info["pre_trial_temp_c"] == 67.5
    assert info["cool_polls"] == 3

    # Rejects attempt 1 (SwThermalSlowdown), attempt 2 (temp >= 82C), accepts attempt 3.
    attempt_idx = {"n": 0}
    sample_bank = [
        # Attempt 1: cool -> SwThermalSlowdown during trial
        runner.GpuTelemetrySample(0.0, 60.0, "P8", 0, False, 15.0),
        runner.GpuTelemetrySample(0.1, 78.0, "P0", 0x20, True, 68.0),
        runner.GpuTelemetrySample(0.2, 78.0, "P0", 0x20, True, 68.0),
        # Attempt 2: cool -> >= 82C during trial
        runner.GpuTelemetrySample(1.0, 62.0, "P8", 0, False, 15.0),
        runner.GpuTelemetrySample(1.1, 82.0, "P0", 0, False, 70.0),
        runner.GpuTelemetrySample(1.2, 82.5, "P0", 0, False, 70.0),
        # Attempt 3: cool -> clean
        runner.GpuTelemetrySample(2.0, 63.0, "P8", 0, False, 15.0),
        runner.GpuTelemetrySample(2.1, 72.0, "P0", 0, False, 60.0),
        runner.GpuTelemetrySample(2.2, 73.0, "P0", 0, False, 62.0),
    ]
    cursor = {"i": 0}

    def _next_sample() -> Any:
        s = sample_bank[min(cursor["i"], len(sample_bank) - 1)]
        cursor["i"] += 1
        return s

    def _trial() -> dict[str, Any]:
        attempt_idx["n"] += 1
        return {"tokens_generated": [1, 2, 3, 4]}

    res = runner.run_with_thermal_guard(
        _trial,
        target_c=68.0,
        reject_temp_c=82.0,
        max_retries=2,
        poll_s=0.01,
        cool_poll_s=0.01,
        sample_fn=_next_sample,
        sleep_fn=lambda _s: None,
    )
    assert res["status"] == "ok"
    assert res["thermal"]["attempt"] == 3
    assert len(res["thermal"]["rejected_attempts"]) == 2
    assert res["thermal"]["rejected_attempts"][0]["sw_thermal_slowdown"] is True
    assert "max_temp_c" in res["thermal"]["rejected_attempts"][1]["reject_reason"]

    # Strict RFC 8259 JSON rejects NaN / Infinity.
    with pytest.raises(ValueError, match="non-finite"):
        runner.dump_strict_json({"bad": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        runner.dump_strict_json({"bad": float("inf")})
