# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Fabric V2.1 NL prompts, quality/diversity scorers, Holm stats, and SVGs."""

from __future__ import annotations

import argparse
import io
import json
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import run_fabric_v21_crossover as crossover  # noqa: E402
from fabric_v21_lib import (  # noqa: E402
    NEEDLE_CHECKSUM,
    NEEDLE_KEY,
    NEEDLE_VAULT,
    REASONING_EXPECTED_ANSWER,
    apply_holm_bonferroni_to_comparisons,
    build_exact_retrieval_prompt,
    build_exact_summarization_prompt,
    build_five_workloads,
    build_nonrepeating_prose,
    classify_four_state,
    compare_paired_samples,
    compare_token_sequences,
    compute_diversity_metrics,
    holm_bonferroni,
    paired_bootstrap_ci,
    parse_throttle_mask_flags,
    render_quality_svg,
    render_stage1_crossover_svg,
    render_stage2_ci_svg,
    render_sustained_load_svg,
    score_fact_recall,
    score_needle_retrieval,
    score_reasoning_answer,
    summary_stats,
    wilcoxon_signed_rank_two_sided,
)


class _DummyTokenizer:
    """Minimal word-level deterministic tokenizer supporting Qwen3 chat-template signature."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert not tokenize
        parts = [f"<|{m['role']}|>{m['content']}<|end|>" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>" + ("<think></think>" if not enable_thinking else ""))
        return "\n".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return [abs(hash(tok)) % 50000 for tok in text.split()]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = True) -> str:
        _ = skip_special_tokens
        return " ".join(f"w{i}" for i in ids)


def test_five_workloads_and_nonrepeating_prose() -> None:
    workloads = build_five_workloads()
    assert [w.workload_id for w in workloads] == [
        "chat",
        "coding",
        "reasoning",
        "summarization",
        "retrieval",
    ]
    paras = build_nonrepeating_prose(120)
    assert len(paras) == 120
    assert len(set(paras)) == 120
    # Verify high word diversity across concatenated paragraphs.
    words = " ".join(paras).lower().split()
    assert len(set(words)) > 200


def test_exact_retrieval_and_summarization_token_fitting() -> None:
    tok = _DummyTokenizer()
    msgs, ids = build_exact_retrieval_prompt(tok, 512, needle_depth=0.5)
    assert len(ids) == 512
    assert NEEDLE_KEY in msgs[1]["content"]
    assert NEEDLE_VAULT in msgs[1]["content"]
    assert NEEDLE_CHECKSUM in msgs[1]["content"]

    s_msgs, s_ids = build_exact_summarization_prompt(tok, 512)
    assert len(s_ids) == 512
    assert "Helio-Switch" in s_msgs[1]["content"]
    assert "0.37%" in s_msgs[1]["content"]


def test_diversity_and_degeneration_detector() -> None:
    # Synthetic 3-unique-token loop like legacy receipt [198, 220, 195, ...]
    loop_toks = [198, 220] + [195, 198] * 31
    d_loop = compute_diversity_metrics(loop_toks)
    assert d_loop["unique_tokens"] == 3
    assert d_loop["has_195_198_loop"] is True
    assert d_loop["is_loop_degenerate"] is True

    # Diverse natural sequence
    diverse_toks = list(range(1000, 1256))
    d_ok = compute_diversity_metrics(diverse_toks)
    assert d_ok["unique_token_ratio"] == 1.0
    assert d_ok["distinct_2"] == 1.0
    assert d_ok["has_195_198_loop"] is False
    assert d_ok["is_loop_degenerate"] is False


def test_compare_tokens_and_task_scorers() -> None:
    ref = list(range(512))
    cand = list(range(512))
    cand[100] = 9999
    cmp_res = compare_token_sequences(cand, ref, horizons=(128, 256, 512))
    assert cmp_res["first_divergence_index"] == 100
    assert cmp_res["horizons"]["128"]["matched"] == 127
    assert cmp_res["horizons"]["128"]["exact"] is False

    r_ok = score_reasoning_answer(f"Steps complete.\nFINAL_ANSWER: {REASONING_EXPECTED_ANSWER}")
    assert r_ok["task_accuracy"] == 1.0
    r_bad = score_reasoning_answer("FINAL_ANSWER: 999")
    assert r_bad["task_accuracy"] == 0.0

    f_res = score_fact_recall(
        "Helio-Switch build v4.12.9 reviewed by Takahashi saw 0.37% drops across 14 racks "
        "due to watchdog timer and CRC retries; recovered in 43 minutes under 256 MiB cap."
    )
    assert f_res["fact_recall"] == 1.0

    n_res = score_needle_retrieval(
        f"Token is {NEEDLE_KEY} inside {NEEDLE_VAULT} tag {NEEDLE_CHECKSUM}."
    )
    assert n_res["task_accuracy"] == 1.0
    assert n_res["all_fields_recall"] == 1.0


def test_exact_wilcoxon_bootstrap_holm_and_four_state() -> None:
    # For n=10 strictly positive deltas: two-sided exact Wilcoxon p = 2 / 2^10 = 1/512
    pos = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    w_pos = wilcoxon_signed_rank_two_sided(pos)
    assert w_pos["exact"] == 1.0
    assert abs(w_pos["p_value"] - (2.0 / 1024.0)) < 1e-7

    # Zero-centered symmetric differences -> p = 1.0
    sym = [-1.0, 1.0, -2.0, 2.0, -3.0, 3.0]
    assert wilcoxon_signed_rank_two_sided(sym)["p_value"] == 1.0

    lo, hi = paired_bootstrap_ci(pos, statistic="mean", n_boot=5000, seed=42)
    assert lo > 0.0 and hi > lo

    # Holm-Bonferroni monotonicity & exact step-down multipliers
    adj = holm_bonferroni([0.002, 0.02, 0.04, 0.5])
    assert adj == [0.008, 0.06, 0.08, 0.5]

    # 4-state classifications
    win_p = classify_four_state(
        p_holm=0.01,
        ci_95_mean=[0.5, 1.2],
        mean_delta=0.8,
        baseline_mean=10.0,
        higher_is_better=True,
        practical_threshold_pct=3.0,
    )
    assert win_p["verdict"] == "WIN_STAT_AND_PRACTICAL"

    win_m = classify_four_state(
        p_holm=0.01,
        ci_95_mean=[0.05, 0.15],
        mean_delta=0.1,
        baseline_mean=10.0,
        higher_is_better=True,
        practical_threshold_pct=3.0,
    )
    assert win_m["verdict"] == "WIN_STAT_MARGINAL"

    inc = classify_four_state(
        p_holm=0.08,
        ci_95_mean=[-0.2, 0.9],
        mean_delta=0.3,
        baseline_mean=10.0,
        higher_is_better=True,
        practical_threshold_pct=3.0,
    )
    assert inc["verdict"] == "INCONCLUSIVE"

    reg = classify_four_state(
        p_holm=0.01,
        ci_95_mean=[-1.5, -0.5],
        mean_delta=-1.0,
        baseline_mean=10.0,
        higher_is_better=True,
        practical_threshold_pct=3.0,
    )
    assert reg["verdict"] == "REGRESSION_CONFIRMED"

    # End-to-end compare_paired_samples + apply_holm_bonferroni
    st1 = compare_paired_samples([12.0] * 10, [10.0] * 10, higher_is_better=True, n_boot=500)
    st2 = compare_paired_samples([10.05, 9.95] * 5, [10.0] * 10, higher_is_better=True, n_boot=500)
    comps = [
        {
            "comparison_id": "c1",
            "label": "Big win",
            "metric": "tok_s",
            "practical_threshold_pct": 3.0,
            "stats": st1,
        },
        {
            "comparison_id": "c2",
            "label": "Noise",
            "metric": "tok_s",
            "practical_threshold_pct": 3.0,
            "stats": st2,
        },
    ]
    apply_holm_bonferroni_to_comparisons(comps)
    assert comps[0]["stats"]["verdict"] == "WIN_STAT_AND_PRACTICAL"
    assert comps[1]["stats"]["verdict"] == "INCONCLUSIVE"

    ss = summary_stats([1.0, 2.0, 3.0, 4.0])
    assert ss["median"] == 2.5 and ss["iqr"] == 1.5


def test_throttle_mask_bits_and_svg_renderers() -> None:
    assert parse_throttle_mask_flags(0x0)["any_thermal_throttle"] is False
    assert parse_throttle_mask_flags(0x20)["sw_thermal_slowdown"] is True
    assert parse_throttle_mask_flags(0x40)["hw_thermal_slowdown"] is True
    assert parse_throttle_mask_flags(0x80)["hw_power_brake_slowdown"] is True
    assert parse_throttle_mask_flags(0x04)["any_thermal_throttle"] is False

    q_svg = render_quality_svg(
        {
            "ppl_sweep": [
                {"status": "ok", "seq_len": 512, "encoding": "k8v4", "delta_ppl_pct": 0.1},
                {"status": "ok", "seq_len": 512, "encoding": "k4v4_l01", "delta_ppl_pct": 1.2},
            ],
            "workloads": [
                {
                    "workload_id": "retrieval",
                    "seq_len": 512,
                    "encoding": "fp16",
                    "status": "ok",
                    "task_accuracy": 1.0,
                },
                {
                    "workload_id": "retrieval",
                    "seq_len": 16384,
                    "encoding": "fp16",
                    "status": "SKIPPED_VRAM_SPILL",
                },
            ],
        }
    )
    assert "<svg" in q_svg and "OOM" in q_svg

    s1_svg = render_stage1_crossover_svg(
        {
            "context_sweep": [
                {"status": "ok", "seq_len": 512, "arm_id": "single_b", "median_e2e_tok_s": 18.0},
                {"status": "ok", "seq_len": 2048, "arm_id": "single_b", "median_e2e_tok_s": 14.0},
            ],
            "concurrency_sweep": [
                {
                    "status": "ok",
                    "seq_len": 2048,
                    "concurrency": 4,
                    "arm_id": "dual_indep_work_conserving",
                    "median_system_tok_s": 40.0,
                },
            ],
        }
    )
    assert "<svg" in s1_svg and "Work-Cons" in s1_svg

    st = compare_paired_samples([12.0] * 10, [10.0] * 10, higher_is_better=True, n_boot=200)
    s2_svg = render_stage2_ci_svg(
        {"comparisons": [{"comparison_id": "x", "label": "Test", "metric": "tok_s", "stats": st}]}
    )
    assert "<svg" in s2_svg and "WIN_STAT_AND_PRACTICAL" in s2_svg

    sus_svg = render_sustained_load_svg(
        {
            "arms": [
                {
                    "arm_id": "dual_indep_work_conserving",
                    "arm_label": "WC",
                    "minute_buckets": [
                        {
                            "minute": 1,
                            "tok_s": 30.0,
                            "node_b_max_temp_c": 71.0,
                            "node_a_mean_sm_mhz": 1590.0,
                            "node_b_mean_sm_mhz": 1590.0,
                        },
                        {
                            "minute": 2,
                            "tok_s": 29.5,
                            "node_b_max_temp_c": 75.0,
                            "node_a_mean_sm_mhz": 1560.0,
                            "node_b_mean_sm_mhz": 1545.0,
                        },
                    ],
                }
            ]
        }
    )
    assert "<svg" in sus_svg and json.dumps("WC")


def _mk_sample(
    ts: float = 10.0,
    temp_c: float = 65.0,
    power_w: float = 50.0,
    sm_mhz: float = 1500.0,
    pstate: str = "P0",
) -> crossover.GpuSampleV21:
    return crossover.GpuSampleV21(
        timestamp_s=ts,
        wall_s=1000.0 + ts,
        temp_c=temp_c,
        pstate=pstate,
        sm_mhz=sm_mhz,
        throttle_mask=0,
        sw_thermal_slowdown=False,
        hw_thermal_slowdown=False,
        hw_power_brake_slowdown=False,
        power_w=power_w,
    )


def test_query_nvidia_smi_and_parse_hex_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Positive control: valid CSV sample succeeds.
    def _ok_run(*_a: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="62, P8, 300, 0x0000000000000000, Not Active, 14.5\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _ok_run)
    sample = crossover.query_nvidia_smi_v21()
    assert sample.temp_c == 62.0 and sample.power_w == 14.5 and sample.sm_mhz == 300.0

    # Negative controls: unknown/empty/non-finite/implausible values fail closed.
    bad_outputs = [
        "62, P8, N/A, 0x0, Not Active, 14.5\n",
        "62, P8, 300, unknown, Not Active, 14.5\n",
        "62, P8, 300, 0x0, Not Active, [N/A]\n",
        "0, P8, 300, 0x0, Not Active, 14.5\n",
        "62, P8, 300, 0x0, Not Active, -1.0\n",
        "nan, P8, 300, 0x0, Not Active, 14.5\n",
    ]
    for bad in bad_outputs:

        def _bad_run(*_a: Any, _out: str = bad, **_kw: Any) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["nvidia-smi"], returncode=0, stdout=_out, stderr=""
            )

        monkeypatch.setattr(subprocess, "run", _bad_run)
        with pytest.raises(RuntimeError):
            crossover.query_nvidia_smi_v21()

    with pytest.raises(RuntimeError):
        crossover._parse_int_hex("")
    with pytest.raises(RuntimeError):
        crossover._parse_int_hex("unknown")
    assert crossover._parse_int_hex("Not Active") == 0
    assert crossover._parse_int_hex("0x20") == 0x20


def test_thermal_monitor_fail_closed_fault_injection() -> None:
    # 1. Positive control: healthy reading stays running.
    ok_mon = crossover.ThermalMonitorV21(
        interval_s=0.01,
        abort_temp_c=90.0,
        stale_timeout_s=5.0,
        sample_fn=lambda: _mk_sample(temp_c=68.0),
        clock_fn=lambda: 100.0,
    )
    ok_mon.start()
    time.sleep(0.03)
    assert ok_mon.check_health() is True
    samples = ok_mon.stop()
    assert len(samples) >= 1 and ok_mon.emergency_abort is False and ok_mon.abort_reason is None

    # 2. Telemetry loss (exception) on start fails closed.
    def _boom() -> crossover.GpuSampleV21:
        raise RuntimeError("nvidia-smi crashed")

    loss_mon = crossover.ThermalMonitorV21(interval_s=0.01, sample_fn=_boom)
    loss_mon.start()
    assert loss_mon.emergency_abort is True
    assert loss_mon.abort_reason is not None
    assert loss_mon.abort_reason.startswith("telemetry_loss:")
    loss_mon.stop()

    # 3. Telemetry loss mid-run fails closed.
    calls = {"n": 0}

    def _flaky() -> crossover.GpuSampleV21:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("driver hang")
        return _mk_sample(temp_c=65.0)

    mid_mon = crossover.ThermalMonitorV21(interval_s=0.01, sample_fn=_flaky)
    mid_mon.start()
    time.sleep(0.05)
    mid_mon.stop()
    assert mid_mon.emergency_abort is True
    assert mid_mon.abort_reason is not None and "telemetry_loss:" in mid_mon.abort_reason

    # 4. Implausible (0 C, negative power, NaN) readings fail closed.
    for bad_s, prefix in (
        (_mk_sample(temp_c=0.0), "telemetry_implausible:"),
        (_mk_sample(power_w=-5.0), "telemetry_implausible:"),
        (_mk_sample(temp_c=float("nan")), "telemetry_non_finite:"),
    ):
        imp_mon = crossover.ThermalMonitorV21(interval_s=0.01, sample_fn=lambda _s=bad_s: _s)
        imp_mon.start()
        imp_mon.stop()
        assert imp_mon.emergency_abort is True
        assert imp_mon.abort_reason is not None and imp_mon.abort_reason.startswith(prefix)

    # 5. >= 90 C emergency thermal abort trips fail closed and retains the peak sample.
    hot_mon = crossover.ThermalMonitorV21(
        interval_s=0.01,
        abort_temp_c=90.0,
        sample_fn=lambda: _mk_sample(temp_c=90.5),
    )
    hot_mon.start()
    hot_samples = hot_mon.stop()
    assert hot_mon.emergency_abort is True
    assert hot_mon.abort_reason is not None
    assert hot_mon.abort_reason.startswith("thermal_abort_temp_ge_90.0C:")
    assert len(hot_samples) == 1 and hot_samples[0].temp_c == 90.5

    # 6. Stale telemetry fails closed via check_health() AND background _run().
    now = {"t": 10.0}
    stale_mon = crossover.ThermalMonitorV21(
        interval_s=0.01,
        stale_timeout_s=5.0,
        sample_fn=lambda: _mk_sample(temp_c=65.0),
        clock_fn=lambda: now["t"],
    )
    stale_mon.start()
    now["t"] = 20.0
    assert stale_mon.check_health() is False
    assert stale_mon.emergency_abort is True
    assert stale_mon.abort_reason is not None and stale_mon.abort_reason.startswith(
        "telemetry_stale:"
    )
    stale_mon.stop()

    now2 = {"t": 10.0}
    seq = {"n": 0}

    def _advancing_clock() -> float:
        return now2["t"]

    def _slow_sample() -> crossover.GpuSampleV21:
        seq["n"] += 1
        if seq["n"] == 2:
            now2["t"] = 25.0
        return _mk_sample(temp_c=65.0)

    bg_stale_mon = crossover.ThermalMonitorV21(
        interval_s=0.01,
        stale_timeout_s=5.0,
        sample_fn=_slow_sample,
        clock_fn=_advancing_clock,
    )
    bg_stale_mon.start()
    time.sleep(0.05)
    bg_stale_mon.stop()
    assert bg_stale_mon.emergency_abort is True
    assert bg_stale_mon.abort_reason is not None and bg_stale_mon.abort_reason.startswith(
        "telemetry_stale:"
    )

    # 7. Ensure no worker passes abort_temp_c=None anywhere in crossover script.
    src = (_SCRIPTS / "run_fabric_v21_crossover.py").read_text(encoding="utf-8")
    assert "abort_temp_c=None" not in src
    assert "abort_t = SUSTAINED_ABORT_TEMP_C if args.sustained_seconds > 0 else None" not in src


def test_summarize_sustained_missing_post_abort_returns_null() -> None:
    def _mk_reqs(n: int) -> list[dict[str, Any]]:
        return [
            {
                "done_s": 10.0 + i * 60.0,
                "tokens_count": 128,
                "ttft_ms": 1200.0,
                "itl_p50": 50.0,
                "itl_p95": 55.0,
                "itl_p99": 60.0,
            }
            for i in range(n)
        ]

    # Node A aborted at t=153 s (samples only in minutes 1..3), Node B ran full 15 min.
    sa = [
        {
            "elapsed_s": float(t),
            "temp_c": 70.0 + min(20.0, t / 8.0),
            "sm_mhz": 1500.0,
            "power_w": 55.0,
            "throttle_mask": 0x20 if t >= 102 else 0,
            "sw_thermal_slowdown": t >= 102,
        }
        for t in range(153)
    ]
    sb = [
        {
            "elapsed_s": float(t),
            "temp_c": 78.0,
            "sm_mhz": 1200.0,
            "power_w": 50.0,
            "throttle_mask": 0,
            "sw_thermal_slowdown": False,
        }
        for t in range(900)
    ]
    res_a = {
        "emergency_abort": True,
        "abort_reason": "thermal_abort_temp_ge_90.0C:90.0C",
        "requests": _mk_reqs(3),
        "samples_1hz": sa,
        "thermal": {"energy_j": 8415.0, "pre_trial_temp_c": 59.0, "pre_trial_pstate": "P8"},
    }
    res_b = {
        "emergency_abort": False,
        "abort_reason": None,
        "requests": _mk_reqs(15),
        "samples_1hz": sb,
        "thermal": {"energy_j": 45000.0, "pre_trial_temp_c": 64.0, "pre_trial_pstate": "P8"},
    }
    out = crossover._summarize_sustained(
        "dual_indep_work_conserving", 900, 2048, 128, 4, res_a, res_b
    )
    assert out["emergency_abort"] is True
    assert out["abort_reason"] == "thermal_abort_temp_ge_90.0C:90.0C"
    assert out["node_a_steady_temp_c"] is None
    assert out["node_a_sm_drift_pct"] is None
    assert out["node_b_steady_temp_c"] == 78.0
    assert out["node_b_sm_drift_pct"] == 0.0
    for b in out["minute_buckets"]:
        if b["minute"] <= 3:
            assert b["node_a_telemetry_status"] == "ok"
            assert b["node_a_valid_samples"] > 0
            assert b["node_a_max_temp_c"] is not None
            assert b["combined_j_per_tok"] is not None
        else:
            assert b["node_a_telemetry_status"] == "missing_post_abort"
            assert b["node_a_valid_samples"] == 0
            assert b["node_a_max_temp_c"] is None
            assert b["node_a_mean_sm_mhz"] is None
            assert b["node_a_mean_power_w"] is None
            assert b["combined_j_per_tok"] is None


class _FakePipeIn(io.StringIO):
    def __init__(self, on_write: Any = None) -> None:
        super().__init__()
        self.writes: list[str] = []
        self._on_write = on_write

    def write(self, s: str) -> int:
        self.writes.append(s)
        if self._on_write is not None:
            self._on_write(s)
        return len(s)

    def flush(self) -> None:
        return None


class _FakeProc:
    def __init__(
        self,
        lines: list[str],
        *,
        on_write: Any = None,
        wait_for_stop: bool = False,
        ready_first: bool = True,
    ) -> None:
        self.returncode = 0
        self._stop_evt = threading.Event()
        self._wait_for_stop = wait_for_stop
        self.stopped_by_cmd = False
        self._lines = list(lines)

        def _handle(s: str) -> None:
            if '"cmd": "stop"' in s or '"cmd":"stop"' in s:
                self.stopped_by_cmd = True
                self._stop_evt.set()
            if on_write is not None:
                on_write(s)

        self.stdin = _FakePipeIn(_handle)
        self.stderr = io.StringIO("")
        self._out_idx = 0
        self.stdout = self._iter_stdout(ready_first)

    def _iter_stdout(self, ready_first: bool) -> Any:
        proc = self

        class _Out:
            def readline(self) -> str:
                if proc._wait_for_stop and proc._out_idx >= (1 if ready_first else 2):
                    proc._stop_evt.wait(timeout=2.0)
                if proc._out_idx < len(proc._lines):
                    val = proc._lines[proc._out_idx]
                    proc._out_idx += 1
                    return val
                return ""

            def __iter__(self) -> Any:
                while True:
                    ln = self.readline()
                    if not ln:
                        break
                    yield ln

        return _Out()

    def communicate(self, timeout: float = 30.0) -> tuple[str, str]:
        self._stop_evt.wait(timeout=min(timeout, 2.0))
        rem = "".join(self._lines[self._out_idx :])
        self._out_idx = len(self._lines)
        return (rem, "")

    def wait(self, timeout: float = 30.0) -> int:
        self._stop_evt.wait(timeout=min(timeout, 2.0))
        return self.returncode

    def terminate(self) -> None:
        self._stop_evt.set()


def _make_dummy_orch() -> crossover._RemoteOrchestrator:
    ns = argparse.Namespace(
        node_a_ssh="node-a",
        node_a_tcp_ip="127.0.0.1",
        node_a_python="python3",
        node_a_model="dummy-model",
        node_b_ssh="node-b",
        node_b_tcp_ip="127.0.0.1",
        node_b_python="python3",
        node_b_model="dummy-model",
        remote_dir=".",
        oob_port=0,
        max_frame_bytes=268_435_456,
        max_decoded_bytes=268_435_456,
        thermal_target_c=68.0,
        thermal_reject_c=82.0,
        max_thermal_retries=3,
        profile="qwen3-1.7b",
    )
    return crossover._RemoteOrchestrator(ns)


def test_ssh_ctrl_dir_is_private_0700_tempdir() -> None:
    orch = _make_dummy_orch()
    ctrl_dir = Path(orch._ssh_ctrl_dir)
    assert ctrl_dir.is_dir()
    assert not str(ctrl_dir).startswith("/dev/" + "shm/bd-fabric-ssh-")
    assert stat.S_IMODE(ctrl_dir.stat().st_mode) == 0o700


def test_sustained_coordinated_dual_node_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_ok = {
        "elapsed_s": 1.0,
        "temp_c": 70.0,
        "sm_mhz": 1500.0,
        "power_w": 50.0,
        "throttle_mask": 0,
        "sw_thermal_slowdown": False,
    }
    res_abort_a = {
        "status": "thermal_abort",
        "emergency_abort": True,
        "abort_reason": "thermal_abort_temp_ge_90.0C:90.0C",
        "requests": [],
        "samples_1hz": [sample_ok],
        "thermal": {"energy_j": 50.0},
    }
    res_ok_b = {
        "status": "ok",
        "emergency_abort": False,
        "abort_reason": None,
        "requests": [],
        "samples_1hz": [sample_ok],
        "thermal": {"energy_j": 50.0},
    }

    # Case 1: dual_indep_work_conserving — Node A abort must send stop to Node B.
    orch1 = _make_dummy_orch()
    proc_a1 = _FakeProc(
        [
            '{"event":"ready"}\n',
            '{"event":"abort","reason":"thermal_abort_temp_ge_90.0C:90.0C"}\n',
            json.dumps(res_abort_a) + "\n",
        ]
    )
    proc_b1 = _FakeProc(
        ['{"event":"ready"}\n', json.dumps(res_ok_b) + "\n"],
        wait_for_stop=True,
    )
    seq1 = iter([proc_a1, proc_b1])
    monkeypatch.setattr(orch1, "_popen_ssh", lambda _n, _args: next(seq1))
    out1 = orch1.run_sustained_arm(
        "dual_indep_work_conserving", duration_s=900, seq_len=2048, gen_len=128, concurrency=4
    )
    assert proc_b1.stopped_by_cmd is True
    assert out1["emergency_abort"] is True
    assert out1["abort_reason"] == "thermal_abort_temp_ge_90.0C:90.0C"

    # Case 2: pipelined_disagg_k8v4 — Node A (prefill) abort must send stop cleanly.
    orch2 = _make_dummy_orch()
    d_proc = _FakeProc(
        [
            '{"event":"listening","port":12345}\n',
            '{"event":"ready"}\n',
            json.dumps(res_ok_b) + "\n",
        ],
        wait_for_stop=True,
        ready_first=False,
    )
    # Real prefill worker closes TCP socket on stop, delivering EOF to decode worker.
    p_proc = _FakeProc(
        [
            '{"event":"ready"}\n',
            '{"event":"abort","reason":"thermal_abort_temp_ge_90.0C:90.0C"}\n',
            json.dumps(res_abort_a) + "\n",
        ],
        on_write=lambda s: d_proc.terminate() if "stop" in s else None,
    )
    seq2 = iter([d_proc, p_proc])
    monkeypatch.setattr(orch2, "_popen_ssh", lambda _n, _args: next(seq2))
    out2 = orch2.run_sustained_arm(
        "pipelined_disagg_k8v4", duration_s=900, seq_len=2048, gen_len=128, concurrency=4
    )
    assert p_proc.stopped_by_cmd is True
    assert out2["emergency_abort"] is True
    assert out2["abort_reason"] == "thermal_abort_temp_ge_90.0C:90.0C"


def test_greedy_generate_and_quality_worker_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. _greedy_generate_from_cache stops immediately when health_check turns False.
    class _FakeLogits:
        def __init__(self, tok: int) -> None:
            self._tok = tok

        def __getitem__(self, _idx: Any) -> Any:
            return self._tok

    class _FakeOut:
        logits = _FakeLogits(42)

    class _FakeModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, **_kw: Any) -> _FakeOut:
            self.calls += 1
            return _FakeOut()

    class _FakeTorch:
        long = "long"

        @staticmethod
        def tensor(val: Any, **_kw: Any) -> Any:
            return val

        @staticmethod
        def argmax(x: Any) -> Any:
            class _Item:
                @staticmethod
                def item() -> int:
                    return int(x)

            return _Item()

        class no_grad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_a: Any) -> None:
                return None

    monkeypatch.setattr(crossover, "_forward_cache_kwargs", lambda _m, _p: {})
    monkeypatch.setattr(crossover, "_extract_output_cache", lambda _o: object())
    fmodel = _FakeModel()
    checks = {"n": 0}

    def _hc() -> bool:
        checks["n"] += 1
        return checks["n"] <= 3

    toks, _eos = crossover._greedy_generate_from_cache(
        _FakeTorch,
        fmodel,
        object(),
        7,
        max_new_tokens=64,
        eos_token_id=None,
        stop_on_eos=False,
        health_check=_hc,
    )
    assert fmodel.calls == 3 and len(toks) == 4

    # 2. summarize_thermal_v21 marks abort_reason pure=False even if samples stayed < reject_temp_c.
    cool_sample = _mk_sample(temp_c=72.0)
    th = crossover.summarize_thermal_v21(
        [cool_sample],
        reject_temp_c=90.0,
        fallback_duration_s=1.0,
        abort_reason="telemetry_loss:OSError:hang",
    )
    assert th["pure"] is False
    assert "abort:telemetry_loss:OSError:hang" in str(th["reject_reason"])

    # 3. Quality orchestrator aborts immediately on subset 1 thermal_abort (never runs subset 2!).
    orch = _make_dummy_orch()
    calls_made: list[str] = []

    def _fake_popen(_node: str, cmd_args: list[str]) -> _FakeProc:
        sub = cmd_args[cmd_args.index("--quality-subset") + 1]
        calls_made.append(sub)
        return _FakeProc(
            [
                json.dumps(
                    {
                        "status": "thermal_abort",
                        "emergency_abort": True,
                        "abort_reason": "thermal_abort_temp_ge_90.0C:90.5C",
                        "wall_s": 12.3,
                        "thermal": {"pure": False, "max_temp_c": 90.5},
                        "workloads": [],
                        "ppl_sweep": [],
                    }
                )
                + "\n"
            ]
        )

    monkeypatch.setattr(orch, "_popen_ssh", _fake_popen)
    ns = argparse.Namespace(
        profile="qwen3-1.7b",
        max_frame_bytes=268_435_456,
        max_decoded_bytes=268_435_456,
        thermal_target_c=68.0,
    )
    q_rep = crossover._run_phase_quality(orch, ns)
    assert calls_made == ["chat"]
    assert q_rep["status"] == "thermal_abort"
    assert q_rep["emergency_abort"] is True
    assert q_rep["failed_subset"] == "chat"
    assert q_rep["abort_reason"] == "thermal_abort_temp_ge_90.0C:90.5C"

    # 4. _worker_quality mid-PPL telemetry loss stops PPL loop & returns thermal_abort.
    import types

    class _CudaStub:
        @staticmethod
        def empty_cache() -> None:
            return None

        @staticmethod
        def reset_peak_memory_stats() -> None:
            return None

        @staticmethod
        def synchronize() -> None:
            return None

        @staticmethod
        def max_memory_allocated() -> int:
            return 1024 * 1024

        class OutOfMemoryError(RuntimeError):
            pass

    class _TorchStub:
        long = "long"
        cuda = _CudaStub()

        @staticmethod
        def tensor(val: Any, **_kw: Any) -> Any:
            return val

        class no_grad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_a: Any) -> None:
                return None

    class _PplModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(head_dim=64)
            self.calls = 0

        def __call__(self, **_kw: Any) -> Any:
            self.calls += 1
            return types.SimpleNamespace(logits=None)

    ppl_model = _PplModel()
    ppl_mon_calls = {"n": 0}

    class _AbortingMonitor:
        def __init__(self, **_kw: Any) -> None:
            self.emergency_abort = False
            self.abort_reason: str | None = None

        def start(self) -> None:
            return None

        def check_health(self) -> bool:
            ppl_mon_calls["n"] += 1
            if ppl_mon_calls["n"] >= 2:
                self.emergency_abort = True
                self.abort_reason = "telemetry_loss:RuntimeError:boom"
                return False
            return True

        def stop(self, *, raise_on_error: bool = False) -> list[crossover.GpuSampleV21]:
            _ = raise_on_error
            return [_mk_sample(temp_c=72.0)]

    fake_tok = _DummyTokenizer()
    fake_tok.eos_token_id = 0  # type: ignore[attr-defined]
    real_mon_cls = crossover.ThermalMonitorV21
    monkeypatch.setattr(
        crossover,
        "cool_p8_v21",
        lambda *_a, **_kw: {"pre_trial_temp_c": 60.0, "pre_trial_pstate": "P8"},
    )
    monkeypatch.setattr(
        crossover,
        "_load_model_and_tokenizer",
        lambda *_a, **_kw: (_TorchStub, ppl_model, fake_tok, {}),
    )
    monkeypatch.setattr(crossover, "ThermalMonitorV21", _AbortingMonitor)
    monkeypatch.setattr(crossover, "_extract_output_cache", lambda _o: object())
    monkeypatch.setattr(
        crossover,
        "_roundtrip_cache_triton",
        lambda *_a, **_kw: (object(), {"chunk_count": 1}),
    )
    monkeypatch.setattr(
        crossover, "_compute_ppl_and_kl", lambda *_a, **_kw: (1.0, 2.718, 0.0)
    )
    monkeypatch.setattr(
        crossover, "build_exact_crossover_prompt", lambda *_a, **_kw: [1, 2, 3, 4]
    )
    fake_gpu_mod = types.ModuleType("fabric.kv_codec_gpu")
    fake_gpu_mod.warmup_gpu_codec = lambda **_kw: (None, 1.0)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fabric.kv_codec_gpu", fake_gpu_mod)

    q_args = argparse.Namespace(
        quality_subset="ppl",
        model_path="dummy",
        profile="qwen3-1.7b",
        max_frame_bytes=268_435_456,
        max_decoded_bytes=268_435_456,
        thermal_target_c=68.0,
    )
    q_res = crossover._worker_quality(q_args)
    assert q_res["status"] == "thermal_abort"
    assert q_res["emergency_abort"] is True
    assert q_res["abort_reason"] == "telemetry_loss:RuntimeError:boom"
    assert q_res["thermal"]["pure"] is False
    assert len(q_res["ppl_sweep"]) == 0
    assert ppl_model.calls == 1

    # 5. ThermalMonitorV21.stop(raise_on_error=True) propagates monitor failure.
    err_mon = real_mon_cls(
        interval_s=0.01,
        sample_fn=lambda: (_ for _ in ()).throw(RuntimeError("gpu vanished")),
    )
    err_mon.start()
    with pytest.raises(RuntimeError, match="gpu vanished"):
        err_mon.stop(raise_on_error=True)


def test_orchestrator_no_retry_after_thermal_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    # run_single must NOT retry after thermal_abort / emergency_abort.
    orch1 = _make_dummy_orch()
    attempts_s = {"n": 0}

    def _popen_single(_node: str, _args: list[str]) -> _FakeProc:
        attempts_s["n"] += 1
        return _FakeProc(
            [
                '{"event":"ready"}\n',
                json.dumps(
                    {
                        "status": "thermal_abort",
                        "emergency_abort": True,
                        "abort_reason": "thermal_abort_temp_ge_90.0C:90.2C",
                    }
                )
                + "\n",
            ]
        )

    monkeypatch.setattr(orch1, "_popen_ssh", _popen_single)
    r_single = orch1.run_single("node_b", seq_len=512, gen_len=128)
    assert attempts_s["n"] == 1
    assert r_single["status"] == "thermal_abort"

    # run_dual_independent must NOT retry after thermal_abort on either node.
    orch2 = _make_dummy_orch()
    attempts_d = {"n": 0}

    def _popen_dual(node: str, _args: list[str]) -> _FakeProc:
        attempts_d["n"] += 1
        if node == "node_a":
            return _FakeProc(
                [
                    '{"event":"ready"}\n',
                    json.dumps(
                        {
                            "status": "thermal_abort",
                            "emergency_abort": True,
                            "abort_reason": "thermal_abort_temp_ge_90.0C:90.5C",
                            "wall_s": 5.0,
                            "tokens_generated": 0,
                            "requests": [],
                            "thermal": {"energy_j": 100.0},
                        }
                    )
                    + "\n",
                ]
            )
        return _FakeProc(
            [
                '{"event":"ready"}\n',
                json.dumps(
                    {
                        "status": "ok",
                        "emergency_abort": False,
                        "abort_reason": None,
                        "wall_s": 5.0,
                        "tokens_generated": 128,
                        "requests": [{"ttft_ms": 100.0}],
                        "thermal": {"energy_j": 100.0},
                    }
                )
                + "\n",
            ]
        )

    monkeypatch.setattr(orch2, "_popen_ssh", _popen_dual)
    r_dual = orch2.run_dual_independent(
        seq_len=512, gen_len=128, concurrency=2, work_conserving=False
    )
    assert attempts_d["n"] == 2  # exactly 1 attempt x 2 nodes, zero retries!
    assert r_dual["status"] == "thermal_abort"
    assert r_dual["emergency_abort"] is True
