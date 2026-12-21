# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Fabric V2.1 NL prompts, quality/diversity scorers, Holm stats, and SVGs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _REPO_ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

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
