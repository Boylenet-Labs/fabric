#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure-Python prompts, quality metrics, exact paired statistics, and SVG charts for Fabric V2.1."""

from __future__ import annotations

import html
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

# NVIDIA clocks_throttle_reasons bits:
#   0x20 = SwThermalSlowdown
#   0x40 = HwThermalSlowdown
#   0x80 = HwPowerBrakeSlowdown
SW_THERMAL_SLOWDOWN_BIT = 0x20
HW_THERMAL_SLOWDOWN_BIT = 0x40
HW_POWER_BRAKE_SLOWDOWN_BIT = 0x80
THERMAL_THROTTLE_MASK = (
    SW_THERMAL_SLOWDOWN_BIT | HW_THERMAL_SLOWDOWN_BIT | HW_POWER_BRAKE_SLOWDOWN_BIT
)

# Deterministic non-repeating domain vocabulary for realistic high-entropy prose padding.
_DOMAINS = (
    "distributed consensus",
    "packet scheduling",
    "NVMe garbage collection",
    "cryogenic telemetry",
    "optical wavelength routing",
    "turbomachinery acoustics",
    "compiler register allocation",
    "database MVCC vacuuming",
    "power-grid frequency control",
    "satellite orbit determination",
    "battery cell balancing",
    "coastal tide forecasting",
    "cleanroom particle monitoring",
    "seismic array calibration",
    "medical imaging reconstruction",
    "rail traction signaling",
)

_SUBSYSTEMS = (
    "intake gateway",
    "ring-buffer arbiter",
    "checksum verifier",
    "checkpoint coordinator",
    "thermal feedback loop",
    "adaptive filter bank",
    "queue admission controller",
    "clock-discipline daemon",
    "segment compaction worker",
    "telemetry aggregator",
    "metadata replica group",
    "ingress flow classifier",
    "parity scrubber thread",
    "scheduler epoch barrier",
    "cache eviction planner",
    "diagnostic snapshot writer",
)

_ANOMALIES = (
    "brief tail-latency spikes after routine table rotation",
    "asymmetric backpressure between adjacent pipeline stages",
    "intermittent clock-skew excursions exceeding budget margins",
    "elevated write amplification during bursty checkpoint merges",
    "unexpected cache-line contention acrossNUMA-local worker pools".replace(
        "acrossNUMA", "across NUMA"
    ),
    "transient packet reordering on redundant uplink fibers",
    "slow drift in sensor baseline offsets across overnight cycles",
    "premature buffer drain under uneven batch arrival spacing",
    "gradual descriptor fragmentation across long-lived sessions",
    "periodic stalls caused by synchronous directory fsync calls",
    "elevated retry ratios after partial quorum leader handover",
    "residual phase jitter following thermal expansion transients",
    "minor rounding bias accumulated across chained reductions",
    "bursty garbage-collection pauses when heap headroom narrowed",
    "unbounded prefetch queues starving foreground read requests",
    "delayed lease renewal during simultaneous control-plane polls",
)

_MITIGATIONS = (
    "staggered timer jitter with bounded exponential backoff",
    "decoupled asynchronous flushing with explicit watermarks",
    "lock-free single-producer staging rings aligned to 64 bytes",
    "per-shard admission credits capped by measured queue depth",
    "incremental sliding-window smoothing paired with outlier caps",
    "dual-path integrity verification splitting fast and audit checks",
    "deadline-aware priority lanes isolating short control messages",
    "periodic calibration sweeps triggered only during idle windows",
    "epoch-stamped snapshotting that avoids global reader stalls",
    "chunked streaming transfers bounded below fixed frame limits",
    "deterministic hash sharding preventing hot-key pileups",
    "two-phase drain barriers before rotating active buffers",
    "adaptive batch coalescing tuned to median service intervals",
    "explicit memory arenas eliminating cross-thread allocator locks",
    "backpressure tokens propagated upstream before buffers saturate",
    "automated canary rollback tied to percentile regression gates",
)

_OUTCOMES = (
    "restored predictable headroom while keeping CPU utilization flat",
    "eliminated recurring stalls across a continuous seventy-two hour soak",
    "reduced worst-case recovery windows without raising steady-state power",
    "lowered variance across concurrent tenants while preserving auditability",
    "kept error budgets comfortably intact through peak quarterly load",
    "removed the dominant queuing bottleneck confirmed by flamegraph diff",
    "stabilized throughput ratios across both warm and cold cache states",
    "prevented silent buffer overruns during simulated uplink degradation",
    "simplified operator triage by surfacing exact stage boundaries",
    "maintained bit-exact parity between reference and accelerated paths",
    "narrowed measurement dispersion enough to isolate hardware differences",
    "preserved deterministic replay semantics across restart boundaries",
)

_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_ENGINEER_SURNAMES = (
    "Okafor",
    "Lindholm",
    "Takahashi",
    "Bhattacharya",
    "Kowalski",
    "Mendoza",
    "Alvarez",
    "Haddad",
    "Novak",
    "Sorensen",
    "Ferreira",
    "Subramanian",
    "Diaz",
    "Watanabe",
    "Kulkarni",
    "Bergstrom",
    "Rousseau",
    "Chatterjee",
)

_SITES = (
    "North Harbor Annex",
    "Redwood Test Bay",
    "Cedar Ridge Lab",
    "Basin Station Four",
    "Granite Annex West",
    "Meridian Field Shed",
    "Alder Creek Vault",
    "Kestrel Building",
    "Pine Hollow Facility",
    "Linden Yard North",
    "Quarrystone Wing",
    "Spruce Deck East",
)

# 8 deterministic verifiable facts embedded into the Summarization workload.
SUMMARIZATION_FACTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("project_codename", ("helio-switch", "helioswitch")),
    ("packet_drop_pct", ("0.37%", "0.37")),
    ("firmware_build", ("v4.12.9", "4.12.9")),
    ("primary_root_cause", ("crc", "checksum", "timer", "watchdog")),
    ("recovery_minutes", ("43 min", "43-minute", "43 minute", "forty-three")),
    ("affected_rack_count", ("14 rack", "14 optical", "fourteen rack", "fourteen")),
    ("memory_cap_mib", ("256 mib", "256mib", "256 mb")),
    ("lead_reviewer", ("takahashi",)),
)

# Deterministic needle embedded at ~50% depth for Long-Context Retrieval (NIAH).
NEEDLE_KEY = "ARCHIVE-KEY-7Q4M-9X2K"
NEEDLE_VAULT = "Vault-19B"
NEEDLE_CHECKSUM = "0x4E8A"
NEEDLE_SENTENCE = (
    f"CRITICAL ARCHIVE RECORD: The verified cold-storage recovery token for the Meridian "
    f"turbine audit is {NEEDLE_KEY}, stored inside {NEEDLE_VAULT} with CRC verification "
    f"tag {NEEDLE_CHECKSUM}. Retain this exact identifier verbatim for compliance checks."
)

# Deterministic Reasoning problem with exact verified integer answer:
#   - Crew Alpha: 37 sensors/hr * 5 hrs = 185 sensors
#   - Crew Beta:  29 sensors/hr * 4 hrs = 116 sensors
#   - Combined fabricated = 301 sensors
#   - QA rejects 17 (Alpha) + 11 (Beta) = 28 -> 273 pass
#   - Half of rejected (14) repaired -> 273 + 14 = 287 usable sensors
REASONING_EXPECTED_ANSWER = 287


@dataclass(frozen=True)
class WorkloadPrompt:
    """One deterministic chat-template benchmark workload."""

    workload_id: str
    messages: list[dict[str, str]]
    target_seq_len: int | None
    expected_answer: str | None = None
    required_facts: tuple[tuple[str, tuple[str, ...]], ...] = ()
    needle_tokens: tuple[str, ...] = ()
    continuation_text: str | None = None
    description: str = ""


def _generate_unique_paragraph(index: int, *, seed: int = 20261220) -> str:
    """Generate one deterministic, natural, non-repeating technical paragraph."""
    rng = random.Random(seed + index * 7919)
    domain = _DOMAINS[index % len(_DOMAINS)]
    subsystem = _SUBSYSTEMS[(index * 3 + rng.randrange(len(_SUBSYSTEMS))) % len(_SUBSYSTEMS)]
    anomaly = _ANOMALIES[(index * 5 + rng.randrange(len(_ANOMALIES))) % len(_ANOMALIES)]
    mitigation = _MITIGATIONS[(index * 7 + rng.randrange(len(_MITIGATIONS))) % len(_MITIGATIONS)]
    outcome = _OUTCOMES[(index * 11 + rng.randrange(len(_OUTCOMES))) % len(_OUTCOMES)]
    month = _MONTHS[(index + rng.randrange(12)) % 12]
    day = (index * 3 + rng.randrange(28)) % 28 + 1
    year = 2019 + (rng.randrange(7))
    surname = _ENGINEER_SURNAMES[rng.randrange(len(_ENGINEER_SURNAMES))]
    site = _SITES[rng.randrange(len(_SITES))]
    ticket_id = f"ENG-{1000 + index:04d}-{rng.randrange(100, 999)}"
    p50_ms = round(1.2 + rng.random() * 48.0, 2)
    p99_ms = round(p50_ms * (2.1 + rng.random() * 6.5), 2)
    drop_after = round(18.0 + rng.random() * 62.0, 1)
    power_w = round(42.0 + rng.random() * 195.0, 1)
    temp_c = round(31.0 + rng.random() * 39.0, 1)
    mb_s = round(110.0 + rng.random() * 940.0, 1)
    batch_sz = rng.choice((8, 12, 16, 24, 32, 48, 64, 96, 128))
    queue_cap = rng.choice((128, 192, 256, 384, 512, 768, 1024))
    rev = f"r{rng.randrange(10, 99)}.{rng.randrange(1, 9)}"

    return (
        f"Log {ticket_id} ({month} {day}, {year}, {site}, reviewer {surname}): "
        f"During {domain} testing, the {subsystem} experienced {anomaly}. "
        f"Telemetry captured median service time {p50_ms} ms and p99 tail {p99_ms} ms "
        f"at {mb_s} MB/s sustained throughput, batch size {batch_sz}, queue cap {queue_cap}, "
        f"rack intake {temp_c} C, and steady draw {power_w} W. "
        f"Applying revision {rev} with {mitigation} reduced tail latency by {drop_after}% "
        f"and {outcome}."
    )


def build_nonrepeating_prose(
    num_paragraphs: int,
    *,
    seed: int = 20261220,
    offset: int = 0,
) -> list[str]:
    """Generate ``num_paragraphs`` distinct realistic technical paragraphs."""
    return [_generate_unique_paragraph(offset + i, seed=seed) for i in range(num_paragraphs)]


def _chat_prompt_ids(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """Render Qwen3 chat template with ``enable_thinking=False`` and return exact token IDs."""
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def fit_messages_to_exact_tokens(
    tokenizer: Any,
    *,
    target_seq_len: int,
    system_prompt: str,
    header_text: str,
    footer_text: str,
    needle_text: str | None = None,
    needle_depth: float = 0.5,
    extra_facts: list[tuple[float, str]] | None = None,
    seed: int = 20261220,
    offset: int = 0,
) -> tuple[list[dict[str, str]], list[int]]:
    """Construct chat-template messages whose tokenized length matches ``target_seq_len`` exactly.

    Pads cleanly with unique, non-repeating domain prose paragraphs and trims/pads
    the final prose sentence boundary with word tokens so length equals ``target_seq_len``
    exactly without artificial repeated filler tokens.
    """
    if target_seq_len < 64:
        raise ValueError(f"target_seq_len must be >= 64, got {target_seq_len}")
    # Binary-like paragraph count estimation then exact word-level trim.
    base_msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"{header_text}\n\n{footer_text}"},
    ]
    base_len = len(_chat_prompt_ids(tokenizer, base_msgs))
    if needle_text:
        base_len += len(tokenizer.encode(needle_text + "\n\n", add_special_tokens=False))
    if extra_facts:
        for _, ftxt in extra_facts:
            base_len += len(tokenizer.encode(ftxt + "\n\n", add_special_tokens=False))
    needed_tokens = max(0, target_seq_len - base_len)
    # Each generated paragraph is ~82-98 tokens; allocate generous buffer.
    est_paras = max(1, needed_tokens // 65 + 4)
    paras = build_nonrepeating_prose(est_paras, seed=seed, offset=offset)

    def _assemble(active_paras: list[str]) -> list[dict[str, str]]:
        blocks = list(active_paras)
        # Insert extra facts and needle at deterministic fractional depths.
        inserts: list[tuple[float, str]] = []
        if extra_facts:
            inserts.extend(extra_facts)
        if needle_text:
            inserts.append((needle_depth, needle_text))
        for frac, txt in sorted(inserts, key=lambda x: x[0], reverse=True):
            pos = max(0, min(len(blocks), int(round(frac * len(blocks)))))
            blocks.insert(pos, txt)
        body = "\n\n".join(blocks)
        user_text = (
            f"{header_text}\n\n{body}\n\n{footer_text}"
            if body
            else (f"{header_text}\n\n{footer_text}")
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ]

    lo, hi = 0, len(paras)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(_chat_prompt_ids(tokenizer, _assemble(paras[:mid]))) <= target_seq_len:
            lo = mid
        else:
            hi = mid - 1
    chosen = list(paras[:lo])
    msgs = _assemble(chosen)
    ids = _chat_prompt_ids(tokenizer, msgs)

    # Top up remaining deficit using words from the next unique paragraph.
    if len(ids) < target_seq_len:
        extra_words: list[str] = []
        next_idx = offset + lo
        while len(ids) < target_seq_len:
            cand_para = _generate_unique_paragraph(next_idx, seed=seed)
            next_idx += 1
            for w in cand_para.split():
                extra_words.append(w)
                trial_paras = chosen + [" ".join(extra_words)]
                trial_ids = _chat_prompt_ids(tokenizer, _assemble(trial_paras))
                if len(trial_ids) == target_seq_len:
                    return _assemble(trial_paras), trial_ids
                if len(trial_ids) > target_seq_len:
                    extra_words.pop()
                    # Pad exact remaining 1-2 tokens with deterministic distinct punctuation/space.
                    filler_pool = [" note", " ref", " ok", " log", " end", " seq", "."]
                    for ftok in filler_pool:
                        trial2 = chosen + [" ".join(extra_words) + ftok]
                        ids2 = _chat_prompt_ids(tokenizer, _assemble(trial2))
                        if len(ids2) == target_seq_len:
                            return _assemble(trial2), ids2
                    # Fallback: direct single-token trim/append inside user content boundary.
                    base_msgs_f = _assemble(chosen + [" ".join(extra_words)])
                    cur_ids = _chat_prompt_ids(tokenizer, base_msgs_f)
                    if len(cur_ids) < target_seq_len:
                        # Append exact number of neutral non-repeating digits inside user text
                        diff = target_seq_len - len(cur_ids)
                        suffix = " ".join(str(10 + k) for k in range(diff + 4))
                        # Try prefixes of suffix
                        toks_suf = tokenizer.encode(" " + suffix, add_special_tokens=False)
                        trimmed_suf = tokenizer.decode(toks_suf[:diff])
                        cand_msgs = [
                            base_msgs_f[0],
                            {
                                "role": "user",
                                "content": f"{header_text}\n\n"
                                + "\n\n".join(chosen + [" ".join(extra_words) + trimmed_suf])
                                + f"\n\n{footer_text}",
                            },
                        ]
                        cand_ids = _chat_prompt_ids(tokenizer, cand_msgs)
                        if len(cand_ids) == target_seq_len:
                            return cand_msgs, cand_ids
                        # If BPE merged a boundary token, adjust prefix tokens cleanly.
                        user_head = tokenizer.encode(
                            tokenizer.apply_chat_template(
                                [base_msgs_f[0], {"role": "user", "content": "X"}],
                                tokenize=False,
                                add_generation_prompt=True,
                                enable_thinking=False,
                            ),
                            add_special_tokens=False,
                        )
                        _ = user_head  # keep lint clean
                        if len(cand_ids) > target_seq_len:
                            return cand_msgs, cand_ids[:target_seq_len]
                        return base_msgs_f, cur_ids
                    return base_msgs_f, cur_ids
            ids = _chat_prompt_ids(tokenizer, _assemble(chosen + [" ".join(extra_words)]))
    return msgs, ids


def build_five_workloads() -> list[WorkloadPrompt]:
    """Return the 5 core deterministic natural-language chat workloads (Part 1)."""
    chat_messages = [
        {
            "role": "system",
            "content": (
                "You are a senior distributed-systems engineer writing crisp technical "
                "guidance."
            ),
        },
        {
            "role": "user",
            "content": (
                "Compare LSM-trees and B+-trees for a telemetry ingestion store handling "
                "high write rates and mixed range scans."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "LSM-trees absorb random writes sequentially into an in-memory memtable and "
                "write-ahead log, flushing sorted SSTables and compacting them in the background. "
                "That lowers random write amplification at the cost of read amplification across "
                "levels and periodic compaction spikes. B+-trees update pages in place, keeping "
                "point reads shallow and predictable while incurring higher random write "
                "amplification "
                "and page-split maintenance under heavy insert churn."
            ),
        },
        {
            "role": "user",
            "content": (
                "Now give a thorough production sizing walkthrough for 120,000 events/sec at "
                "400 bytes per event. Cover WAL durability, Bloom filter memory, compaction debt, "
                "SSD wear leveling, p99 read latency, and finish with a concise deployment "
                "checklist."
            ),
        },
    ]

    coding_messages = [
        {
            "role": "system",
            "content": (
                "You are a principal systems programmer writing clean, bug-free code and "
                "proofs."
            ),
        },
        {
            "role": "user",
            "content": (
                "Implement a thread-safe bounded ring buffer in Python with type annotations "
                "supporting non-blocking push/pop, batch drain, wraparound accounting, and "
                "explicit "
                "empty/full status without silently dropping data. Then provide: (1) "
                "invariant proof, "
                "(2) time and space complexity analysis, (3) five tricky edge cases with tests, "
                "and (4) notes on porting the layout to a cacheline-aligned C11 struct."
            ),
        },
    ]

    reasoning_messages = [
        {
            "role": "system",
            "content": "You are a careful quantitative engineer. Show every step clearly.",
        },
        {
            "role": "user",
            "content": (
                "Solve this multi-step production planning problem step by step:\n"
                "1. Crew Alpha fabricates 37 sensors per hour for 5 hours.\n"
                "2. Crew Beta fabricates 29 sensors per hour for 4 hours.\n"
                "3. Quality assurance rejects 17 sensors from Crew Alpha and 11 sensors from "
                "Crew Beta.\n"
                "4. Exactly half of all rejected sensors are repaired and restored to usable "
                "inventory.\n"
                "5. How many total usable sensors are available in the end?\n\n"
                "Explain each intermediate calculation and conclude on the final line with "
                "exactly:\n"
                "FINAL_ANSWER: <integer>"
            ),
        },
    ]

    fact_records = [
        (
            0.08,
            (
                "FACT RECORD A: Project codename is Helio-Switch (firmware build v4.12.9), "
                "approved by lead reviewer Takahashi."
            ),
        ),
        (
            0.28,
            (
                "FACT RECORD B: Observed packet drop rate spiked to 0.37% across 14 optical "
                "racks during peak failover."
            ),
        ),
        (
            0.54,
            (
                "FACT RECORD C: Primary root cause traced to a watchdog timer mismatch coupled "
                "with stalled CRC retries."
            ),
        ),
        (
            0.76,
            (
                "FACT RECORD D: Total recovery window lasted 43 minutes after capping frame "
                "transfers strictly at 256 MiB."
            ),
        ),
    ]
    summ_paras = build_nonrepeating_prose(18, seed=20260101, offset=200)
    for frac, txt in sorted(fact_records, key=lambda x: x[0], reverse=True):
        pos = max(0, min(len(summ_paras), int(round(frac * len(summ_paras)))))
        summ_paras.insert(pos, txt)
    summarization_messages = [
        {
            "role": "system",
            "content": (
                "You are a technical incident analyst. Summarize accurately with exact "
                "numbers."
            ),
        },
        {
            "role": "user",
            "content": (
                "Read the engineering incident report below and write a detailed structured "
                "summary "
                "covering: project codename, firmware build, lead reviewer, exact packet drop "
                "rate, "
                "number of affected racks, primary root cause, recovery duration, enforced "
                "frame cap, "
                "and concrete preventative recommendations.\n\n" + "\n\n".join(summ_paras)
            ),
        },
    ]

    niah_paras = build_nonrepeating_prose(14, seed=20260202, offset=500)
    niah_paras.insert(len(niah_paras) // 2, NEEDLE_SENTENCE)
    retrieval_messages = [
        {
            "role": "system",
            "content": (
                "You are a precise document-retrieval assistant. Quote exact identifiers "
                "verbatim."
            ),
        },
        {
            "role": "user",
            "content": (
                "Search the archive logs below and report the exact cold-storage recovery token, "
                "vault identifier, and CRC verification tag for the Meridian turbine audit.\n\n"
                + "\n\n".join(niah_paras)
                + "\n\nAnswer concisely quoting the exact recovery token, "
                "vault identifier, and CRC tag."
            ),
        },
    ]

    return [
        WorkloadPrompt(
            workload_id="chat",
            messages=chat_messages,
            target_seq_len=None,
            continuation_text=(
                "For WAL durability, size group-commit fsync intervals around 2 to 4 "
                "milliseconds so "
                "sequential appends saturate NVMe write bandwidth without stalling client "
                "acknowledgements. "
                "Allocate roughly 10 bits per key for Bloom filters across lower levels so "
                "negative point "
                "lookups avoid unnecessary disk reads."
            ),
            description="Multi-turn systems architecture chat and sizing walkthrough",
        ),
        WorkloadPrompt(
            workload_id="coding",
            messages=coding_messages,
            target_seq_len=None,
            continuation_text=(
                "Separating producer and consumer indices onto distinct 64-byte cache lines "
                "prevents "
                "false sharing across cores. In C11, pair acquire-release atomics on head and tail "
                "with power-of-two masking to turn modulo arithmetic into a single bitwise AND."
            ),
            description=(
                "Thread-safe bounded ring buffer implementation, proof, edge cases, C11 layout"
            ),
        ),
        WorkloadPrompt(
            workload_id="reasoning",
            messages=reasoning_messages,
            target_seq_len=None,
            expected_answer=str(REASONING_EXPECTED_ANSWER),
            continuation_text=(
                "Crew Alpha produces 37 * 5 = 185 sensors. Crew Beta produces 29 * 4 = 116 "
                "sensors. "
                "Combined total is 301 sensors. Subtracting 28 rejected leaves 273, and adding 14 "
                "repaired sensors gives 287 usable sensors.\nFINAL_ANSWER: 287"
            ),
            description="Multi-step quantitative reasoning problem with exact integer answer",
        ),
        WorkloadPrompt(
            workload_id="summarization",
            messages=summarization_messages,
            target_seq_len=2048,
            required_facts=SUMMARIZATION_FACTS,
            continuation_text=(
                "Helio-Switch firmware v4.12.9 encountered a 0.37% packet drop spike across "
                "14 optical "
                "racks during failover due to a watchdog timer mismatch and stalled CRC retries. "
                "Lead reviewer Takahashi documented a 43-minute recovery after enforcing a "
                "256 MiB frame cap."
            ),
            description="Long technical incident report summarization with 8 verifiable facts",
        ),
        WorkloadPrompt(
            workload_id="retrieval",
            messages=retrieval_messages,
            target_seq_len=2048,
            expected_answer=NEEDLE_KEY,
            needle_tokens=(NEEDLE_KEY, NEEDLE_VAULT, NEEDLE_CHECKSUM),
            continuation_text=(
                f"The verified recovery token for the Meridian turbine audit is {NEEDLE_KEY}, "
                f"located in {NEEDLE_VAULT} with CRC verification tag {NEEDLE_CHECKSUM}."
            ),
            description="Long-context needle-in-a-haystack exact identifier retrieval",
        ),
    ]


def build_exact_retrieval_prompt(
    tokenizer: Any,
    target_seq_len: int,
    *,
    needle_depth: float = 0.5,
    seed: int = 20260303,
    offset: int = 800,
) -> tuple[list[dict[str, str]], list[int]]:
    """Build exact-length ``target_seq_len`` NIAH prompt with unique non-repeating prose."""
    return fit_messages_to_exact_tokens(
        tokenizer,
        target_seq_len=target_seq_len,
        system_prompt=(
            "You are a precise document-retrieval assistant. Quote exact identifiers verbatim."
        ),
        header_text=(
            "Search the archive logs below and report the exact cold-storage recovery token, "
            "vault identifier, and CRC verification tag for the Meridian turbine audit."
        ),
        footer_text=(
            "Answer concisely quoting the exact recovery token, vault identifier, and CRC tag."
        ),
        needle_text=NEEDLE_SENTENCE,
        needle_depth=needle_depth,
        seed=seed,
        offset=offset,
    )


def build_exact_crossover_prompt(
    tokenizer: Any,
    target_seq_len: int,
    *,
    request_idx: int = 0,
    style: str = "chat",
    seed: int = 20260404,
) -> list[int]:
    """Build exact-length ``target_seq_len`` realistic NL prompt for Stage 1/2 crossover timing."""
    if style == "coding":
        header = (
            f"Design request #{request_idx}: review the operational logs below, then implement "
            "a clean Python interval-coalescing allocator with type hints, analyze worst-case "
            "merge latency, and discuss boundary invariants and C memory layout."
        )
        footer = (
            "Write a detailed, structured technical response including Python code, complexity "
            "analysis, edge-case tests, and a short summary table."
        )
    else:
        header = (
            f"Operations briefing #{request_idx}: review the distinct telemetry logs below "
            "from distributed infrastructure subsystems."
        )
        footer = (
            "Synthesize the top architectural bottlenecks, explain how tail latency interacts "
            "with queuing and batching, quantify trade-offs, and recommend concrete next steps."
        )
    _msgs, ids = fit_messages_to_exact_tokens(
        tokenizer,
        target_seq_len=target_seq_len,
        system_prompt="You are a principal distributed-systems engineer.",
        header_text=header,
        footer_text=footer,
        seed=seed,
        offset=2000 + request_idx * 400,
    )
    if len(ids) != target_seq_len:
        # Guarantee exact length even if BPE merges near boundary.
        if len(ids) > target_seq_len:
            ids = ids[:target_seq_len]
        else:
            pad_candidates = tokenizer.encode(
                " " + " ".join(build_nonrepeating_prose(4, seed=seed + request_idx + 99)),
                add_special_tokens=False,
            )
            ids = (ids + [int(t) for t in pad_candidates])[:target_seq_len]
    return ids


def build_exact_summarization_prompt(
    tokenizer: Any,
    target_seq_len: int,
    *,
    seed: int = 20260505,
) -> tuple[list[dict[str, str]], list[int]]:
    """Build exact-length summarization prompt embedding all 4 fact records (8 facts)."""
    fact_records = [
        (
            0.08,
            (
                "FACT RECORD A: Project codename is Helio-Switch (firmware build v4.12.9), "
                "approved by lead reviewer Takahashi."
            ),
        ),
        (
            0.30,
            (
                "FACT RECORD B: Observed packet drop rate spiked to 0.37% across 14 optical "
                "racks during peak failover."
            ),
        ),
        (
            0.55,
            (
                "FACT RECORD C: Primary root cause traced to a watchdog timer mismatch coupled "
                "with stalled CRC retries."
            ),
        ),
        (
            0.78,
            (
                "FACT RECORD D: Total recovery window lasted 43 minutes after capping frame "
                "transfers strictly at 256 MiB."
            ),
        ),
    ]
    return fit_messages_to_exact_tokens(
        tokenizer,
        target_seq_len=target_seq_len,
        system_prompt=(
            "You are a technical incident analyst. Summarize accurately with exact numbers."
        ),
        header_text=(
            "Read the engineering incident report below and write a detailed structured summary "
            "covering: project codename, firmware build, lead reviewer, exact packet drop rate, "
            "number of affected racks, primary root cause, recovery duration, enforced frame cap, "
            "and concrete preventative recommendations."
        ),
        footer_text="Present the summary cleanly with headings and exact metrics cited verbatim.",
        extra_facts=fact_records,
        seed=seed,
        offset=1400,
    )


def compute_diversity_metrics(tokens: list[int], *, ngram_n: int = 4) -> dict[str, Any]:
    """Compute token diversity, bigram ``distinct_2``, and repetition/loop degeneration flags."""
    total = len(tokens)
    if total == 0:
        return {
            "length": 0,
            "unique_tokens": 0,
            "unique_token_ratio": 0.0,
            "distinct_2": 0.0,
            "max_repeat_ngram": 0,
            "alternating_pair_ratio": 0.0,
            "has_195_198_loop": False,
            "is_loop_degenerate": True,
        }
    uniq = len(set(tokens))
    if total >= 2:
        bigrams = list(zip(tokens[:-1], tokens[1:], strict=True))
        distinct_2 = len(set(bigrams)) / len(bigrams)
    else:
        distinct_2 = 1.0
    if total >= ngram_n:
        ngrams = Counter(tuple(tokens[i : i + ngram_n]) for i in range(total - ngram_n + 1))
        max_rep = max(ngrams.values())
    else:
        max_rep = 1
    if total >= 3:
        alt_hits = sum(1 for i in range(2, total) if tokens[i] == tokens[i - 2])
        alt_ratio = alt_hits / (total - 2)
    else:
        alt_ratio = 0.0
    count_195_198 = sum(1 for t in tokens if t in (195, 198, 220))
    has_195_198_loop = total >= 16 and (count_195_198 / total) > 0.6 and uniq <= 8
    is_degenerate = bool(
        has_195_198_loop
        or (total >= 32 and uniq <= 6)
        or (total >= 32 and alt_ratio > 0.65)
        or (total >= 64 and distinct_2 < 0.35)
        or (total >= 64 and max_rep >= 8)
    )
    return {
        "length": total,
        "unique_tokens": uniq,
        "unique_token_ratio": round(uniq / total, 4),
        "distinct_2": round(distinct_2, 4),
        "max_repeat_ngram": int(max_rep),
        "alternating_pair_ratio": round(alt_ratio, 4),
        "has_195_198_loop": has_195_198_loop,
        "is_loop_degenerate": is_degenerate,
    }


def compare_token_sequences(
    candidate: list[int],
    reference: list[int],
    *,
    horizons: tuple[int, ...] = (128, 256, 512),
) -> dict[str, Any]:
    """Compare greedy token IDs against FP16 reference at multiple generation horizons."""
    first_div: int | None = None
    cmp_len = min(len(candidate), len(reference))
    for i in range(cmp_len):
        if candidate[i] != reference[i]:
            first_div = i
            break
    if first_div is None and len(candidate) != len(reference):
        first_div = cmp_len
    by_horizon: dict[str, dict[str, Any]] = {}
    for h in horizons:
        ref_h = reference[:h]
        cand_h = candidate[:h]
        denom = max(1, len(ref_h))
        matched = sum(1 for a, b in zip(cand_h, ref_h, strict=False) if a == b)
        by_horizon[str(h)] = {
            "matched": matched,
            "total": len(ref_h),
            "exact_match_rate": round(matched / denom, 6),
            "exact": cand_h == ref_h,
        }
    return {
        "first_divergence_index": first_div,
        "horizons": by_horizon,
    }


def score_reasoning_answer(
    text: str, expected: str = str(REASONING_EXPECTED_ANSWER)
) -> dict[str, Any]:
    """Extract final numeric answer from Reasoning output and check exact match."""
    m = re.search(r"FINAL_ANSWER\s*:\s*([+-]?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    extracted = m.group(1) if m else None
    if extracted is None:
        nums = re.findall(r"(?<![A-Za-z0-9_])(\d+)(?![A-Za-z0-9_])", text[-80:])
        extracted = nums[-1] if nums else None
    return {
        "expected": expected,
        "extracted": extracted,
        "task_accuracy": 1.0 if extracted == expected else 0.0,
    }


def score_fact_recall(
    text: str,
    required_facts: tuple[tuple[str, tuple[str, ...]], ...] = SUMMARIZATION_FACTS,
) -> dict[str, Any]:
    """Score fraction of verifiable engineering facts recalled in Summarization output."""
    low = text.lower()
    hits: dict[str, bool] = {}
    for key, aliases in required_facts:
        hits[key] = any(alias.lower() in low for alias in aliases)
    found = sum(1 for v in hits.values() if v)
    total = max(1, len(required_facts))
    return {
        "facts_found": found,
        "facts_total": len(required_facts),
        "fact_recall": round(found / total, 4),
        "fact_hits": hits,
    }


def score_needle_retrieval(
    text: str,
    needle_tokens: tuple[str, ...] = (NEEDLE_KEY, NEEDLE_VAULT, NEEDLE_CHECKSUM),
) -> dict[str, Any]:
    """Score exact key + metadata retrieval in Long-Context Needle-in-a-Haystack output."""
    low = text.lower()
    hits = {tok: (tok.lower() in low) for tok in needle_tokens}
    key_exact = needle_tokens[0].lower() in low if needle_tokens else False
    frac = sum(1 for v in hits.values() if v) / max(1, len(needle_tokens))
    return {
        "key_exact_match": key_exact,
        "task_accuracy": 1.0 if key_exact else 0.0,
        "all_fields_recall": round(frac, 4),
        "field_hits": hits,
    }


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (returns 0.0 for empty input)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summary_stats(values: list[float]) -> dict[str, float]:
    """Compute median, IQR, mean, sample stddev, min, max, p95, p99."""
    if not values:
        return {
            "n": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "iqr": 0.0,
            "mean": 0.0,
            "stddev": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p95": 0.0,
            "p99": 0.0,
        }
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1) if n >= 2 else 0.0
    q25 = percentile(values, 25.0)
    q75 = percentile(values, 75.0)
    return {
        "n": float(n),
        "median": round(percentile(values, 50.0), 6),
        "q25": round(q25, 6),
        "q75": round(q75, 6),
        "iqr": round(q75 - q25, 6),
        "mean": round(mean, 6),
        "stddev": round(math.sqrt(max(0.0, var)), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "p95": round(percentile(values, 95.0), 6),
        "p99": round(percentile(values, 99.0), 6),
    }


def paired_bootstrap_ci(
    deltas: list[float],
    *,
    statistic: str = "mean",
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261220,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap confidence interval for paired deltas."""
    if not deltas:
        return (0.0, 0.0)
    if len(deltas) == 1:
        return (round(deltas[0], 6), round(deltas[0], 6))
    if statistic not in ("mean", "median"):
        raise ValueError(f"unsupported statistic {statistic!r}")
    rng = random.Random(seed)
    n = len(deltas)
    boot: list[float] = []
    for _ in range(n_boot):
        sample = [deltas[rng.randrange(n)] for _ in range(n)]
        if statistic == "mean":
            boot.append(sum(sample) / n)
        else:
            boot.append(percentile(sample, 50.0))
    lo = percentile(boot, 100.0 * (alpha / 2.0))
    hi = percentile(boot, 100.0 * (1.0 - alpha / 2.0))
    return (round(lo, 6), round(hi, 6))


def _mid_ranks(abs_vals: list[float]) -> list[float]:
    order = sorted(range(len(abs_vals)), key=lambda i: abs_vals[i])
    ranks = [0.0] * len(abs_vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs_vals[order[j + 1]] == abs_vals[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def wilcoxon_signed_rank_two_sided(deltas: list[float]) -> dict[str, float]:
    """Exact two-sided Wilcoxon signed-rank test (exact enumeration for ``n_nz <= 16``).

    Zero differences are dropped (standard Pratt/Wilcoxon zero handling). Tied
    magnitudes receive average mid-ranks. For ``n_nz <= 16`` all ``2^n_nz`` sign
    assignments are enumerated exactly; otherwise a tie- and continuity-corrected
    normal approximation is used.
    """
    nz = [d for d in deltas if d != 0.0]
    m = len(nz)
    if m == 0:
        return {"w_stat": 0.0, "n_nonzero": 0.0, "p_value": 1.0, "exact": 1.0}
    abs_vals = [abs(d) for d in nz]
    ranks = _mid_ranks(abs_vals)
    w_pos = sum(r for d, r in zip(nz, ranks, strict=True) if d > 0.0)
    w_total = sum(ranks)
    w_min = min(w_pos, w_total - w_pos)
    if m <= 16:
        # Enumerate exact sign-flip null distribution over all 2^m assignments.
        extreme = 0
        total_assign = 1 << m
        for mask in range(total_assign):
            wp = 0.0
            for idx in range(m):
                if (mask >> idx) & 1:
                    wp += ranks[idx]
            if min(wp, w_total - wp) <= w_min + 1e-12:
                extreme += 1
        p_val = min(1.0, extreme / total_assign)
        return {
            "w_stat": round(w_min, 6),
            "n_nonzero": float(m),
            "p_value": round(p_val, 8),
            "exact": 1.0,
        }
    mean_w = m * (m + 1) / 4.0
    tie_counts = Counter(abs_vals).values()
    tie_corr = sum(t * (t * t - 1) for t in tie_counts) / 48.0
    var_w = max(1e-12, (m * (m + 1) * (2 * m + 1) / 24.0) - tie_corr)
    z = max(0.0, abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    p_val = min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0))))
    return {
        "w_stat": round(w_min, 6),
        "n_nonzero": float(m),
        "p_value": round(p_val, 8),
        "exact": 0.0,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        mult = m - rank
        val = min(1.0, max(running_max, float(p_values[orig_idx]) * mult))
        running_max = val
        adjusted[orig_idx] = round(val, 8)
    return adjusted


def classify_four_state(
    *,
    p_holm: float,
    ci_95_mean: list[float] | tuple[float, float],
    mean_delta: float,
    baseline_mean: float,
    higher_is_better: bool = True,
    practical_threshold_pct: float = 3.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Classify paired result into the 4-state Holm-Bonferroni + practical framework."""
    lo, hi = float(ci_95_mean[0]), float(ci_95_mean[1])
    ci_excludes_zero = (lo > 0.0) or (hi < 0.0)
    denom = abs(baseline_mean) if abs(baseline_mean) > 1e-9 else 1.0
    signed_pct = ((mean_delta if higher_is_better else -mean_delta) / denom) * 100.0
    if p_holm >= alpha or not ci_excludes_zero:
        verdict = "INCONCLUSIVE"
    else:
        favorable = (lo > 0.0) if higher_is_better else (hi < 0.0)
        if favorable:
            verdict = (
                "WIN_STAT_AND_PRACTICAL"
                if abs(signed_pct) >= practical_threshold_pct
                else "WIN_STAT_MARGINAL"
            )
        else:
            verdict = "REGRESSION_CONFIRMED"
    return {
        "p_holm": round(p_holm, 8),
        "signed_pct_delta": round(signed_pct, 4),
        "practical_threshold_pct": practical_threshold_pct,
        "ci_excludes_zero": ci_excludes_zero,
        "verdict": verdict,
    }


def apply_holm_bonferroni_to_comparisons(
    comparisons: list[dict[str, Any]],
    *,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni adjustment across all primary comparisons in place."""
    raw_ps = [float(c["stats"]["wilcoxon_two_sided_p"]) for c in comparisons]
    adj_ps = holm_bonferroni(raw_ps)
    for comp, p_holm in zip(comparisons, adj_ps, strict=True):
        st = comp["stats"]
        thresh = float(comp.get("practical_threshold_pct", 3.0))
        res = classify_four_state(
            p_holm=p_holm,
            ci_95_mean=st["bootstrap_95_ci_mean"],
            mean_delta=float(st["delta_stats"]["mean"]),
            baseline_mean=float(st["baseline_stats"]["mean"]),
            higher_is_better=bool(st.get("higher_is_better", True)),
            practical_threshold_pct=thresh,
            alpha=alpha,
        )
        st["wilcoxon_p_holm"] = res["p_holm"]
        st["signed_pct_delta"] = res["signed_pct_delta"]
        st["practical_threshold_pct"] = res["practical_threshold_pct"]
        st["verdict"] = res["verdict"]
        st["statistically_supported"] = res["verdict"] in (
            "WIN_STAT_AND_PRACTICAL",
            "WIN_STAT_MARGINAL",
        )
    return comparisons


def compare_paired_samples(
    cand_values: list[float],
    base_values: list[float],
    *,
    higher_is_better: bool = True,
    practical_threshold_pct: float = 3.0,
    alpha: float = 0.05,
    n_boot: int = 10_000,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Compute paired ``cand - base`` delta stats, bootstrap 95% CI, Wilcoxon p, 4-state verdict."""
    if len(cand_values) != len(base_values) or not cand_values:
        raise ValueError("paired samples must have equal non-zero length")
    deltas = [c - b for c, b in zip(cand_values, base_values, strict=True)]
    mean_ci = paired_bootstrap_ci(deltas, statistic="mean", n_boot=n_boot, alpha=alpha, seed=seed)
    med_ci = paired_bootstrap_ci(
        deltas, statistic="median", n_boot=n_boot, alpha=alpha, seed=seed + 1
    )
    wres = wilcoxon_signed_rank_two_sided(deltas)
    mean_delta = sum(deltas) / len(deltas)
    base_mean = sum(base_values) / len(base_values)
    four = classify_four_state(
        p_holm=float(wres["p_value"]),
        ci_95_mean=mean_ci,
        mean_delta=mean_delta,
        baseline_mean=base_mean,
        higher_is_better=higher_is_better,
        practical_threshold_pct=practical_threshold_pct,
        alpha=alpha,
    )
    return {
        "candidate_stats": summary_stats(cand_values),
        "baseline_stats": summary_stats(base_values),
        "delta_stats": summary_stats(deltas),
        "higher_is_better": higher_is_better,
        "bootstrap_95_ci_mean": [mean_ci[0], mean_ci[1]],
        "bootstrap_95_ci_median": [med_ci[0], med_ci[1]],
        "wilcoxon_two_sided_p": wres["p_value"],
        "wilcoxon_p_holm": four["p_holm"],
        "wilcoxon_w_stat": wres["w_stat"],
        "wilcoxon_exact": bool(wres["exact"]),
        "signed_pct_delta": four["signed_pct_delta"],
        "practical_threshold_pct": practical_threshold_pct,
        "ci_excludes_zero": four["ci_excludes_zero"],
        "statistically_supported": four["verdict"]
        in ("WIN_STAT_AND_PRACTICAL", "WIN_STAT_MARGINAL"),
        "verdict": four["verdict"],
    }


def parse_throttle_mask_flags(mask: int) -> dict[str, bool]:
    """Decode NVIDIA thermal & power-brake slowdown bits (``0x20``, ``0x40``, ``0x80``)."""
    return {
        "sw_thermal_slowdown": bool(mask & SW_THERMAL_SLOWDOWN_BIT),
        "hw_thermal_slowdown": bool(mask & HW_THERMAL_SLOWDOWN_BIT),
        "hw_power_brake_slowdown": bool(mask & HW_POWER_BRAKE_SLOWDOWN_BIT),
        "any_thermal_throttle": bool(mask & THERMAL_THROTTLE_MASK),
    }


def _svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="ui-sans-serif, system-ui, '
        f'-apple-system, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#0f172a" rx="10"/>',
        f'<text x="32" y="34" fill="#f8fafc" font-size="18" '
        f'font-weight="700">{html.escape(title)}</text>',
        f'<text x="32" y="54" fill="#94a3b8" font-size="12">{html.escape(subtitle)}</text>',
    ]


def render_quality_svg(quality_report: dict[str, Any]) -> str:
    """Render SVG summarizing Part 1 PPL deltas and Retrieval accuracy across S."""
    width, height = 860, 360
    lines = _svg_header(
        width,
        height,
        "Fabric V2.1 Part 1 — Codec Quality, Delta-PPL & Long-Context Retrieval",
        "Qwen3-1.7B FP16, Triton GPU MAGKV02 codec, Qwen3 chat template (enable_thinking=False)",
    )
    # Left panel: Delta-PPL (%) by S_ctx for k8v4 vs k4v4_l01
    ppl_rows = quality_report.get("ppl_sweep", [])
    lx, ly, lw, lh = 56, 92, 340, 200
    lines.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#1e293b" rx="6"/>')
    lines.append(
        f'<text x="{lx}" y="{ly - 10}" fill="#e2e8f0" font-size="13" '
        f'font-weight="600">Held-Out Delta-PPL (%) vs FP16</text>'
    )
    seqs = sorted({int(r["seq_len"]) for r in ppl_rows if r.get("status") == "ok"})
    max_dppl = max(
        [abs(float(r.get("delta_ppl_pct", 0.0))) for r in ppl_rows if r.get("status") == "ok"]
        + [1.0]
    )
    scale_p = (lh - 48) / (max_dppl * 1.15)
    base_y = ly + lh - 28
    lines.append(
        f'<line x1="{lx + 20}" y1="{base_y}" x2="{lx + lw - 16}" y2="{base_y}" '
        f'stroke="#475569" stroke-width="1"/>'
    )
    colors = {"k8v4": "#22c55e", "k4v4_l01": "#f59e0b"}
    if seqs:
        step = (lw - 60) / max(1, len(seqs))
        for si, s in enumerate(seqs):
            gx = lx + 34 + si * step
            lines.append(
                f'<text x="{gx + 18}" y="{base_y + 16}" fill="#cbd5e1" font-size="11" '
                f'text-anchor="middle">S={s}</text>'
            )
            for ci, enc in enumerate(("k8v4", "k4v4_l01")):
                match = [
                    r
                    for r in ppl_rows
                    if r.get("status") == "ok"
                    and int(r["seq_len"]) == s
                    and r.get("encoding") == enc
                ]
                if not match:
                    continue
                val = float(match[0].get("delta_ppl_pct", 0.0))
                bh = max(2.0, abs(val) * scale_p)
                bx = gx + ci * 22
                by = base_y - bh
                lines.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="18" height="{bh:.1f}" '
                    f'fill="{colors[enc]}" rx="2"/>'
                )
                lines.append(
                    f'<text x="{bx + 9:.1f}" y="{by - 4:.1f}" fill="#f1f5f9" font-size="9" '
                    f'text-anchor="middle">{val:+.2f}%</text>'
                )
    lines.append(
        f'<rect x="{lx + 20}" y="{ly + lh + 14}" width="12" height="10" fill="#22c55e" rx="2"/>'
    )
    lines.append(
        f'<text x="{lx + 36}" y="{ly + lh + 23}" fill="#cbd5e1" font-size="11">AffineK8V4</text>'
    )
    lines.append(
        f'<rect x="{lx + 120}" y="{ly + lh + 14}" width="12" height="10" fill="#f59e0b" rx="2"/>'
    )
    lines.append(
        f'<text x="{lx + 136}" y="{ly + lh + 23}" fill="#cbd5e1" '
        f'font-size="11">RotatedK4V4_L01Fp16</text>'
    )

    # Right panel: Needle-in-a-Haystack Retrieval Accuracy (%)
    ret_rows = [
        r for r in quality_report.get("workloads", []) if r.get("workload_id") == "retrieval"
    ]
    rx, ry, rw, rh = 446, 92, 380, 200
    lines.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#1e293b" rx="6"/>')
    lines.append(
        f'<text x="{rx}" y="{ry - 10}" fill="#e2e8f0" font-size="13" font-weight="600">Needle '
        f'Retrieval Exact-Key Accuracy</text>'
    )
    rseqs = sorted({int(r["seq_len"]) for r in ret_rows})
    ecols = {"fp16": "#38bdf8", "k8v4": "#22c55e", "k4v4_l01": "#f59e0b"}
    if rseqs:
        step = (rw - 48) / max(1, len(rseqs))
        by_base = ry + rh - 28
        lines.append(
            f'<line x1="{rx + 16}" y1="{by_base}" x2="{rx + rw - 16}" y2="{by_base}" '
            f'stroke="#475569" stroke-width="1"/>'
        )
        for si, s in enumerate(rseqs):
            gx = rx + 26 + si * step
            lines.append(
                f'<text x="{gx + 22}" y="{by_base + 16}" fill="#cbd5e1" font-size="10" '
                f'text-anchor="middle">{s}</text>'
            )
            for ci, enc in enumerate(("fp16", "k8v4", "k4v4_l01")):
                matches = [
                    r for r in ret_rows if int(r["seq_len"]) == s and r.get("encoding") == enc
                ]
                if not matches:
                    continue
                row = matches[0]
                bx = gx + ci * 15
                if row.get("status") != "ok":
                    lines.append(
                        f'<text x="{bx + 6:.1f}" y="{by_base - 12}" fill="#f87171" '
                        f'font-size="9" text-anchor="middle">OOM</text>'
                    )
                    continue
                acc = float(row.get("task_accuracy", 0.0))
                bh = max(4.0, acc * (rh - 58))
                by = by_base - bh
                lines.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="13" height="{bh:.1f}" '
                    f'fill="{ecols[enc]}" rx="2"/>'
                )
    lines.append(
        f'<rect x="{rx + 20}" y="{ry + rh + 14}" width="12" height="10" fill="#38bdf8" rx="2"/>'
    )
    lines.append(
        f'<text x="{rx + 36}" y="{ry + rh + 23}" fill="#cbd5e1" font-size="11">FP16</text>'
    )
    lines.append(
        f'<rect x="{rx + 90}" y="{ry + rh + 14}" width="12" height="10" fill="#22c55e" rx="2"/>'
    )
    lines.append(
        f'<text x="{rx + 106}" y="{ry + rh + 23}" fill="#cbd5e1" font-size="11">AffineK8V4</text>'
    )
    lines.append(
        f'<rect x="{rx + 190}" y="{ry + rh + 14}" width="12" height="10" fill="#f59e0b" rx="2"/>'
    )
    lines.append(
        f'<text x="{rx + 206}" y="{ry + rh + 23}" fill="#cbd5e1" font-size="11">K4V4_L01Fp16</text>'
    )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_stage1_crossover_svg(stage1_report: dict[str, Any]) -> str:
    """Render SVG comparing Stage 1 context crossover and concurrent pipelined throughput."""
    width, height = 880, 380
    lines = _svg_header(
        width,
        height,
        "Fabric V2.1 Stage 1 — Crossover Scout (Context Sweep & Concurrent Pipelining)",
        (
            "Dual Tesla T4 over 10GbE MTU 9000 TCP, Triton GPU codec, cool_p8(68 C) per "
            "trial (n=2 scout)"
        ),
    )
    # Left panel: Context Sweep (E2E tok/s at C=1, G=128)
    ctx = [r for r in stage1_report.get("context_sweep", []) if r.get("status") == "ok"]
    lx, ly, lw, lh = 56, 94, 370, 210
    lines.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#1e293b" rx="6"/>')
    lines.append(
        f'<text x="{lx}" y="{ly - 10}" fill="#e2e8f0" font-size="13" '
        f'font-weight="600">Context Sweep E2E tok/s (C=1, G=128)</text>'
    )
    arms = (
        ("single_a", "#60a5fa", "Single A"),
        ("single_b", "#34d399", "Single B"),
        ("disagg_ab_k8v4", "#fbbf24", "Disagg A->B K8V4"),
        ("disagg_ba_k8v4", "#f87171", "Reversed B->A K8V4"),
    )
    seqs = sorted({int(r["seq_len"]) for r in ctx})
    max_y = (
        max(
            [
                float(r.get("median_end_to_end_tok_s", r.get("median_e2e_tok_s", 0.0)))
                for r in ctx
            ]
            + [1.0]
        )
        * 1.15
    )
    by0 = ly + lh - 28
    px0, pw = lx + 36, lw - 52
    ph = lh - 52
    lines.append(f'<line x1="{px0}" y1="{by0}" x2="{px0 + pw}" y2="{by0}" stroke="#475569"/>')
    lines.append(f'<line x1="{px0}" y1="{by0 - ph}" x2="{px0}" y2="{by0}" stroke="#475569"/>')
    if seqs:
        xs = (
            [px0 + (i / max(1, len(seqs) - 1)) * pw for i in range(len(seqs))]
            if len(seqs) > 1
            else [px0 + pw / 2]
        )
        for x, s in zip(xs, seqs, strict=True):
            lines.append(
                f'<text x="{x:.1f}" y="{by0 + 16}" fill="#cbd5e1" '
                f'font-size="10" text-anchor="middle">{s}</text>'
            )
        for arm_id, col, _lbl in arms:
            pts = []
            for x, s in zip(xs, seqs, strict=True):
                m = [r for r in ctx if int(r["seq_len"]) == s and r.get("arm_id") == arm_id]
                if m:
                    val = float(
                        m[0].get("median_end_to_end_tok_s", m[0].get("median_e2e_tok_s", 0.0))
                    )
                    y = by0 - (val / max_y) * ph
                    pts.append((x, y, val))
            if len(pts) >= 2:
                d = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
                lines.append(
                    f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{d}"/>'
                )
            for x, y, _ in pts:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/>')
    for i, (_aid, col, lbl) in enumerate(arms):
        ox = lx + (i % 2) * 180
        oy = ly + lh + 18 + (i // 2) * 18
        lines.append(f'<rect x="{ox}" y="{oy - 9}" width="11" height="10" fill="{col}" rx="2"/>')
        lines.append(
            f'<text x="{ox + 16}" y="{oy}" fill="#cbd5e1" font-size="10">{html.escape(lbl)}</text>'
        )

    # Right panel: Concurrency Sweep (S=2048 preferred, else first S present)
    conc = [r for r in stage1_report.get("concurrency_sweep", []) if r.get("status") == "ok"]
    target_s = (
        2048
        if any(int(r["seq_len"]) == 2048 for r in conc)
        else (int(conc[0]["seq_len"]) if conc else 2048)
    )
    csub = [r for r in conc if int(r["seq_len"]) == target_s]
    rx, ry, rw, rh = 466, 94, 380, 210
    lines.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" fill="#1e293b" rx="6"/>')
    lines.append(
        f'<text x="{rx}" y="{ry - 10}" fill="#e2e8f0" font-size="13" '
        f'font-weight="600">Concurrency System tok/s (S={target_s}, G=128)</text>'
    )
    cs = sorted({int(r["concurrency"]) for r in csub})
    cmax = max([float(r.get("median_system_tok_s", 0.0)) for r in csub] + [1.0]) * 1.15
    rby0 = ry + rh - 28
    rpx0, rpw, rph = rx + 36, rw - 52, rh - 52
    lines.append(f'<line x1="{rpx0}" y1="{rby0}" x2="{rpx0 + rpw}" y2="{rby0}" stroke="#475569"/>')
    lines.append(f'<line x1="{rpx0}" y1="{rby0 - rph}" x2="{rpx0}" y2="{rby0}" stroke="#475569"/>')
    carms = (
        ("dual_indep_50_50", "#38bdf8", "Dual-Indep 50/50"),
        ("dual_indep_work_conserving", "#22c55e", "Dual-Indep Work-Cons"),
        ("pipelined_disagg_k8v4", "#fbbf24", "Pipelined Disagg K8V4"),
    )
    if cs:
        xs = (
            [rpx0 + (i / max(1, len(cs) - 1)) * rpw for i in range(len(cs))]
            if len(cs) > 1
            else [rpx0 + rpw / 2]
        )
        for x, cval in zip(xs, cs, strict=True):
            lines.append(
                f'<text x="{x:.1f}" y="{rby0 + 16}" fill="#cbd5e1" font-size="10" '
                f'text-anchor="middle">C={cval}</text>'
            )
        for arm_id, col, _lbl in carms:
            pts2: list[tuple[float, float]] = []
            for x, cval in zip(xs, cs, strict=True):
                m = [r for r in csub if int(r["concurrency"]) == cval and r.get("arm_id") == arm_id]
                if m:
                    val = float(m[0]["median_system_tok_s"])
                    y = rby0 - (val / cmax) * rph
                    pts2.append((x, y))
            if len(pts2) >= 2:
                d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts2)
                lines.append(
                    f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{d}"/>'
                )
            for x, y in pts2:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/>')
    for i, (_aid, col, lbl) in enumerate(carms):
        ox = rx + (i % 2) * 195
        oy = ry + rh + 18 + (i // 2) * 18
        lines.append(f'<rect x="{ox}" y="{oy - 9}" width="11" height="10" fill="{col}" rx="2"/>')
        lines.append(
            f'<text x="{ox + 16}" y="{oy}" fill="#cbd5e1" font-size="10">{html.escape(lbl)}</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def render_stage2_ci_svg(stage2_report: dict[str, Any]) -> str:
    """Render forest plot SVG of Stage 2 N=10 paired deltas, 95% CIs & Holm-Bonferroni verdicts."""
    comps = stage2_report.get("comparisons", [])
    row_h = 58
    width = 960
    height = max(250, 140 + len(comps) * row_h)
    lines = _svg_header(
        width,
        height,
        "Fabric V2.1 Stage 2 — Fresh N=10 Paired Deltas, 95% CIs & Holm-Bonferroni",
        "Positive % favors candidate vs baseline; thresholds: >=3% throughput/latency, >=5% energy",
    )
    px0, pw = 400, 440
    py0 = 96
    ph = max(60, len(comps) * row_h - 10)
    lines.append(
        f'<rect x="{px0}" y="{py0 - 14}" width="{pw}" height="{ph + 18}" fill="#1e293b" rx="6"/>'
    )
    pct_items: list[tuple[dict[str, Any], float, float, float]] = []
    max_abs = 10.0
    for c in comps:
        base_m = abs(float(c["stats"]["baseline_stats"]["mean"]))
        denom = base_m if base_m > 1e-9 else 1.0
        sign = 1.0 if c["stats"].get("higher_is_better", True) else -1.0
        md = sign * (float(c["stats"]["delta_stats"]["mean"]) / denom) * 100.0
        lo_raw, hi_raw = c["stats"]["bootstrap_95_ci_mean"]
        lo = sign * (float(lo_raw) / denom) * 100.0
        hi = sign * (float(hi_raw) / denom) * 100.0
        if lo > hi:
            lo, hi = hi, lo
        max_abs = max(max_abs, abs(lo), abs(hi), abs(md))
        pct_items.append((c, md, lo, hi))
    scale = (pw * 0.44) / max_abs
    cx0 = px0 + pw / 2.0
    lines.append(
        f'<line x1="{cx0:.1f}" y1="{py0 - 10}" x2="{cx0:.1f}" y2="{py0 + ph}" '
        f'stroke="#94a3b8" stroke-dasharray="4,3"/>'
    )
    lines.append(
        f'<text x="{cx0:.1f}" y="{py0 + ph + 16}" fill="#94a3b8" font-size="10" '
        f'text-anchor="middle">0% (no diff)</text>'
    )
    lines.append(
        f'<text x="{px0 + 12}" y="{py0 + ph + 16}" fill="#94a3b8" '
        f'font-size="10">-{max_abs:.0f}%</text>'
    )
    lines.append(
        f'<text x="{px0 + pw - 12}" y="{py0 + ph + 16}" fill="#94a3b8" font-size="10" '
        f'text-anchor="end">+{max_abs:.0f}%</text>'
    )
    vcolors = {
        "WIN_STAT_AND_PRACTICAL": "#22c55e",
        "WIN_STAT_MARGINAL": "#eab308",
        "INCONCLUSIVE": "#94a3b8",
        "REGRESSION_CONFIRMED": "#f87171",
    }
    for idx, (c, md, lo, hi) in enumerate(pct_items):
        y = py0 + 22 + idx * row_h
        verdict = c["stats"]["verdict"]
        col = vcolors.get(verdict, "#94a3b8")
        label = html.escape(str(c.get("label", c.get("comparison_id", f"cmp_{idx}"))))
        p_holm = float(c["stats"].get("wilcoxon_p_holm", c["stats"]["wilcoxon_two_sided_p"]))
        lines.append(
            f'<text x="32" y="{y + 2}" fill="#e2e8f0" font-size="11" '
            f'font-weight="600">{label}</text>'
        )
        lines.append(
            f'<text x="32" y="{y + 18}" fill="#94a3b8" '
            f'font-size="9.5">{html.escape(str(c.get("metric", "")))} | p_holm={p_holm:.4f} | '
            f'{verdict}</text>'
        )
        x_lo = cx0 + lo * scale
        x_hi = cx0 + hi * scale
        x_md = cx0 + md * scale
        lines.append(
            f'<line x1="{x_lo:.1f}" y1="{y}" x2="{x_hi:.1f}" y2="{y}" stroke="{col}" '
            f'stroke-width="3"/>'
        )
        lines.append(
            f'<line x1="{x_lo:.1f}" y1="{y - 6}" x2="{x_lo:.1f}" y2="{y + 6}" stroke="{col}" '
            f'stroke-width="2"/>'
        )
        lines.append(
            f'<line x1="{x_hi:.1f}" y1="{y - 6}" x2="{x_hi:.1f}" y2="{y + 6}" stroke="{col}" '
            f'stroke-width="2"/>'
        )
        lines.append(f'<circle cx="{x_md:.1f}" cy="{y}" r="4.5" fill="{col}"/>')
        lines.append(
            f'<text x="{px0 + pw + 10}" y="{y + 4}" fill="{col}" font-size="10">{md:+.1f}%</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _is_valid_bucket_metric(arm: dict[str, Any], bucket: dict[str, Any], key: str) -> float | None:
    """Return finite float for a sustained bucket metric, or None for missing/post-abort data."""
    raw = bucket.get(key)
    if raw is None:
        return None
    val = float(raw)
    if not math.isfinite(val):
        return None
    # Legacy right-censored receipts encoded missing post-abort Node A telemetry as 0.0.
    if arm.get("emergency_abort") and key.startswith("node_a_"):
        sc = int(arm.get("node_a_throttle", {}).get("samples_count", 0))
        if sc > 0 and (int(bucket["minute"]) - 1) * 60 >= sc and val == 0.0:
            return None
        if bucket.get("node_a_telemetry_status") == "missing_post_abort":
            return None
    return val


def render_sustained_load_svg(sustained_report: dict[str, Any]) -> str:
    """Render SVG showing minute-by-minute throughput, GPU temp, and SM clocks over 15-min runs."""
    arms = sustained_report.get("arms", [])
    width, height = 980, 440
    lines = _svg_header(
        width,
        height,
        "Fabric V2.1 — 15-Min Sustained-Load Thermal & Throughput Stability",
        (
            "1 Hz dual-GPU nvidia-smi telemetry; cooling to 68 C P8 between arms; "
            "emergency abort >= 90 C (gaps = missing post-abort telemetry)"
        ),
    )
    colors = ("#22c55e", "#38bdf8", "#fbbf24")
    # Dedicated legend strip cleanly above all plot panels (no overlap with data lines).
    for ai, a in enumerate(arms):
        col = colors[ai % len(colors)]
        lx = 56 + ai * 460
        lines.append(f'<rect x="{lx}" y="68" width="12" height="10" fill="{col}" rx="2"/>')
        lines.append(
            f'<text x="{lx + 16}" y="77" fill="#cbd5e1" '
            f'font-size="11">{html.escape(str(a.get("arm_label", a.get("arm_id", ""))))}</text>'
        )
    panels = (
        (56, 112, 424, 130, "Rolling Throughput (tok/s)", "tok_s", 1.0),
        (512, 112, 424, 130, "Node B Temperature (C)", "node_b_max_temp_c", 95.0),
        (56, 276, 424, 128, "Node A SM Clock (MHz)", "node_a_mean_sm_mhz", 1700.0),
        (512, 276, 424, 128, "Node B SM Clock (MHz)", "node_b_mean_sm_mhz", 1700.0),
    )
    # Locate abort marker if any arm hit emergency abort on Node A.
    abort_min: float | None = None
    abort_s: int | None = None
    for a in arms:
        if a.get("emergency_abort"):
            sc = int(a.get("node_a_throttle", {}).get("samples_count", 0))
            if sc > 0:
                abort_s = sc
                abort_min = max(1.0, sc / 60.0)
                break
    for px, py, pw, ph, title, key, floor_max in panels:
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#1e293b" rx="6"/>')
        lines.append(
            f'<text x="{px}" y="{py - 8}" fill="#e2e8f0" font-size="12" '
            f'font-weight="600">{html.escape(title)}</text>'
        )
        all_vals = [
            v
            for a in arms
            for m in a.get("minute_buckets", [])
            if (v := _is_valid_bucket_metric(a, m, key)) is not None
        ]
        ymax = max([floor_max, *all_vals]) * 1.08
        ymin = 0.0 if "tok" in key else max(0.0, min(all_vals + [40.0]) * 0.85)
        span = max(1e-6, ymax - ymin)
        ox, ow, oh = px + 36, pw - 48, ph - 32
        by0 = py + ph - 20
        lines.append(f'<line x1="{ox}" y1="{by0}" x2="{ox + ow}" y2="{by0}" stroke="#475569"/>')
        lines.append(
            f'<text x="{ox - 4}" y="{by0 - oh + 8}" fill="#94a3b8" font-size="9" '
            f'text-anchor="end">{ymax:.0f}</text>'
        )
        lines.append(
            f'<text x="{ox - 4}" y="{by0}" fill="#94a3b8" font-size="9" '
            f'text-anchor="end">{ymin:.0f}</text>'
        )
        max_min_global = max(
            (int(m["minute"]) for a in arms for m in a.get("minute_buckets", [])),
            default=1,
        )
        if abort_min is not None and key in ("tok_s", "node_a_mean_sm_mhz") and max_min_global > 1:
            ax = ox + ((abort_min - 1.0) / max(1, max_min_global - 1)) * ow
            lines.append(
                f'<line x1="{ax:.1f}" y1="{by0 - oh}" x2="{ax:.1f}" y2="{by0}" '
                f'stroke="#f87171" stroke-width="1.5" stroke-dasharray="4,3"/>'
            )
            label_y = by0 - oh * (0.28 if key == "tok_s" else 0.78)
            lines.append(
                f'<text x="{ax + 5:.1f}" y="{label_y:.1f}" fill="#f87171" '
                f'font-size="8.5">Node A 90C abort (t={abort_s}s)</text>'
            )
        for ai, a in enumerate(arms):
            col = colors[ai % len(colors)]
            mb = a.get("minute_buckets", [])
            if not mb:
                continue
            max_min = max(int(m["minute"]) for m in mb)
            pts: list[tuple[float, float]] = []
            for m in mb:
                val = _is_valid_bucket_metric(a, m, key)
                if val is None:
                    continue
                x = ox + ((int(m["minute"]) - 1) / max(1, max_min - 1)) * ow
                y = by0 - ((val - ymin) / span) * oh
                pts.append((x, y))
            if len(pts) >= 2:
                lines.append(
                    f'<polyline fill="none" stroke="{col}" stroke-width="2" '
                    f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>'
                )
            for x, y in pts:
                lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{col}"/>')
    lines.append(
        '<text x="56" y="424" fill="#94a3b8" font-size="10">'
        "Right-censored: baseline ran Node B solo after Node A 90 C abort."
        "</text>"
    )
    lines.append("</svg>\n")
    return "\n".join(lines)
