#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""7-Arm Live Dual-T4 Disaggregated Fabric Benchmark Runner (with CPU dry-run & mock modes).

Matrix (default ``Qwen3-1.7B``, ``S in {2048, 4096}``, ``gen_len=64`` greedy,
hardened ``max_frame_bytes=256 MiB`` with validated multi-chunk ``MAGKV02\\0``):
  - Arm 1a: Single-T4 baseline on Node A (full prefill + decode)
  - Arm 1b: Single-T4 baseline on Node B (full prefill + decode)
  - Arm 2:  Dual-independent T4 throughput baseline (A & B concurrently, zero KV transfer)
  - Arm 3:  Dual-T4 Disaggregated over TCP (FP16, A -> B, <=256 MiB chunking for S=4096)
  - Arm 4:  Dual-T4 Disaggregated over 25GbE RoCEv2 (FP16, A -> B, <=256 MiB chunking)
  - Arm 5:  Dual-T4 Disaggregated over 25GbE RoCEv2 (AffineK8V4, A -> B)
  - Arm 6:  Dual-T4 Disaggregated over 25GbE RoCEv2 (RotatedK4V4_L01Fp16, A -> B)
  - Arm 7:  Reversed prefill/decode placement control (RoCEv2, B -> A, FP16 + AffineK8V4)

Safety invariants:
  - Defaults to ``--dry-run`` (zero SSH, zero GPU commands).
  - ``max_frame_bytes`` is strictly capped at ``256 MiB`` (never raised).
  - ZERO silent fallback from RoCEv2 to TCP: Arms 4-7 fail closed as
    ``blocked_roce_unavailable`` unless native RoCEv2 route + device + helper are ready.
  - Strict thermal purity guard on every live trial: ``cool_p8(target_c=68.0)`` before
    each attempt, rejects and retries any attempt with ``SwThermalSlowdown != 0`` or
    ``max_temp_c >= 82.0``.
  - Writes strict RFC 8259 JSON (``allow_nan=False``).

Example (RFC 5737 documentation addresses):
  python3 scripts/run_live_dual_t4_fabric_bench.py --dry-run
  python3 scripts/run_live_dual_t4_fabric_bench.py --mock-cpu --json-out mock_report.json
  python3 scripts/run_live_dual_t4_fabric_bench.py --live \\
    --node-a-ssh gpu-a --node-b-ssh gpu-b \\
    --node-a-tcp-ip 192.0.2.1 --node-b-tcp-ip 192.0.2.2 \\
    --node-a-roce-ip 198.51.100.1 --node-b-roce-ip 198.51.100.2 \\
    --node-a-python /opt/venv/bin/python --node-b-python /opt/venv/bin/python \\
    --node-a-model /models/Qwen3-1.7B --node-b-model /models/Qwen3-1.7B
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import math
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fabric.checksum import ChecksumMode  # noqa: E402
from fabric.decode_worker import DecodeWorker  # noqa: E402
from fabric.kv_codec import (  # noqa: E402
    DEFAULT_MAX_DECODED_BYTES,
    DEFAULT_MAX_FRAME_BYTES,
    SCHEMA_V2,
    KvEncoding,
    KvShape,
    ModelProfile,
    extract_kv_from_cache,
    plan_kv_chunks,
    to_transformers_dynamic_cache,
)
from fabric.prefill_worker import MockQwen3Model, PrefillWorker  # noqa: E402
from fabric.transport import (  # noqa: E402
    RoceConfig,
    RoceUnavailableError,
    RoceV2Transport,
    TcpZeroCopyTransport,
    TransportKind,
    _recv_len_json,
    _send_len_json,
)

SW_THERMAL_SLOWDOWN_BIT = 0x0000000000000020
THERMAL_TARGET_C = 68.0
THERMAL_REJECT_C = 82.0
DEFAULT_MAX_THERMAL_RETRIES = 3
DEFAULT_SEQ_LENS = (2048, 4096)
DEFAULT_GEN_LEN = 64
DEFAULT_OOB_PORT = 43900
STATUS_ROCE_BLOCKED = "BLOCKED_TOPOLOGY_AND_STUB"


@dataclass(frozen=True)
class ArmSpec:
    """One arm entry in the 7-Arm Live Dual-T4 Matrix."""

    arm_id: str
    mode: str  # "single" | "dual_independent" | "disagg"
    prefill_node: str  # "node_a" | "node_b" | "both"
    decode_node: str  # "node_a" | "node_b" | "both"
    transport: str  # "none" | "tcp_zerocopy" | "rocev2"
    encodings: tuple[str, ...]
    seq_lens: tuple[int, ...]
    control: bool = False
    description: str = ""


def build_seven_arm_matrix(
    seq_lens: tuple[int, ...] = DEFAULT_SEQ_LENS,
) -> list[ArmSpec]:
    """Return the exact Operator 7-Arm Live Dual-T4 Matrix (Arm 1 split into 1a & 1b)."""
    return [
        ArmSpec(
            arm_id="arm1a_single_node_a",
            mode="single",
            prefill_node="node_a",
            decode_node="node_a",
            transport="none",
            encodings=("fp16",),
            seq_lens=seq_lens,
            description="Single-T4 baseline on Node A (full prefill + decode)",
        ),
        ArmSpec(
            arm_id="arm1b_single_node_b",
            mode="single",
            prefill_node="node_b",
            decode_node="node_b",
            transport="none",
            encodings=("fp16",),
            seq_lens=seq_lens,
            description="Single-T4 baseline on Node B (full prefill + decode)",
        ),
        ArmSpec(
            arm_id="arm2_dual_independent",
            mode="dual_independent",
            prefill_node="both",
            decode_node="both",
            transport="none",
            encodings=("fp16",),
            seq_lens=seq_lens,
            description="Dual-independent T4 concurrent throughput baseline (zero KV transfer)",
        ),
        ArmSpec(
            arm_id="arm3_disagg_tcp_fp16",
            mode="disagg",
            prefill_node="node_a",
            decode_node="node_b",
            transport=TransportKind.TCP_ZEROCOPY.value,
            encodings=("fp16",),
            seq_lens=seq_lens,
            description="Dual-T4 disaggregated over 10GbE TCP (FP16, A -> B, <=256 MiB chunks)",
        ),
        ArmSpec(
            arm_id="arm3b_disagg_tcp_k8v4",
            mode="disagg",
            prefill_node="node_a",
            decode_node="node_b",
            transport=TransportKind.TCP_ZEROCOPY.value,
            encodings=("k8v4",),
            seq_lens=seq_lens,
            description="Dual-T4 disaggregated over 10GbE TCP (AffineK8V4, A -> B)",
        ),
        ArmSpec(
            arm_id="arm3c_disagg_tcp_k4v4_l01",
            mode="disagg",
            prefill_node="node_a",
            decode_node="node_b",
            transport=TransportKind.TCP_ZEROCOPY.value,
            encodings=("k4v4_l01",),
            seq_lens=seq_lens,
            description="Dual-T4 disaggregated over 10GbE TCP (RotatedK4V4_L01Fp16, A -> B)",
        ),
        ArmSpec(
            arm_id="arm3d_ctrl_reversed_tcp",
            mode="disagg",
            prefill_node="node_b",
            decode_node="node_a",
            transport=TransportKind.TCP_ZEROCOPY.value,
            encodings=("fp16", "k8v4"),
            seq_lens=seq_lens,
            control=True,
            description="Reversed placement control over 10GbE TCP (B -> A, FP16 + AffineK8V4)",
        ),
        ArmSpec(
            arm_id="arm4_disagg_roce_fp16",
            mode="disagg",
            prefill_node="node_a",
            decode_node="node_b",
            transport=TransportKind.ROCEV2.value,
            encodings=("fp16",),
            seq_lens=seq_lens,
            description="Dual-T4 disaggregated over 25GbE RoCEv2 (FP16, A -> B)",
        ),
        ArmSpec(
            arm_id="arm5_disagg_roce_k8v4",
            mode="disagg",
            prefill_node="node_a",
            decode_node="node_b",
            transport=TransportKind.ROCEV2.value,
            encodings=("k8v4",),
            seq_lens=seq_lens,
            description="Dual-T4 disaggregated over 25GbE RoCEv2 (AffineK8V4, A -> B)",
        ),
        ArmSpec(
            arm_id="arm6_disagg_roce_k4v4_l01",
            mode="disagg",
            prefill_node="node_a",
            decode_node="node_b",
            transport=TransportKind.ROCEV2.value,
            encodings=("k4v4_l01",),
            seq_lens=seq_lens,
            description="Dual-T4 disaggregated over 25GbE RoCEv2 (RotatedK4V4_L01Fp16, A -> B)",
        ),
        ArmSpec(
            arm_id="arm7_ctrl_reversed_roce",
            mode="disagg",
            prefill_node="node_b",
            decode_node="node_a",
            transport=TransportKind.ROCEV2.value,
            encodings=("fp16", "k8v4"),
            seq_lens=seq_lens,
            control=True,
            description="Reversed placement control over 25GbE RoCEv2 (B -> A, FP16 + AffineK8V4)",
        ),
    ]


@dataclass(frozen=True)
class GpuTelemetrySample:
    """Single polled GPU thermal/clock/power sample."""

    timestamp_s: float
    temp_c: float
    pstate: str
    throttle_mask: int
    sw_thermal_slowdown: bool
    power_w: float


def _parse_int_maybe_hex(raw: str) -> int:
    text = raw.strip().lower()
    if not text or text in ("n/a", "[n/a]", "unknown"):
        return 0
    if text.startswith("0x"):
        return int(text, 16)
    if text in ("active", "yes", "true", "1"):
        return 1
    if text in ("not active", "no", "false", "0"):
        return 0
    return int(text, 16) if any(ch in text for ch in "abcdef") else int(text)


def parse_gpu_telemetry_line(line: str, *, timestamp_s: float | None = None) -> GpuTelemetrySample:
    """Parse one ``nvidia-smi`` CSV line into a structured sample.

    Supports both 4-column output:
      ``temperature.gpu,pstate,clocks_throttle_reasons.active,power.draw``
    and 5-column output appending explicit ``clocks_throttle_reasons.sw_thermal_slowdown``.
    """
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 4:
        raise ValueError(f"expected >=4 nvidia-smi CSV fields, got {len(parts)}: {line!r}")
    temp_c = float(parts[0])
    pstate = parts[1]
    mask = _parse_int_maybe_hex(parts[2])
    power_w = float(parts[3]) if parts[3] not in ("", "N/A", "[N/A]") else 0.0
    sw_flag = bool(mask & SW_THERMAL_SLOWDOWN_BIT)
    if len(parts) >= 5:
        sw_flag = sw_flag or (_parse_int_maybe_hex(parts[4]) != 0)
    if not math.isfinite(temp_c) or not math.isfinite(power_w):
        raise ValueError(f"non-finite nvidia-smi telemetry sample: {line!r}")
    return GpuTelemetrySample(
        timestamp_s=time.monotonic() if timestamp_s is None else timestamp_s,
        temp_c=temp_c,
        pstate=pstate,
        throttle_mask=mask,
        sw_thermal_slowdown=sw_flag,
        power_w=power_w,
    )


def query_local_nvidia_smi() -> GpuTelemetrySample:
    """Poll local GPU thermal/pstate/throttle/power once (live GPU mode ONLY)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,pstate,clocks_throttle_reasons.active,power.draw,"
        "clocks_throttle_reasons.sw_thermal_slowdown",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed ({proc.returncode}): {proc.stderr.strip()}")
    first = proc.stdout.strip().splitlines()[0]
    return parse_gpu_telemetry_line(first)


def cool_p8(
    *,
    target_c: float = THERMAL_TARGET_C,
    poll_s: float = 1.0,
    max_wait_s: float = 180.0,
    sample_fn: Callable[[], GpuTelemetrySample] = query_local_nvidia_smi,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Wait until GPU is cooled to ``<= target_c`` and in idle ``P8`` (or timeout)."""
    t0 = time.monotonic()
    last = sample_fn()
    polls = 1
    while not (last.temp_c <= target_c and last.pstate.upper() == "P8"):
        elapsed = time.monotonic() - t0
        if elapsed >= max_wait_s:
            raise RuntimeError(
                f"cool_p8 timed out after {elapsed:.1f}s "
                f"(temp={last.temp_c:.1f}C > {target_c:.1f}C or pstate={last.pstate} != P8)"
            )
        sleep_fn(poll_s)
        last = sample_fn()
        polls += 1
    return {
        "pre_trial_temp_c": round(last.temp_c, 3),
        "pre_trial_pstate": last.pstate,
        "cool_wait_s": round(max(0.0, time.monotonic() - t0), 3),
        "cool_polls": polls,
    }


def integrate_energy_j(samples: list[GpuTelemetrySample], fallback_duration_s: float) -> float:
    """Trapezoidal energy integration (Joules) from power samples."""
    if not samples:
        return 0.0
    if len(samples) == 1:
        return max(0.0, samples[0].power_w * max(0.0, fallback_duration_s))
    ordered = sorted(samples, key=lambda s: s.timestamp_s)
    energy = 0.0
    for a, b in zip(ordered[:-1], ordered[1:], strict=True):
        dt = max(0.0, b.timestamp_s - a.timestamp_s)
        energy += 0.5 * (a.power_w + b.power_w) * dt
    return energy


def evaluate_thermal_purity(
    samples: list[GpuTelemetrySample],
    *,
    reject_temp_c: float = THERMAL_REJECT_C,
    tokens_generated: int = 0,
    fallback_duration_s: float = 0.0,
) -> dict[str, Any]:
    """Compute thermal summary and purity verdict from sampled GPU telemetry."""
    if not samples:
        return {
            "pure": False,
            "reject_reason": "missing_thermal_samples",
            "max_temp_c": 0.0,
            "sw_thermal_slowdown": False,
            "mean_power_w": 0.0,
            "energy_j": 0.0,
            "joules_per_token": 0.0,
            "samples_count": 0,
        }
    max_temp = max(s.temp_c for s in samples)
    sw_seen = any(s.sw_thermal_slowdown for s in samples)
    mean_power = sum(s.power_w for s in samples) / len(samples)
    energy_j = integrate_energy_j(samples, fallback_duration_s)
    j_per_tok = (energy_j / tokens_generated) if tokens_generated > 0 else 0.0
    reasons: list[str] = []
    if sw_seen:
        reasons.append("sw_thermal_slowdown_active")
    if max_temp >= reject_temp_c:
        reasons.append(f"max_temp_c={max_temp:.1f}>={reject_temp_c:.1f}")
    return {
        "pure": len(reasons) == 0,
        "reject_reason": ";".join(reasons) if reasons else None,
        "max_temp_c": round(max_temp, 3),
        "sw_thermal_slowdown": sw_seen,
        "mean_power_w": round(mean_power, 3),
        "energy_j": round(energy_j, 6),
        "joules_per_token": round(j_per_tok, 6),
        "samples_count": len(samples),
    }


class ThermalMonitor:
    """Background polling wrapper capturing GPU telemetry during a single trial."""

    def __init__(
        self,
        *,
        interval_s: float = 0.2,
        sample_fn: Callable[[], GpuTelemetrySample] = query_local_nvidia_smi,
    ) -> None:
        self._interval_s = interval_s
        self._sample_fn = sample_fn
        self._stop = threading.Event()
        self._samples: list[GpuTelemetrySample] = []
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._samples.append(self._sample_fn())
            except BaseException as exc:  # pragma: no cover
                self._error = exc
                return
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._samples.clear()
        self._error = None
        self._stop.clear()
        self._samples.append(self._sample_fn())
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[GpuTelemetrySample]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._error is not None:
            raise RuntimeError(f"thermal monitor failed: {self._error}") from self._error
        return list(self._samples)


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


def _assert_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


def dump_strict_json(payload: dict[str, Any], *, compact: bool = False) -> str:
    """Serialize payload as strict RFC 8259 JSON (no NaN/Infinity permitted)."""
    _assert_finite(payload)
    if compact:
        return json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def deterministic_prompt_ids(seq_len: int, vocab_size: int = 256) -> list[int]:
    """Deterministic prompt token IDs shared identically across all benchmark arms."""
    if seq_len <= 0:
        raise ValueError("seq_len must be > 0")
    return [(i * 13 + 7) % vocab_size for i in range(seq_len)]


def _transformers_major(transformers_mod: Any) -> int:
    ver = str(getattr(transformers_mod, "__version__", "4.0.0"))
    head = ver.split(".", 1)[0]
    digits = "".join(ch for ch in head if ch.isdigit())
    return int(digits) if digits else 4


def _from_pretrained_kwargs(transformers_mod: Any, dtype: Any) -> dict[str, Any]:
    if _transformers_major(transformers_mod) >= 5:
        return {"dtype": dtype}
    return {"torch_dtype": dtype}


def _forward_cache_kwargs(model: Any, cache_obj: Any | None) -> dict[str, Any]:
    params = inspect.signature(model.forward).parameters
    key = "cache" if "cache" in params else "past_key_values"
    return {key: cache_obj} if cache_obj is not None else {}


def _extract_output_cache(out: Any) -> Any:
    cache_obj = getattr(out, "cache", None)
    if cache_obj is not None:
        return cache_obj
    return out.past_key_values


def _load_and_warmup_gpu_model(
    model_path: str,
    *,
    warmup_seq_len: int = 32,
) -> tuple[Any, Any, dict[str, float]]:
    """Load FP16 model onto CUDA and run 1 tiny warmup BEFORE cooldown/thermal window."""
    import torch
    import transformers

    t_load0 = time.perf_counter()
    kw = _from_pretrained_kwargs(transformers, torch.float16)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_path, **kw).to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    t_warm0 = time.perf_counter()
    w_ids = deterministic_prompt_ids(warmup_seq_len, int(model.config.vocab_size))
    w_t = torch.tensor([w_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        w_out = model(input_ids=w_t, use_cache=True)
        w_past = _extract_output_cache(w_out)
        w_tok = torch.argmax(w_out.logits[0, -1]).view(1, 1)
        for _ in range(2):
            w_out = model(input_ids=w_tok, use_cache=True, **_forward_cache_kwargs(model, w_past))
            w_past = _extract_output_cache(w_out)
            w_tok = torch.argmax(w_out.logits[0, -1]).view(1, 1)
    torch.cuda.synchronize()
    del w_out, w_past, w_tok, w_t
    torch.cuda.empty_cache()
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0
    return torch, model, {
        "model_load_ms": round(load_ms, 4),
        "warmup_ms": round(warmup_ms, 4),
    }


def run_with_thermal_guard(
    trial_fn: Callable[[], dict[str, Any]],
    *,
    target_c: float = THERMAL_TARGET_C,
    reject_temp_c: float = THERMAL_REJECT_C,
    max_retries: int = DEFAULT_MAX_THERMAL_RETRIES,
    poll_s: float = 0.2,
    cool_poll_s: float = 1.0,
    cool_max_wait_s: float = 180.0,
    sample_fn: Callable[[], GpuTelemetrySample] = query_local_nvidia_smi,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Execute ``trial_fn`` under ``cool_p8`` + thermal-purity reject/retry guard."""
    rejected: list[dict[str, Any]] = []
    for attempt in range(1, max_retries + 2):
        cool_info = cool_p8(
            target_c=target_c,
            poll_s=cool_poll_s,
            max_wait_s=cool_max_wait_s,
            sample_fn=sample_fn,
            sleep_fn=sleep_fn,
        )
        mon = ThermalMonitor(interval_s=poll_s, sample_fn=sample_fn)
        mon.start()
        t0 = time.monotonic()
        try:
            metrics = trial_fn()
        finally:
            samples = mon.stop()
        wall_s = max(0.0, time.monotonic() - t0)
        tokens_gen = int(len(metrics.get("tokens_generated", [])))
        purity = evaluate_thermal_purity(
            samples,
            reject_temp_c=reject_temp_c,
            tokens_generated=tokens_gen,
            fallback_duration_s=wall_s,
        )
        thermal_block = {
            **cool_info,
            **purity,
            "attempt": attempt,
            "rejected_attempts": list(rejected),
        }
        if purity["pure"]:
            out = dict(metrics)
            out["status"] = "ok"
            out["thermal"] = thermal_block
            return out
        rejected.append(
            {
                "attempt": attempt,
                "max_temp_c": purity["max_temp_c"],
                "sw_thermal_slowdown": purity["sw_thermal_slowdown"],
                "reject_reason": purity["reject_reason"],
            }
        )
    return {
        "status": "thermal_rejected",
        "thermal": {
            "pure": False,
            "reject_reason": "max_thermal_retries_exhausted",
            "attempt": max_retries + 1,
            "rejected_attempts": rejected,
        },
    }


def _compute_timing_summary(
    *,
    prefill_ms: float,
    encode_ms: float,
    transfer_ms: float,
    decode_kv_ms: float,
    itl_ms: list[float],
    tokens_generated: list[int],
) -> dict[str, Any]:
    first_step_ms = itl_ms[0] if itl_ms else 0.0
    ttft_ms = prefill_ms + encode_ms + transfer_ms + decode_kv_ms + first_step_ms
    decode_only_ms = max(sum(itl_ms), 1e-6)
    e2e_ms = max(prefill_ms + encode_ms + transfer_ms + decode_kv_ms + sum(itl_ms), 1e-6)
    n_tok = len(tokens_generated)
    tail_itl = itl_ms[1:] if len(itl_ms) > 1 else itl_ms
    return {
        "ttft_ms": round(ttft_ms, 4),
        "itl_ms_p50": round(percentile(tail_itl, 50.0), 4),
        "itl_ms_p95": round(percentile(tail_itl, 95.0), 4),
        "itl_ms_p99": round(percentile(tail_itl, 99.0), 4),
        "decode_total_ms": round(decode_only_ms, 4),
        "decode_tok_s": round((n_tok / decode_only_ms) * 1000.0, 4),
        "end_to_end_tok_s": round((n_tok / e2e_ms) * 1000.0, 4),
    }


def _greedy_match_fields(
    tokens: list[int],
    baseline_tokens: list[int] | None,
    baseline_ref: str | None,
) -> dict[str, Any]:
    if baseline_tokens is None:
        return {
            "baseline_arm_ref": baseline_ref,
            "greedy_match_count": len(tokens),
            "greedy_total": len(tokens),
            "greedy_match_exact": True,
        }
    matched = sum(
        1 for a, b in zip(tokens, baseline_tokens, strict=False) if a == b
    )
    exact = tokens == baseline_tokens
    return {
        "baseline_arm_ref": baseline_ref,
        "greedy_match_count": matched,
        "greedy_total": len(baseline_tokens),
        "greedy_match_exact": exact,
    }


def _run_mock_single(
    seq_len: int,
    gen_len: int,
    *,
    profile: ModelProfile = ModelProfile.TINY,
) -> dict[str, Any]:
    shape = profile.shape(seq_len)
    model = MockQwen3Model(shape)
    ids = deterministic_prompt_ids(seq_len, model.vocab_size)
    t0 = time.perf_counter()
    kv, first_tok = model.prefill(ids)
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    tokens: list[int] = [first_tok]
    itl_ms: list[float] = [0.0]
    cur = first_tok
    for _ in range(gen_len - 1):
        ts = time.perf_counter()
        cur = model.step_logits_argmax(kv.keys, kv.values, cur)
        itl_ms.append((time.perf_counter() - ts) * 1000.0)
        tokens.append(cur)
    timing = _compute_timing_summary(
        prefill_ms=prefill_ms,
        encode_ms=0.0,
        transfer_ms=0.0,
        decode_kv_ms=0.0,
        itl_ms=itl_ms,
        tokens_generated=tokens,
    )
    return {
        "encoding": "fp16",
        "transport": "none",
        "seq_len": seq_len,
        "gen_len": gen_len,
        "max_frame_bytes": DEFAULT_MAX_FRAME_BYTES,
        "chunk_count": 0,
        "dense_bytes": shape.dense_bytes(),
        "wire_bytes": 0,
        "compression_ratio": 1.0,
        "prefill_ms": round(prefill_ms, 4),
        "encode_ms": 0.0,
        "transfer_ms": 0.0,
        "crc32c_ms": 0.0,
        "decode_kv_ms": 0.0,
        "throughput_gbps": 0.0,
        "crc32c_ok": True,
        "chunk_crc32c_hexes": [],
        "tokens_generated": tokens,
        **timing,
    }


def _run_mock_disagg_tcp(
    seq_len: int,
    gen_len: int,
    encoding: str,
    *,
    profile: ModelProfile = ModelProfile.TINY,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> dict[str, Any]:
    shape = profile.shape(seq_len)
    model = MockQwen3Model(shape)
    ids = deterministic_prompt_ids(seq_len, model.vocab_size)
    enc = KvEncoding.parse(encoding)
    listener, port = TcpZeroCopyTransport.listen_and_accept("127.0.0.1", 0)
    captured: dict[str, Any] = {}
    errors: list[BaseException] = []

    def _srv() -> None:
        try:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(conn, max_frame_bytes=max_frame_bytes) as srv:
                worker = DecodeWorker(srv, model_id=profile.value)
                itl_ms: list[float] = []
                req_id, _hdr, cache, dec_kv_ms, rec = worker.recv_and_reconstruct()
                kv_t = cache.to_kv_tensors()
                tokens: list[int] = []
                cur = ids[-1]
                for _step in range(gen_len):
                    t_s = time.perf_counter()
                    cur = model.step_logits_argmax(kv_t.keys, kv_t.values, cur)
                    itl_ms.append((time.perf_counter() - t_s) * 1000.0)
                    tokens.append(cur)
                captured["res"] = (req_id, dec_kv_ms, rec, tokens, itl_ms)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            listener.close()

    t = threading.Thread(target=_srv, daemon=True)
    t.start()
    with TcpZeroCopyTransport.connect(
        "127.0.0.1", port, max_frame_bytes=max_frame_bytes
    ) as cli:
        p_worker = PrefillWorker(
            cli,
            model_id=profile.value,
            encoding=enc,
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.CRC32C,
            max_frame_bytes=max_frame_bytes,
        )
        p_res = p_worker.run_prefill_and_send(
            f"mock-{enc.cli_name}-s{seq_len}",
            ids,
            mock_model=model,
        )
    t.join(timeout=30.0)
    if errors:
        raise errors[0]

    _req_id, dec_kv_ms, recv_rec, tokens, itl_ms = captured["res"]
    timing = _compute_timing_summary(
        prefill_ms=p_res.prefill_ms,
        encode_ms=p_res.encode_ms,
        transfer_ms=recv_rec.transfer_ms,
        decode_kv_ms=dec_kv_ms,
        itl_ms=itl_ms,
        tokens_generated=tokens,
    )
    return {
        "encoding": enc.cli_name,
        "transport": TransportKind.TCP_ZEROCOPY.value,
        "seq_len": seq_len,
        "gen_len": gen_len,
        "max_frame_bytes": max_frame_bytes,
        "chunk_count": recv_rec.chunk_count,
        "dense_bytes": p_res.dense_bytes,
        "wire_bytes": recv_rec.wire_bytes,
        "compression_ratio": round(p_res.compression_ratio, 4),
        "prefill_ms": round(p_res.prefill_ms, 4),
        "encode_ms": round(p_res.encode_ms, 4),
        "transfer_ms": round(recv_rec.transfer_ms, 4),
        "crc32c_ms": round(recv_rec.crc32c_ms, 4),
        "decode_kv_ms": round(dec_kv_ms, 4),
        "throughput_gbps": round(recv_rec.throughput_gbps, 4),
        "crc32c_ok": bool(recv_rec.crc32c_ok and recv_rec.crc32c_hex == p_res.receipt.crc32c_hex),
        "chunk_crc32c_hexes": list(recv_rec.chunk_crc32c_hexes),
        "tokens_generated": tokens,
        **timing,
    }


def _check_roce_preflight_remote(
    *,
    src_ssh: str,
    src_roce_ip: str,
    dst_roce_ip: str,
    ib_dev: str,
    helper_bin: str,
) -> tuple[bool, str]:
    """Read-only remote check confirming direct RDMA routing & helper presence (no GPU)."""
    script = (
        f"set -e; "
        f"dev_net=$(basename $(readlink -f /sys/class/infiniband/{shlex.quote(ib_dev)}"
        f"/device/net/* | head -n1)); "
        f"route=$(ip route get {shlex.quote(dst_roce_ip)}); "
        f"echo ROUTE=$route NETDEV=$dev_net; "
        f"case \"$route\" in *\"dev $dev_net\"*) ;; *) echo ROUTE_MISMATCH; exit 2;; esac; "
        f"state=$(cat /sys/class/infiniband/{shlex.quote(ib_dev)}/ports/1/state); "
        f"echo STATE=$state MEMLOCK=$(ulimit -l); "
        f"case \"$state\" in *ACTIVE*) ;; *) echo PORT_DOWN; exit 3;; esac; "
        f"if [ -z {shlex.quote(helper_bin)} ] || [ ! -x {shlex.quote(helper_bin)} ]; then "
        f"echo HELPER_MISSING; exit 4; fi; "
        f"ping -c 1 -W 1 -I {shlex.quote(src_roce_ip)} {shlex.quote(dst_roce_ip)} >/dev/null; "
        f"echo OK"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", src_ssh, script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    detail = (proc.stdout + " " + proc.stderr).strip().replace("\n", " | ")
    return proc.returncode == 0, detail


def _build_dry_run_report(
    args: argparse.Namespace,
    matrix: list[ArmSpec],
) -> dict[str, Any]:
    """Build complete offline dry-run plan showing exact <=256 MiB chunk sizing."""
    profile = ModelProfile.parse(args.profile)
    chunk_plans: dict[str, Any] = {}
    for s in args.seq_lens:
        shape = profile.shape(s)
        for enc_name in ("fp16", "k8v4", "k4v4_l01"):
            enc = KvEncoding.parse(enc_name)
            plan = plan_kv_chunks(shape, enc, max_frame_bytes=args.max_frame_bytes)
            per_chunk_bytes = [
                KvShape(count, shape.num_kv_heads, shape.head_dim, s)
                .layout(
                    enc,
                    fp16_k_layers=local_fp16
                    if enc is KvEncoding.ROTATED_K4V4_L01_FP16
                    else None,
                )
                .total_frame_len
                for (_start, count, local_fp16) in plan
            ]
            assert all(b <= args.max_frame_bytes for b in per_chunk_bytes)
            chunk_plans[f"{enc_name}_s{s}"] = {
                "dense_mib": round(shape.dense_bytes() / (1024.0 * 1024.0), 3),
                "chunk_count": len(plan),
                "chunks": [
                    {
                        "layer_start": st,
                        "layer_count": cnt,
                        "local_fp16_k_layers": lf,
                        "frame_bytes": fb,
                        "frame_mib": round(fb / (1024.0 * 1024.0), 4),
                    }
                    for (st, cnt, lf), fb in zip(plan, per_chunk_bytes, strict=True)
                ],
                "all_chunks_within_cap": True,
            }
    return {
        "schema": "fabric.dual_t4_matrix.v1",
        "mode": "dry_run",
        "gpu_touched": False,
        "model_profile": profile.value,
        "seq_lens": list(args.seq_lens),
        "gen_len": args.gen_len,
        "max_frame_bytes": args.max_frame_bytes,
        "max_decoded_bytes": args.max_decoded_bytes,
        "thermal_guard": {
            "cool_target_c": args.thermal_target_c,
            "cool_pstate": "P8",
            "reject_temp_c": args.thermal_reject_c,
            "reject_sw_thermal_slowdown": True,
            "max_retries": args.max_thermal_retries,
        },
        "roce_zero_silent_fallback": True,
        "chunk_plans": chunk_plans,
        "arms": [asdict(a) for a in matrix],
    }


def _run_mock_cpu_report(
    args: argparse.Namespace,
    matrix: list[ArmSpec],
) -> dict[str, Any]:
    """Execute full CPU-only mock validation of matrix, thermal guard, and RoCE fail-closed."""
    # Use tiny model & small seq_lens for fast CPU execution while reporting full plan.
    mock_seq_lens = (64, 128)
    mock_gen_len = min(args.gen_len, 8)
    mock_cap = 256 * 1024  # force multi-chunking on mock S=128 FP16 (256 KiB + 192 B > 256 KiB)
    profile = ModelProfile.TINY

    def _stub_sample() -> GpuTelemetrySample:
        return GpuTelemetrySample(
            timestamp_s=time.monotonic(),
            temp_c=42.0,
            pstate="P8",
            throttle_mask=0,
            sw_thermal_slowdown=False,
            power_w=12.5,
        )

    results: list[dict[str, Any]] = []
    baselines: dict[tuple[str, int], list[int]] = {}
    for arm in matrix:
        for seq_len in mock_seq_lens:
            for enc in arm.encodings:
                if arm.transport == TransportKind.ROCEV2.value:
                    # Prove fail-closed RoCE behavior: NEVER falls back to TCP.
                    try:
                        RoceV2Transport(RoceConfig(ib_dev="nonexistent_roce0"))
                        reason = "unexpected_roce_ready"
                    except RoceUnavailableError as exc:
                        reason = str(exc)
                    results.append(
                        {
                            "arm_id": arm.arm_id,
                            "control": arm.control,
                            "transport": arm.transport,
                            "encoding": enc,
                            "seq_len": seq_len,
                            "gen_len": mock_gen_len,
                            "status": STATUS_ROCE_BLOCKED,
                            "reason": reason,
                        }
                    )
                    continue

                if arm.mode == "single":
                    trial = run_with_thermal_guard(
                        functools.partial(
                            _run_mock_single,
                            seq_len,
                            mock_gen_len,
                            profile=profile,
                        ),
                        target_c=args.thermal_target_c,
                        reject_temp_c=args.thermal_reject_c,
                        max_retries=args.max_thermal_retries,
                        poll_s=0.05,
                        cool_poll_s=0.05,
                        sample_fn=_stub_sample,
                    )
                    baselines[(arm.prefill_node, seq_len)] = list(
                        trial["tokens_generated"]
                    )
                    trial.update(
                        _greedy_match_fields(
                            trial["tokens_generated"],
                            baselines.get(("node_a", seq_len)),
                            "arm1a_single_node_a",
                        )
                    )
                    results.append(
                        {"arm_id": arm.arm_id, "control": arm.control, **trial}
                    )
                elif arm.mode == "dual_independent":
                    t_wall0 = time.perf_counter()
                    box: dict[str, dict[str, Any]] = {}

                    def _run_side(
                        side: str,
                        s: int = seq_len,
                        target_box: dict[str, dict[str, Any]] = box,
                    ) -> None:
                        target_box[side] = run_with_thermal_guard(
                            functools.partial(
                                _run_mock_single,
                                s,
                                mock_gen_len,
                                profile=profile,
                            ),
                            target_c=args.thermal_target_c,
                            reject_temp_c=args.thermal_reject_c,
                            max_retries=args.max_thermal_retries,
                            poll_s=0.05,
                            cool_poll_s=0.05,
                            sample_fn=_stub_sample,
                        )

                    ta = threading.Thread(target=_run_side, args=("node_a",))
                    tb = threading.Thread(target=_run_side, args=("node_b",))
                    ta.start()
                    tb.start()
                    ta.join(timeout=30.0)
                    tb.join(timeout=30.0)
                    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
                    na, nb = box["node_a"], box["node_b"]
                    tot_toks = len(na["tokens_generated"]) + len(nb["tokens_generated"])
                    comb_e = float(na["thermal"]["energy_j"]) + float(nb["thermal"]["energy_j"])
                    results.append(
                        {
                            "arm_id": arm.arm_id,
                            "control": arm.control,
                            "status": "ok",
                            "transport": "none",
                            "encoding": enc,
                            "seq_len": seq_len,
                            "gen_len": mock_gen_len,
                            "combined_end_to_end_tok_s": round(tot_toks / wall_s, 4),
                            "combined_energy_j": round(comb_e, 6),
                            "combined_joules_per_token": round(comb_e / tot_toks, 6),
                            "node_a": na,
                            "node_b": nb,
                        }
                    )
                else:
                    trial = run_with_thermal_guard(
                        functools.partial(
                            _run_mock_disagg_tcp,
                            seq_len,
                            mock_gen_len,
                            enc,
                            profile=profile,
                            max_frame_bytes=mock_cap,
                        ),
                        target_c=args.thermal_target_c,
                        reject_temp_c=args.thermal_reject_c,
                        max_retries=args.max_thermal_retries,
                        poll_s=0.05,
                        cool_poll_s=0.05,
                        sample_fn=_stub_sample,
                    )
                    base_key = (arm.prefill_node, seq_len)
                    ref_name = (
                        "arm1a_single_node_a"
                        if arm.prefill_node == "node_a"
                        else "arm1b_single_node_b"
                    )
                    trial.update(
                        _greedy_match_fields(
                            trial["tokens_generated"],
                            baselines.get(base_key),
                            ref_name,
                        )
                    )
                    results.append(
                        {"arm_id": arm.arm_id, "control": arm.control, **trial}
                    )

    return {
        "schema": "fabric.dual_t4_matrix.v1",
        "mode": "mock_cpu",
        "gpu_touched": False,
        "mock_profile": profile.value,
        "mock_seq_lens": list(mock_seq_lens),
        "mock_chunk_cap_bytes": mock_cap,
        "production_max_frame_bytes": args.max_frame_bytes,
        "roce_zero_silent_fallback": True,
        "results": results,
    }


def _run_warm_monitored_trial(
    pre_cool_info: dict[str, Any],
    trial_fn: Callable[[], dict[str, Any]],
    *,
    reject_temp_c: float = THERMAL_REJECT_C,
    poll_s: float = 0.2,
    sample_fn: Callable[[], GpuTelemetrySample] = query_local_nvidia_smi,
) -> dict[str, Any]:
    """Run one warm inference trial under ``ThermalMonitor`` (model already loaded).

    ``pre_cool_info`` MUST be captured via ``cool_p8`` *before* creating the CUDA
    context, because Tesla T4 drivers keep GPUs in ``P0`` while a CUDA context is open.
    """
    mon = ThermalMonitor(interval_s=poll_s, sample_fn=sample_fn)
    mon.start()
    t0 = time.monotonic()
    try:
        metrics = trial_fn()
    finally:
        samples = mon.stop()
    wall_s = max(0.0, time.monotonic() - t0)
    tokens_gen = int(len(metrics.get("tokens_generated", [])))
    purity = evaluate_thermal_purity(
        samples,
        reject_temp_c=reject_temp_c,
        tokens_generated=tokens_gen,
        fallback_duration_s=wall_s,
    )
    out = dict(metrics)
    out["status"] = "ok" if purity["pure"] else "thermal_rejected"
    out["thermal"] = {
        **pre_cool_info,
        **purity,
        "attempt": 1,
        "rejected_attempts": (
            []
            if purity["pure"]
            else [
                {
                    "attempt": 1,
                    "max_temp_c": purity["max_temp_c"],
                    "sw_thermal_slowdown": purity["sw_thermal_slowdown"],
                    "reject_reason": purity["reject_reason"],
                }
            ]
        ),
    }
    return out


def _worker_single_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run one live Single-T4 FP16 prefill+decode trial (live GPU mode ONLY).

    Runs ``cool_p8`` while NO CUDA context exists (true P8 idle), then loads
    the model and executes a tiny warmup pass strictly BEFORE
    ``ThermalMonitor.start()`` so load/compile overhead never contaminates
    TTFT, ITL, or ``J/tok``.
    """
    pre_cool = cool_p8(target_c=args.thermal_target_c, max_wait_s=240.0)
    torch, model, prep = _load_and_warmup_gpu_model(args.model_path)
    ids = deterministic_prompt_ids(args.seq_len, int(model.config.vocab_size))
    tokens_t = torch.tensor([ids], dtype=torch.long, device="cuda")

    def _run() -> dict[str, Any]:
        torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=tokens_t, use_cache=True)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0
        past = _extract_output_cache(out)
        tok = int(torch.argmax(out.logits[0, -1]).item())
        generated = [tok]
        itl_ms = [0.0]
        cur = torch.tensor([[tok]], dtype=torch.long, device="cuda")
        with torch.no_grad():
            for _ in range(args.gen_len - 1):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                out = model(
                    input_ids=cur,
                    use_cache=True,
                    **_forward_cache_kwargs(model, past),
                )
                torch.cuda.synchronize()
                itl_ms.append((time.perf_counter() - ts) * 1000.0)
                past = _extract_output_cache(out)
                tok = int(torch.argmax(out.logits[0, -1]).item())
                generated.append(tok)
                cur = torch.tensor([[tok]], dtype=torch.long, device="cuda")
        del out, past, cur
        timing = _compute_timing_summary(
            prefill_ms=prefill_ms,
            encode_ms=0.0,
            transfer_ms=0.0,
            decode_kv_ms=0.0,
            itl_ms=itl_ms,
            tokens_generated=generated,
        )
        return {
            "encoding": "fp16",
            "transport": "none",
            "seq_len": args.seq_len,
            "gen_len": args.gen_len,
            "max_frame_bytes": args.max_frame_bytes,
            "chunk_count": 0,
            "dense_bytes": 0,
            "wire_bytes": 0,
            "compression_ratio": 1.0,
            "prefill_ms": round(prefill_ms, 4),
            "encode_ms": 0.0,
            "transfer_ms": 0.0,
            "crc32c_ms": 0.0,
            "decode_kv_ms": 0.0,
            "throughput_gbps": 0.0,
            "crc32c_ok": True,
            "chunk_crc32c_hexes": [],
            "tokens_generated": generated,
            **prep,
            **timing,
        }

    return _run_warm_monitored_trial(
        pre_cool,
        _run,
        reject_temp_c=args.thermal_reject_c,
    )


def _worker_prefill_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run one live GPU prefill + MAGKV02 encode + send (live GPU mode ONLY).

    Runs ``cool_p8`` before opening CUDA, then loads + warms model strictly
    BEFORE ``ThermalMonitor.start()``. After sending KV frames/chunks, sends a
    tiny length-prefixed JSON handoff carrying ``first_token_id``, ``prefill_ms``,
    and ``encode_ms`` over the same socket so decode matches Single-T4 exactly.
    """
    host, port_s = args.connect.rsplit(":", 1)
    port = int(port_s)
    kind = TransportKind.parse(args.transport)
    if kind is TransportKind.ROCEV2:
        raise RoceUnavailableError(
            "native MAGKV02 RC-QP RoCEv2 live worker requires RoCE helper transport; "
            "refusing silent TCP fallback"
        )
    pre_cool = cool_p8(target_c=args.thermal_target_c, max_wait_s=240.0)
    torch, model, prep = _load_and_warmup_gpu_model(args.model_path)
    use_gpu_codec = args.codec_device != "cpu"
    staging_buf = None
    if use_gpu_codec:
        from fabric.kv_codec_gpu import warmup_gpu_codec

        staging_buf, codec_warm_ms = warmup_gpu_codec(
            device=args.codec_device,
            backend=args.codec_backend,
            head_dim=int(model.config.head_dim),
            staging_bytes=args.max_frame_bytes,
        )
        prep["codec_warmup_ms"] = round(codec_warm_ms, 4)
    ids = deterministic_prompt_ids(args.seq_len, int(model.config.vocab_size))
    tokens_t = torch.tensor([ids], dtype=torch.long, device="cuda")

    def _run() -> dict[str, Any]:
        torch.cuda.synchronize()
        t_p0 = time.perf_counter()
        with torch.no_grad():
            out = model(input_ids=tokens_t, use_cache=True)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0
        first_tok = int(torch.argmax(out.logits[0, -1]).item())
        enc_quant_ms = 0.0
        enc_d2h_ms = 0.0
        enc_crc_ms = 0.0
        used_backend = "cpu_numpy"
        if use_gpu_codec:
            from fabric.kv_codec_gpu import extract_kv_tensors_gpu, send_kv_gpu

            gpu_kv = extract_kv_tensors_gpu(_extract_output_cache(out), device=args.codec_device)
            dense_bytes = gpu_kv.shape.dense_bytes()
            del out
            with TcpZeroCopyTransport.connect(
                host,
                port,
                max_frame_bytes=args.max_frame_bytes,
                io_timeout_s=180.0,
            ) as tr:
                assert isinstance(tr, TcpZeroCopyTransport)
                receipt, enc_timing, chunk_count, wire_bytes = send_kv_gpu(
                    tr,
                    args.request_id,
                    gpu_kv.keys,
                    gpu_kv.values,
                    args.encoding,
                    model_id=args.profile,
                    wire_version=SCHEMA_V2,
                    checksum_mode=ChecksumMode.CRC32C,
                    max_frame_bytes=args.max_frame_bytes,
                    backend=args.codec_backend,
                    staging_buffer=staging_buf,
                )
                enc_quant_ms = enc_timing.quant_ms
                enc_d2h_ms = enc_timing.d2h_pack_ms
                enc_crc_ms = enc_timing.crc32c_ms
                used_backend = enc_timing.backend
                encode_ms = enc_timing.total_ms
                _send_len_json(
                    tr._sock,
                    {
                        "first_token_id": first_tok,
                        "prefill_ms": round(prefill_ms, 4),
                        "encode_ms": round(encode_ms, 4),
                        "encode_quant_ms": round(enc_quant_ms, 4),
                        "encode_d2h_ms": round(enc_d2h_ms, 4),
                        "encode_crc32c_ms": round(enc_crc_ms, 4),
                        "codec_backend": used_backend,
                    },
                    deadline=time.monotonic() + 30.0,
                )
            return {
                "request_id": args.request_id,
                "encoding": KvEncoding.parse(args.encoding).cli_name,
                "codec_device": args.codec_device,
                "codec_backend": used_backend,
                "dense_bytes": dense_bytes,
                "wire_bytes": wire_bytes,
                "compression_ratio": round(dense_bytes / wire_bytes, 4),
                "prefill_ms": round(prefill_ms, 4),
                "encode_ms": round(encode_ms, 4),
                "encode_quant_ms": round(enc_quant_ms, 4),
                "encode_d2h_ms": round(enc_d2h_ms, 4),
                "encode_crc32c_ms": round(enc_crc_ms, 4),
                "transfer_ms": round(receipt.transfer_ms, 4),
                "crc32c_ms": round(receipt.crc32c_ms, 4),
                "throughput_gbps": round(receipt.throughput_gbps, 4),
                "crc32c_hex": receipt.crc32c_hex,
                "chunk_crc32c_hexes": list(receipt.chunk_crc32c_hexes),
                "chunk_count": chunk_count,
                "tokens_generated": [first_tok],
                **prep,
            }

        kv = extract_kv_from_cache(_extract_output_cache(out))
        del out
        with TcpZeroCopyTransport.connect(
            host,
            port,
            max_frame_bytes=args.max_frame_bytes,
            io_timeout_s=180.0,
        ) as tr:
            assert isinstance(tr, TcpZeroCopyTransport)
            worker = PrefillWorker(
                tr,
                model_id=args.profile,
                encoding=args.encoding,
                wire_version=SCHEMA_V2,
                checksum_mode=ChecksumMode.CRC32C,
                max_frame_bytes=args.max_frame_bytes,
            )
            p_res = worker.export_and_send(
                args.request_id,
                kv,
                prefill_ms=prefill_ms,
                first_token_id=first_tok,
            )
            # Send exact first generated token & upstream timings so decode continues at pos S.
            _send_len_json(
                tr._sock,
                {
                    "first_token_id": first_tok,
                    "prefill_ms": round(p_res.prefill_ms, 4),
                    "encode_ms": round(p_res.encode_ms, 4),
                },
                deadline=time.monotonic() + 30.0,
            )
        return {
            "request_id": p_res.request_id,
            "encoding": p_res.encoding,
            "codec_device": "cpu",
            "codec_backend": used_backend,
            "dense_bytes": p_res.dense_bytes,
            "wire_bytes": p_res.wire_bytes,
            "compression_ratio": round(p_res.compression_ratio, 4),
            "prefill_ms": round(p_res.prefill_ms, 4),
            "encode_ms": round(p_res.encode_ms, 4),
            "encode_quant_ms": 0.0,
            "encode_d2h_ms": 0.0,
            "encode_crc32c_ms": 0.0,
            "transfer_ms": round(p_res.receipt.transfer_ms, 4),
            "crc32c_ms": round(p_res.receipt.crc32c_ms, 4),
            "throughput_gbps": round(p_res.receipt.throughput_gbps, 4),
            "crc32c_hex": p_res.receipt.crc32c_hex,
            "chunk_crc32c_hexes": list(p_res.receipt.chunk_crc32c_hexes),
            "chunk_count": p_res.chunk_count,
            "tokens_generated": [first_tok],
            **prep,
        }

    return _run_warm_monitored_trial(
        pre_cool,
        _run,
        reject_temp_c=args.thermal_reject_c,
    )


def _worker_decode_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run one live GPU KV receive + decode trial (live GPU mode ONLY).

    Runs ``cool_p8`` before opening CUDA, loads + warms model, then binds the
    listening socket so prefill connects only after Node B is warm.
    """
    host, port_s = args.bind.rsplit(":", 1)
    port = int(port_s)
    kind = TransportKind.parse(args.transport)
    if kind is TransportKind.ROCEV2:
        raise RoceUnavailableError(
            "native MAGKV02 RC-QP RoCEv2 live worker requires RoCE helper transport; "
            "refusing silent TCP fallback"
        )
    pre_cool = cool_p8(target_c=args.thermal_target_c, max_wait_s=240.0)
    torch, model, prep = _load_and_warmup_gpu_model(args.model_path)
    use_gpu_codec = args.codec_device != "cpu"
    if use_gpu_codec:
        from fabric.kv_codec_gpu import to_transformers_dynamic_cache_gpu, warmup_gpu_codec

        _stg, codec_warm_ms = warmup_gpu_codec(
            device=args.codec_device,
            backend=args.codec_backend,
            head_dim=int(model.config.head_dim),
            staging_bytes=0,
        )
        del _stg
        prep["codec_warmup_ms"] = round(codec_warm_ms, 4)

    listener, bound_port = TcpZeroCopyTransport.listen_and_accept(
        host, port, accept_timeout_s=240.0
    )
    print(json.dumps({"event": "listening", "host": host, "port": bound_port}), flush=True)

    def _run() -> dict[str, Any]:
        dec_h2d_ms = 0.0
        dec_dequant_ms = 0.0
        dec_wrap_ms = 0.0
        dec_backend = "cpu_numpy"
        with listener:
            conn, _ = listener.accept()
            with TcpZeroCopyTransport(
                conn,
                max_frame_bytes=args.max_frame_bytes,
                io_timeout_s=180.0,
            ) as tr:
                assert isinstance(tr, TcpZeroCopyTransport)
                if use_gpu_codec:
                    req_id, _hdr, gpu_kv, dec_kv_ms, rec, gpu_timing = tr.recv_snapshot_gpu(
                        device=args.codec_device,
                        backend=args.codec_backend,
                        max_decoded_bytes=args.max_decoded_bytes,
                    )
                    dec_h2d_ms = gpu_timing.h2d_ms
                    dec_dequant_ms = gpu_timing.dequant_ms
                    dec_backend = gpu_timing.backend
                else:
                    req_id, _hdr, tensors, dec_kv_ms, rec = tr.recv_snapshot(
                        max_decoded_bytes=args.max_decoded_bytes
                    )
                handoff = _recv_len_json(tr._sock, deadline=time.monotonic() + 30.0)
        first_tok = int(handoff["first_token_id"])
        prefill_ms = float(handoff.get("prefill_ms", 0.0))
        encode_ms = float(handoff.get("encode_ms", 0.0))
        t_wrap0 = time.perf_counter()
        if use_gpu_codec:
            past = to_transformers_dynamic_cache_gpu(gpu_kv)
        else:
            past = to_transformers_dynamic_cache(tensors, device="cuda")
        torch.cuda.synchronize()
        dec_wrap_ms = (time.perf_counter() - t_wrap0) * 1000.0
        dec_kv_total_ms = dec_kv_ms + dec_wrap_ms
        generated: list[int] = [first_tok]
        itl_ms: list[float] = [0.0]
        cur = torch.tensor([[first_tok]], dtype=torch.long, device="cuda")
        with torch.no_grad():
            for _ in range(args.gen_len - 1):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                out = model(
                    input_ids=cur,
                    use_cache=True,
                    **_forward_cache_kwargs(model, past),
                )
                torch.cuda.synchronize()
                itl_ms.append((time.perf_counter() - ts) * 1000.0)
                past = _extract_output_cache(out)
                tok = int(torch.argmax(out.logits[0, -1]).item())
                generated.append(tok)
                cur = torch.tensor([[tok]], dtype=torch.long, device="cuda")
        del out, past, cur
        timing = _compute_timing_summary(
            prefill_ms=prefill_ms,
            encode_ms=encode_ms,
            transfer_ms=rec.transfer_ms,
            decode_kv_ms=dec_kv_total_ms,
            itl_ms=itl_ms,
            tokens_generated=generated,
        )
        return {
            "request_id": req_id,
            "transport": rec.transport,
            "codec_device": args.codec_device if use_gpu_codec else "cpu",
            "codec_backend": dec_backend,
            "chunk_count": rec.chunk_count,
            "wire_bytes": rec.wire_bytes,
            "prefill_ms": round(prefill_ms, 4),
            "encode_ms": round(encode_ms, 4),
            "transfer_ms": round(rec.transfer_ms, 4),
            "crc32c_ms": round(rec.crc32c_ms, 4),
            "decode_kv_ms": round(dec_kv_total_ms, 4),
            "decode_h2d_ms": round(dec_h2d_ms, 4),
            "decode_dequant_ms": round(dec_dequant_ms, 4),
            "decode_wrap_ms": round(dec_wrap_ms, 4),
            "throughput_gbps": round(rec.throughput_gbps, 4),
            "crc32c_ok": rec.crc32c_ok,
            "crc32c_hex": rec.crc32c_hex,
            "chunk_crc32c_hexes": list(rec.chunk_crc32c_hexes),
            "tokens_generated": generated,
            **prep,
            **timing,
        }

    # Paired trials retry end-to-end in the orchestrator so the listener never gets reused closed.
    return _run_warm_monitored_trial(
        pre_cool,
        _run,
        reject_temp_c=args.thermal_reject_c,
    )


def _ssh_run_json(ssh_host: str, remote_cmd: list[str], *, timeout_s: int = 900) -> dict[str, Any]:
    cmd_str = " ".join(shlex.quote(tok) for tok in remote_cmd)
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_host, cmd_str],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"remote command failed on {ssh_host} ({proc.returncode}): {proc.stderr.strip()}"
        )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return dict(json.loads(lines[-1]))


def _run_live_orchestrator(
    args: argparse.Namespace,
    matrix: list[ArmSpec],
) -> dict[str, Any]:
    required = {
        "node_a_ssh": args.node_a_ssh,
        "node_b_ssh": args.node_b_ssh,
        "node_a_tcp_ip": args.node_a_tcp_ip,
        "node_b_tcp_ip": args.node_b_tcp_ip,
        "node_a_python": args.node_a_python,
        "node_b_python": args.node_b_python,
        "node_a_model": args.node_a_model,
        "node_b_model": args.node_b_model,
    }
    missing = [k for k, v in required.items() if not v]
    if missing:
        raise SystemExit(f"--live requires arguments: {', '.join(missing)}")

    node_cfg = {
        "node_a": {
            "ssh": args.node_a_ssh,
            "tcp_ip": args.node_a_tcp_ip,
            "roce_ip": args.node_a_roce_ip,
            "python": args.node_a_python,
            "model": args.node_a_model,
            "remote_dir": args.remote_dir,
        },
        "node_b": {
            "ssh": args.node_b_ssh,
            "tcp_ip": args.node_b_tcp_ip,
            "roce_ip": args.node_b_roce_ip,
            "python": args.node_b_python,
            "model": args.node_b_model,
            "remote_dir": args.remote_dir,
        },
    }

    roce_ready = False
    roce_diag = "roce_ips_not_configured"
    if args.node_a_roce_ip and args.node_b_roce_ip:
        ok_ab, diag_ab = _check_roce_preflight_remote(
            src_ssh=args.node_a_ssh,
            src_roce_ip=args.node_a_roce_ip,
            dst_roce_ip=args.node_b_roce_ip,
            ib_dev=args.ib_dev,
            helper_bin=args.roce_helper_bin,
        )
        ok_ba, diag_ba = _check_roce_preflight_remote(
            src_ssh=args.node_b_ssh,
            src_roce_ip=args.node_b_roce_ip,
            dst_roce_ip=args.node_a_roce_ip,
            ib_dev=args.ib_dev,
            helper_bin=args.roce_helper_bin,
        )
        roce_ready = ok_ab and ok_ba
        roce_diag = f"a->b({ok_ab}): {diag_ab} ; b->a({ok_ba}): {diag_ba}"

    def _remote_script(node: str) -> list[str]:
        cfg = node_cfg[node]
        return [cfg["python"], f"{cfg['remote_dir']}/scripts/run_live_dual_t4_fabric_bench.py"]

    results: list[dict[str, Any]] = []
    baselines: dict[tuple[str, int], list[int]] = {}
    for arm in matrix:
        for seq_len in arm.seq_lens:
            for enc in arm.encodings:
                if arm.transport == TransportKind.ROCEV2.value and not roce_ready:
                    results.append(
                        {
                            "arm_id": arm.arm_id,
                            "control": arm.control,
                            "transport": arm.transport,
                            "encoding": enc,
                            "seq_len": seq_len,
                            "gen_len": args.gen_len,
                            "status": STATUS_ROCE_BLOCKED,
                            "reason": roce_diag,
                        }
                    )
                    continue

                if arm.mode == "single":
                    node = arm.prefill_node
                    cfg = node_cfg[node]
                    res = _ssh_run_json(
                        cfg["ssh"],
                        [
                            *_remote_script(node),
                            "--worker-mode",
                            "single",
                            "--model-path",
                            cfg["model"],
                            "--seq-len",
                            str(seq_len),
                            "--gen-len",
                            str(args.gen_len),
                            "--max-frame-bytes",
                            str(args.max_frame_bytes),
                            "--thermal-target-c",
                            str(args.thermal_target_c),
                            "--thermal-reject-c",
                            str(args.thermal_reject_c),
                            "--max-thermal-retries",
                            str(args.max_thermal_retries),
                        ],
                    )
                    if res.get("status") == "ok":
                        baselines[(node, seq_len)] = list(res["tokens_generated"])
                        res.update(
                            _greedy_match_fields(
                                res["tokens_generated"],
                                baselines.get(("node_a", seq_len)),
                                "arm1a_single_node_a",
                            )
                        )
                    results.append({"arm_id": arm.arm_id, "control": arm.control, **res})
                elif arm.mode == "dual_independent":
                    t_wall0 = time.perf_counter()
                    box: dict[str, dict[str, Any]] = {}

                    def _side(
                        n: str,
                        s: int = seq_len,
                        target_box: dict[str, dict[str, Any]] = box,
                    ) -> None:
                        c = node_cfg[n]
                        target_box[n] = _ssh_run_json(
                            c["ssh"],
                            [
                                *_remote_script(n),
                                "--worker-mode",
                                "single",
                                "--model-path",
                                c["model"],
                                "--seq-len",
                                str(s),
                                "--gen-len",
                                str(args.gen_len),
                                "--max-frame-bytes",
                                str(args.max_frame_bytes),
                                "--thermal-target-c",
                                str(args.thermal_target_c),
                                "--thermal-reject-c",
                                str(args.thermal_reject_c),
                                "--max-thermal-retries",
                                str(args.max_thermal_retries),
                            ],
                        )

                    ta = threading.Thread(target=_side, args=("node_a",))
                    tb = threading.Thread(target=_side, args=("node_b",))
                    ta.start()
                    tb.start()
                    ta.join(timeout=960)
                    tb.join(timeout=960)
                    wall_s = max(time.perf_counter() - t_wall0, 1e-6)
                    na, nb = box["node_a"], box["node_b"]
                    ok = na.get("status") == "ok" and nb.get("status") == "ok"
                    tot_toks = (
                        len(na.get("tokens_generated", []))
                        + len(nb.get("tokens_generated", []))
                    )
                    comb_e = float(na.get("thermal", {}).get("energy_j", 0.0)) + float(
                        nb.get("thermal", {}).get("energy_j", 0.0)
                    )
                    steady_comb = float(na.get("end_to_end_tok_s", 0.0)) + float(
                        nb.get("end_to_end_tok_s", 0.0)
                    )
                    results.append(
                        {
                            "arm_id": arm.arm_id,
                            "control": arm.control,
                            "status": "ok" if ok else "thermal_rejected",
                            "transport": "none",
                            "encoding": enc,
                            "seq_len": seq_len,
                            "gen_len": args.gen_len,
                            "combined_end_to_end_tok_s": round(tot_toks / wall_s, 4),
                            "steady_state_combined_tok_s": round(steady_comb, 4),
                            "combined_energy_j": round(comb_e, 6),
                            "combined_joules_per_token": (
                                round(comb_e / tot_toks, 6) if tot_toks else 0.0
                            ),
                            "node_a": na,
                            "node_b": nb,
                        }
                    )
                else:
                    p_cfg = node_cfg[arm.prefill_node]
                    d_cfg = node_cfg[arm.decode_node]
                    bind_ip = (
                        d_cfg["roce_ip"]
                        if arm.transport == TransportKind.ROCEV2.value
                        else d_cfg["tcp_ip"]
                    )
                    req_id = f"{arm.arm_id}-{enc}-s{seq_len}"
                    rejected_paired: list[dict[str, Any]] = []
                    p_res: dict[str, Any] = {}
                    d_res: dict[str, Any] = {}
                    for attempt in range(1, args.max_thermal_retries + 2):
                        dec_cmd = [
                            "ssh",
                            "-o",
                            "BatchMode=yes",
                            "-o",
                            "ConnectTimeout=10",
                            d_cfg["ssh"],
                            " ".join(
                                shlex.quote(tok)
                                for tok in [
                                    *_remote_script(arm.decode_node),
                                    "--worker-mode",
                                    "decode",
                                    "--bind",
                                    f"{bind_ip}:{args.oob_port}",
                                    "--transport",
                                    arm.transport,
                                    "--model-path",
                                    d_cfg["model"],
                                    "--seq-len",
                                    str(seq_len),
                                    "--gen-len",
                                    str(args.gen_len),
                                    "--max-frame-bytes",
                                    str(args.max_frame_bytes),
                                    "--max-decoded-bytes",
                                    str(args.max_decoded_bytes),
                                    "--thermal-target-c",
                                    str(args.thermal_target_c),
                                    "--thermal-reject-c",
                                    str(args.thermal_reject_c),
                                    "--max-thermal-retries",
                                    "0",
                                    "--codec-device",
                                    args.codec_device,
                                    "--codec-backend",
                                    args.codec_backend,
                                ]
                            ),
                        ]
                        dec_proc = subprocess.Popen(
                            dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
                        )
                        assert dec_proc.stdout is not None
                        ready_line = dec_proc.stdout.readline()
                        if not ready_line:
                            err = dec_proc.communicate(timeout=10)[1]
                            raise RuntimeError(f"decode worker failed to bind: {err}")
                        ready = json.loads(ready_line)
                        bound_port = int(ready["port"])
                        p_res = _ssh_run_json(
                            p_cfg["ssh"],
                            [
                                *_remote_script(arm.prefill_node),
                                "--worker-mode",
                                "prefill",
                                "--connect",
                                f"{bind_ip}:{bound_port}",
                                "--transport",
                                arm.transport,
                                "--encoding",
                                enc,
                                "--profile",
                                args.profile,
                                "--request-id",
                                req_id,
                                "--model-path",
                                p_cfg["model"],
                                "--seq-len",
                                str(seq_len),
                                "--gen-len",
                                str(args.gen_len),
                                "--max-frame-bytes",
                                str(args.max_frame_bytes),
                                "--thermal-target-c",
                                str(args.thermal_target_c),
                                "--thermal-reject-c",
                                str(args.thermal_reject_c),
                                "--max-thermal-retries",
                                "0",
                                "--codec-device",
                                args.codec_device,
                                "--codec-backend",
                                args.codec_backend,
                            ],
                        )
                        d_out, d_err = dec_proc.communicate(timeout=900)
                        if dec_proc.returncode != 0:
                            raise RuntimeError(
                                f"decode worker failed ({dec_proc.returncode}): {d_err.strip()}"
                            )
                        d_res = dict(json.loads(d_out.strip().splitlines()[-1]))
                        if p_res.get("status") == "ok" and d_res.get("status") == "ok":
                            break
                        rejected_paired.append(
                            {
                                "attempt": attempt,
                                "prefill_thermal": p_res.get("thermal"),
                                "decode_thermal": d_res.get("thermal"),
                            }
                        )
                    base_key = (arm.prefill_node, seq_len)
                    ref_name = (
                        "arm1a_single_node_a"
                        if arm.prefill_node == "node_a"
                        else "arm1b_single_node_b"
                    )
                    match_info = (
                        _greedy_match_fields(
                            d_res["tokens_generated"],
                            baselines.get(base_key),
                            ref_name,
                        )
                        if d_res.get("status") == "ok"
                        else {}
                    )
                    results.append(
                        {
                            "arm_id": arm.arm_id,
                            "control": arm.control,
                            "transport": arm.transport,
                            "encoding": enc,
                            "seq_len": seq_len,
                            "gen_len": args.gen_len,
                            "status": (
                                "ok"
                                if p_res.get("status") == "ok" and d_res.get("status") == "ok"
                                else "thermal_rejected"
                            ),
                            "crc32c_ok": bool(
                                d_res.get("crc32c_ok")
                                and d_res.get("crc32c_hex") == p_res.get("crc32c_hex")
                            ),
                            "rejected_paired_attempts": rejected_paired,
                            "prefill": p_res,
                            "decode": d_res,
                            **match_info,
                        }
                    )

    return {
        "schema": "fabric.dual_t4_matrix.v1",
        "mode": "live",
        "gpu_touched": True,
        "codec_device": args.codec_device,
        "codec_backend": args.codec_backend,
        "roce_ready": roce_ready,
        "roce_preflight_detail": roce_diag,
        "max_frame_bytes": args.max_frame_bytes,
        "results": results,
    }


def _parse_seq_lens(raw: str) -> tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("seq-lens must be positive comma-separated ints")
    return vals


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="7-Arm Live Dual-T4 Boylenet Fabric Benchmark Runner")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print plan + chunk sizing (default)")
    mode.add_argument("--mock-cpu", action="store_true", help="Run CPU-only loopback verification")
    mode.add_argument("--live", action="store_true", help="Execute live dual-T4 run via SSH")
    p.add_argument("--worker-mode", choices=["", "single", "prefill", "decode"], default="")
    p.add_argument("--profile", default="qwen3-1.7b")
    p.add_argument("--seq-lens", type=_parse_seq_lens, default=DEFAULT_SEQ_LENS)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--gen-len", type=int, default=DEFAULT_GEN_LEN)
    p.add_argument("--encoding", default="fp16")
    p.add_argument("--codec-device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--codec-backend", choices=["auto", "triton", "torch"], default="auto")
    p.add_argument("--transport", default="tcp_zerocopy")
    p.add_argument("--bind", default="127.0.0.1:43900")
    p.add_argument("--connect", default="127.0.0.1:43900")
    p.add_argument("--request-id", default="req-0001")
    p.add_argument("--model-path", default="")
    p.add_argument("--max-frame-bytes", type=int, default=DEFAULT_MAX_FRAME_BYTES)
    p.add_argument("--max-decoded-bytes", type=int, default=DEFAULT_MAX_DECODED_BYTES)
    p.add_argument("--thermal-target-c", type=float, default=THERMAL_TARGET_C)
    p.add_argument("--thermal-reject-c", type=float, default=THERMAL_REJECT_C)
    p.add_argument("--max-thermal-retries", type=int, default=DEFAULT_MAX_THERMAL_RETRIES)
    p.add_argument("--node-a-ssh", default="")
    p.add_argument("--node-b-ssh", default="")
    p.add_argument("--node-a-tcp-ip", default="")
    p.add_argument("--node-b-tcp-ip", default="")
    p.add_argument("--node-a-roce-ip", default="")
    p.add_argument("--node-b-roce-ip", default="")
    p.add_argument("--node-a-python", default="")
    p.add_argument("--node-b-python", default="")
    p.add_argument("--node-a-model", default="")
    p.add_argument("--node-b-model", default="")
    p.add_argument("--remote-dir", default="/opt/boylenet-fabric")
    p.add_argument("--ib-dev", default="rocep5s0")
    p.add_argument("--roce-helper-bin", default="")
    p.add_argument("--oob-port", type=int, default=DEFAULT_OOB_PORT)
    p.add_argument("--arms", default="", help="Optional comma-separated arm_id filter")
    p.add_argument("--json-out", default="")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_frame_bytes > DEFAULT_MAX_FRAME_BYTES:
        raise SystemExit(
            f"refusing max_frame_bytes={args.max_frame_bytes} > {DEFAULT_MAX_FRAME_BYTES} "
            "(256 MiB production cap must never be raised; use validated chunking)"
        )

    if args.worker_mode == "single":
        print(dump_strict_json(_worker_single_gpu(args), compact=True), end="")
        return 0
    if args.worker_mode == "prefill":
        print(dump_strict_json(_worker_prefill_gpu(args), compact=True), end="")
        return 0
    if args.worker_mode == "decode":
        print(dump_strict_json(_worker_decode_gpu(args), compact=True), end="")
        return 0

    matrix = build_seven_arm_matrix(args.seq_lens)
    if args.arms.strip():
        wanted = {tok.strip() for tok in args.arms.split(",") if tok.strip()}
        unknown = sorted(wanted - {a.arm_id for a in matrix})
        if unknown:
            raise SystemExit(f"unknown --arms entries: {', '.join(unknown)}")
        matrix = [a for a in matrix if a.arm_id in wanted]
    if args.live:
        report = _run_live_orchestrator(args, matrix)
    elif args.mock_cpu:
        report = _run_mock_cpu_report(args, matrix)
    else:
        report = _build_dry_run_report(args, matrix)

    body = dump_strict_json(report)
    if args.json_out:
        Path(args.json_out).write_text(body, encoding="utf-8")
    print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
