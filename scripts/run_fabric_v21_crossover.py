#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fabric V2.1 Natural-Language Quality, Staged Crossover, Stage-2 CI & Sustained-Load Runner.

Zero production scheduler code — empirical characterization and policy mapping ONLY.
Preserves hardened ``max_frame_bytes = 256 MiB`` (validated ``MAGKV02\\0`` chunking via
``FABCHK01``) while allowing an explicit bounded ``max_decoded_bytes`` (default 2 GiB) for
``S=8192`` / ``S=16384`` snapshots.

Modes:
  - ``--worker-mode quality``: Single-GPU Part 1 quality/diversity/PPL/NIAH suite.
  - ``--worker-mode single_batch``: Monolithic node worker supporting ``C>=1`` dynamic batching,
    static 50/50 or stdin/stdout work-conserving queue pulling, and sustained-load loops.
  - ``--worker-mode prefill_stream``: Prefill + Triton GPU ``MAGKV02\\0`` encode + TCP stream.
  - ``--worker-mode decode_stream``: Background GPU receive + dynamic batched decode worker.
  - ``--phase quality|stage1|stage2|sustained|charts``: Orchestrator driving remote nodes
    over SSH with strict ``cool_p8(68 C)`` before CUDA context creation, 10GbE MTU 9000 TCP,
    dual-GPU energy accounting, and strict RFC 8259 JSON (``allow_nan=False``).
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import functools
import inspect
import json
import math
import queue
import random
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from fabric_v21_lib import (  # noqa: E402
    HW_POWER_BRAKE_SLOWDOWN_BIT,
    HW_THERMAL_SLOWDOWN_BIT,
    NEEDLE_CHECKSUM,
    NEEDLE_KEY,
    NEEDLE_VAULT,
    REASONING_EXPECTED_ANSWER,
    SUMMARIZATION_FACTS,
    THERMAL_THROTTLE_MASK,
    apply_holm_bonferroni_to_comparisons,
    build_exact_crossover_prompt,
    build_exact_retrieval_prompt,
    build_exact_summarization_prompt,
    build_five_workloads,
    compare_paired_samples,
    compare_token_sequences,
    compute_diversity_metrics,
    parse_throttle_mask_flags,
    percentile,
    render_quality_svg,
    render_stage1_crossover_svg,
    render_stage2_ci_svg,
    render_sustained_load_svg,
    score_fact_recall,
    score_needle_retrieval,
    score_reasoning_answer,
)

from fabric.checksum import ChecksumMode  # noqa: E402
from fabric.kv_codec import (  # noqa: E402
    DEFAULT_MAX_FRAME_BYTES,
    SCHEMA_V2,
    KvEncoding,
    plan_kv_chunks,
)
from fabric.transport import (  # noqa: E402
    TcpZeroCopyTransport,
    _recv_exact_into,
    _recv_len_json,
    _send_len_json,
)

DEFAULT_V21_MAX_DECODED_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB bounded working memory
THERMAL_TARGET_C = 68.0
THERMAL_REJECT_C = 82.0
SUSTAINED_ABORT_TEMP_C = 90.0
DEFAULT_MAX_THERMAL_RETRIES = 3
DEFAULT_OOB_PORT = 43920
STATUS_VRAM_SPILL = "SKIPPED_VRAM_SPILL"
PRACTICAL_THRESH_THROUGHPUT_PCT = 3.0
PRACTICAL_THRESH_LATENCY_PCT = 3.0
PRACTICAL_THRESH_ENERGY_PCT = 5.0


@dataclass(frozen=True)
class GpuSampleV21:
    """Extended ``nvidia-smi`` sample capturing SM clocks and all throttle bits."""

    timestamp_s: float
    wall_s: float
    temp_c: float
    pstate: str
    sm_mhz: float
    throttle_mask: int
    sw_thermal_slowdown: bool
    hw_thermal_slowdown: bool
    hw_power_brake_slowdown: bool
    power_w: float


def _parse_int_hex(raw: str) -> int:
    text = raw.strip().lower()
    if not text or text in ("n/a", "[n/a]", "unknown"):
        raise RuntimeError(f"unknown or missing throttle value from nvidia-smi: {raw!r}")
    if text.startswith("0x"):
        return int(text, 16)
    if text in ("active", "yes", "true", "1"):
        return 1
    if text in ("not active", "no", "false", "0"):
        return 0
    if any(ch in text for ch in "abcdef"):
        return int(text, 16)
    return int(text)


def query_nvidia_smi_v21() -> GpuSampleV21:
    """Query local GPU temperature, pstate, SM clock, throttle bits, and power (fail-closed)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,pstate,clocks.sm,clocks_throttle_reasons.active,"
        "clocks_throttle_reasons.sw_thermal_slowdown,power.draw",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed ({proc.returncode}): {proc.stderr.strip()}")
    lines = proc.stdout.strip().splitlines()
    if not lines:
        raise RuntimeError("nvidia-smi returned empty output")
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 6:
        raise RuntimeError(f"unexpected nvidia-smi CSV output: {proc.stdout!r}")
    temp_c = float(parts[0])
    pstate = parts[1]
    if parts[2] in ("", "N/A", "[N/A]", "unknown"):
        raise RuntimeError(f"unknown SM clock from nvidia-smi: {parts[2]!r}")
    sm_mhz = float(parts[2])
    mask = _parse_int_hex(parts[3])
    flags = parse_throttle_mask_flags(mask)
    sw_col = _parse_int_hex(parts[4]) != 0
    if parts[5] in ("", "N/A", "[N/A]", "unknown"):
        raise RuntimeError(f"unknown power draw from nvidia-smi: {parts[5]!r}")
    power_w = float(parts[5])
    if not (math.isfinite(temp_c) and math.isfinite(sm_mhz) and math.isfinite(power_w)):
        raise RuntimeError(f"non-finite nvidia-smi telemetry: {parts!r}")
    if temp_c <= 0.0 or power_w < 0.0 or sm_mhz < 0.0:
        raise RuntimeError(
            f"implausible nvidia-smi telemetry: temp={temp_c}C sm={sm_mhz}MHz power={power_w}W"
        )
    return GpuSampleV21(
        timestamp_s=time.monotonic(),
        wall_s=time.time(),
        temp_c=temp_c,
        pstate=pstate,
        sm_mhz=sm_mhz,
        throttle_mask=mask,
        sw_thermal_slowdown=flags["sw_thermal_slowdown"] or sw_col,
        hw_thermal_slowdown=flags["hw_thermal_slowdown"],
        hw_power_brake_slowdown=flags["hw_power_brake_slowdown"],
        power_w=power_w,
    )


def cool_p8_v21(
    *,
    target_c: float = THERMAL_TARGET_C,
    poll_s: float = 1.0,
    max_wait_s: float = 300.0,
    sample_fn: Callable[[], GpuSampleV21] = query_nvidia_smi_v21,
) -> dict[str, Any]:
    """Wait until GPU is cooled to ``<= target_c`` in true idle ``P8`` BEFORE CUDA init."""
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
        time.sleep(poll_s)
        last = sample_fn()
        polls += 1
    return {
        "pre_trial_temp_c": round(last.temp_c, 3),
        "pre_trial_pstate": last.pstate,
        "pre_trial_sm_mhz": round(last.sm_mhz, 1),
        "cool_wait_s": round(max(0.0, time.monotonic() - t0), 3),
        "cool_polls": polls,
    }


def _integrate_energy(samples: list[GpuSampleV21], fallback_s: float) -> float:
    if not samples:
        return 0.0
    if len(samples) == 1:
        return max(0.0, samples[0].power_w * max(0.0, fallback_s))
    ordered = sorted(samples, key=lambda s: s.timestamp_s)
    energy = 0.0
    for a, b in zip(ordered[:-1], ordered[1:], strict=True):
        dt = max(0.0, b.timestamp_s - a.timestamp_s)
        energy += 0.5 * (a.power_w + b.power_w) * dt
    return energy


def summarize_thermal_v21(
    samples: list[GpuSampleV21],
    *,
    reject_temp_c: float = THERMAL_REJECT_C,
    tokens_generated: int = 0,
    fallback_duration_s: float = 0.0,
    abort_reason: str | None = None,
) -> dict[str, Any]:
    if not samples:
        reason = f"missing_thermal_samples;{abort_reason}" if abort_reason else (
            "missing_thermal_samples"
        )
        return {
            "pure": False,
            "reject_reason": reason,
            "max_temp_c": 0.0,
            "mean_temp_c": 0.0,
            "mean_sm_mhz": 0.0,
            "sw_thermal_slowdown": False,
            "hw_thermal_slowdown": False,
            "hw_power_brake_slowdown": False,
            "throttle_mask_or": 0,
            "mean_power_w": 0.0,
            "energy_j": 0.0,
            "joules_per_token": 0.0,
            "samples_count": 0,
        }
    max_temp = max(s.temp_c for s in samples)
    mean_temp = sum(s.temp_c for s in samples) / len(samples)
    mean_sm = sum(s.sm_mhz for s in samples) / len(samples)
    mean_pwr = sum(s.power_w for s in samples) / len(samples)
    mask_or = 0
    for s in samples:
        mask_or |= s.throttle_mask
    sw_seen = any(s.sw_thermal_slowdown for s in samples)
    hw_seen = any(s.hw_thermal_slowdown for s in samples)
    pb_seen = any(s.hw_power_brake_slowdown for s in samples)
    energy_j = _integrate_energy(samples, fallback_duration_s)
    j_tok = (energy_j / tokens_generated) if tokens_generated > 0 else 0.0
    reasons: list[str] = []
    if sw_seen:
        reasons.append("sw_thermal_slowdown_0x20")
    if hw_seen:
        reasons.append("hw_thermal_slowdown_0x40")
    if pb_seen:
        reasons.append("hw_power_brake_0x80")
    if mask_or & THERMAL_THROTTLE_MASK and not reasons:
        reasons.append(f"throttle_mask=0x{mask_or:x}")
    if max_temp >= reject_temp_c:
        reasons.append(f"max_temp_c={max_temp:.1f}>={reject_temp_c:.1f}")
    if abort_reason:
        reasons.append(f"abort:{abort_reason}")
    return {
        "pure": len(reasons) == 0,
        "reject_reason": ";".join(reasons) if reasons else None,
        "max_temp_c": round(max_temp, 3),
        "mean_temp_c": round(mean_temp, 3),
        "mean_sm_mhz": round(mean_sm, 2),
        "sw_thermal_slowdown": sw_seen,
        "hw_thermal_slowdown": hw_seen,
        "hw_power_brake_slowdown": pb_seen,
        "throttle_mask_or": mask_or,
        "mean_power_w": round(mean_pwr, 3),
        "energy_j": round(energy_j, 6),
        "joules_per_token": round(j_tok, 6),
        "samples_count": len(samples),
    }


class ThermalMonitorV21:
    """Fail-closed background GPU telemetry poller (thermal limit, stale & error aborts)."""

    def __init__(
        self,
        *,
        interval_s: float = 0.2,
        abort_temp_c: float = SUSTAINED_ABORT_TEMP_C,
        stale_timeout_s: float = 5.0,
        sample_fn: Callable[[], GpuSampleV21] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._interval_s = interval_s
        self._abort_temp_c = float(abort_temp_c)
        self._stale_timeout_s = float(stale_timeout_s)
        self._sample_fn = query_nvidia_smi_v21 if sample_fn is None else sample_fn
        self._clock_fn = time.monotonic if clock_fn is None else clock_fn
        self._stop = threading.Event()
        self._samples: list[GpuSampleV21] = []
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self.emergency_abort = False
        self.abort_reason: str | None = None
        self.last_sample_monotonic: float | None = None

    def _validate_sample(self, sample: GpuSampleV21) -> str | None:
        if (
            not math.isfinite(sample.temp_c)
            or not math.isfinite(sample.power_w)
            or not math.isfinite(sample.sm_mhz)
        ):
            return f"telemetry_non_finite:temp={sample.temp_c},power={sample.power_w}"
        if sample.temp_c <= 0.0 or sample.power_w < 0.0 or sample.sm_mhz < 0.0:
            return f"telemetry_implausible:temp={sample.temp_c},power={sample.power_w}"
        if sample.temp_c >= self._abort_temp_c:
            return f"thermal_abort_temp_ge_{self._abort_temp_c:.1f}C:{sample.temp_c:.1f}C"
        return None

    def _trip_abort(self, reason: str, exc: BaseException | None = None) -> None:
        self.emergency_abort = True
        if self.abort_reason is None:
            self.abort_reason = reason
        if exc is not None and self._error is None:
            self._error = exc

    def check_health(self) -> bool:
        """Return False and trip fail-closed abort if telemetry is stale or already aborted."""
        if self.emergency_abort:
            return False
        if self.last_sample_monotonic is not None:
            age_s = self._clock_fn() - self.last_sample_monotonic
            if age_s > self._stale_timeout_s:
                self._trip_abort(f"telemetry_stale:{age_s:.2f}s>{self._stale_timeout_s:.2f}s")
                return False
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sample = self._sample_fn()
            except BaseException as exc:
                self._trip_abort(f"telemetry_loss:{type(exc).__name__}:{exc}", exc)
                return
            bad = self._validate_sample(sample)
            if bad is not None:
                if bad.startswith("thermal_abort_"):
                    self._samples.append(sample)
                    self.last_sample_monotonic = self._clock_fn()
                self._trip_abort(bad)
                return
            now = self._clock_fn()
            if (
                self.last_sample_monotonic is not None
                and (now - self.last_sample_monotonic) > self._stale_timeout_s
            ):
                gap = now - self.last_sample_monotonic
                self._trip_abort(f"telemetry_stale:{gap:.2f}s>{self._stale_timeout_s:.2f}s")
                return
            self._samples.append(sample)
            self.last_sample_monotonic = now
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        self._samples.clear()
        self._error = None
        self._stop.clear()
        self.emergency_abort = False
        self.abort_reason = None
        self.last_sample_monotonic = None
        try:
            first = self._sample_fn()
        except BaseException as exc:
            self._trip_abort(f"telemetry_loss:{type(exc).__name__}:{exc}", exc)
            return
        bad = self._validate_sample(first)
        if bad is not None:
            if bad.startswith("thermal_abort_"):
                self._samples.append(first)
                self.last_sample_monotonic = self._clock_fn()
            self._trip_abort(bad)
            return
        self._samples.append(first)
        self.last_sample_monotonic = self._clock_fn()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self, *, raise_on_error: bool = False) -> list[GpuSampleV21]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if raise_on_error and self._error is not None:
            raise RuntimeError(f"thermal monitor error: {self._error}") from self._error
        return list(self._samples)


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
    """Serialize strict RFC 8259 JSON rejecting NaN/Infinity."""
    _assert_finite(payload)
    if compact:
        return json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def _transformers_major(transformers_mod: Any) -> int:
    ver = str(getattr(transformers_mod, "__version__", "4.0.0"))
    digits = "".join(ch for ch in ver.split(".", 1)[0] if ch.isdigit())
    return int(digits) if digits else 4


def _forward_cache_kwargs(model: Any, cache_obj: Any | None) -> dict[str, Any]:
    params = inspect.signature(model.forward).parameters
    key = "cache" if "cache" in params else "past_key_values"
    return {key: cache_obj} if cache_obj is not None else {}


def _extract_output_cache(out: Any) -> Any:
    cache_obj = getattr(out, "cache", None)
    return cache_obj if cache_obj is not None else out.past_key_values


def _extract_kv_pairs(cache_obj: Any) -> list[tuple[Any, Any]]:
    if hasattr(cache_obj, "layers") and cache_obj.layers:
        return [(ly.keys, ly.values) for ly in cache_obj.layers]
    if hasattr(cache_obj, "key_cache") and hasattr(cache_obj, "value_cache"):
        return list(zip(cache_obj.key_cache, cache_obj.value_cache, strict=True))
    raise RuntimeError(f"unsupported cache type: {type(cache_obj).__name__}")


def _load_model_overlapped_with_cool(
    model_path: str,
    *,
    target_c: float = THERMAL_TARGET_C,
    max_wait_s: float = 300.0,
) -> tuple[Any, Any, Any, dict[str, float], dict[str, Any]]:
    """Overlap strictly CPU-only model/tokenizer load with ``cool_p8_v21`` BEFORE ``.to('cuda')``.

    Re-verifies ``cool_p8_v21(target_c)`` (``temp <= target_c`` AND ``pstate == 'P8'``)
    after CPU load finishes and strictly BEFORE opening any CUDA context.
    """
    box: dict[str, Any] = {}
    err_box: list[BaseException] = []

    def _cpu_preload() -> None:
        try:
            import torch
            import transformers

            tc0 = time.perf_counter()
            kw: dict[str, Any] = (
                {"dtype": torch.float16, "low_cpu_mem_usage": True}
                if _transformers_major(transformers) >= 5
                else {"torch_dtype": torch.float16, "low_cpu_mem_usage": True}
            )
            tok = transformers.AutoTokenizer.from_pretrained(model_path)
            mdl = transformers.AutoModelForCausalLM.from_pretrained(model_path, **kw)
            box["torch"] = torch
            box["transformers"] = transformers
            box["tokenizer"] = tok
            box["model"] = mdl
            box["cpu_load_ms"] = (time.perf_counter() - tc0) * 1000.0
        except BaseException as exc:
            err_box.append(exc)

    th = threading.Thread(target=_cpu_preload, daemon=True)
    th.start()
    pre_cool = cool_p8_v21(target_c=target_c, max_wait_s=max_wait_s)
    th.join()
    if err_box:
        raise err_box[0]
    # Re-verify GPU is still strictly <= target_c and P8 before initializing CUDA!
    post_cool = cool_p8_v21(target_c=target_c, max_wait_s=max_wait_s)
    pre_cool = {
        **pre_cool,
        "pre_trial_temp_c": post_cool["pre_trial_temp_c"],
        "pre_trial_pstate": post_cool["pre_trial_pstate"],
        "cpu_preload_ms": round(float(box["cpu_load_ms"]), 3),
    }

    torch = box["torch"]
    model = box["model"]
    tokenizer = box["tokenizer"]
    t0 = time.perf_counter()
    model = model.to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    w_ids = torch.tensor([[151644, 872, 198, 9707, 151645, 198]], dtype=torch.long, device="cuda")
    with torch.no_grad():
        wo = model(input_ids=w_ids, use_cache=True, logits_to_keep=1)
        wp = _extract_output_cache(wo)
        wt = torch.argmax(wo.logits[0, -1]).view(1, 1)
        wo = model(
            input_ids=wt,
            use_cache=True,
            logits_to_keep=1,
            **_forward_cache_kwargs(model, wp),
        )
    torch.cuda.synchronize()
    del wo, wp, wt, w_ids
    torch.cuda.empty_cache()
    warm_ms = (time.perf_counter() - t1) * 1000.0
    return (
        torch,
        model,
        tokenizer,
        {
            "model_load_ms": round(load_ms, 3),
            "cpu_preload_ms": round(float(box["cpu_load_ms"]), 3),
            "warmup_ms": round(warm_ms, 3),
        },
        pre_cool,
    )


def _load_model_and_tokenizer(model_path: str) -> tuple[Any, Any, Any, dict[str, float]]:
    import torch
    import transformers

    t0 = time.perf_counter()
    kw = (
        {"dtype": torch.float16}
        if _transformers_major(transformers) >= 5
        else {"torch_dtype": torch.float16}
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_path, **kw).to("cuda")
    model.eval()
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    w_ids = torch.tensor([[151644, 872, 198, 9707, 151645, 198]], dtype=torch.long, device="cuda")
    with torch.no_grad():
        wo = model(input_ids=w_ids, use_cache=True, logits_to_keep=1)
        wp = _extract_output_cache(wo)
        wt = torch.argmax(wo.logits[0, -1]).view(1, 1)
        wo = model(
            input_ids=wt,
            use_cache=True,
            logits_to_keep=1,
            **_forward_cache_kwargs(model, wp),
        )
    torch.cuda.synchronize()
    del wo, wp, wt, w_ids
    torch.cuda.empty_cache()
    warm_ms = (time.perf_counter() - t1) * 1000.0
    return (
        torch,
        model,
        tokenizer,
        {
            "model_load_ms": round(load_ms, 3),
            "warmup_ms": round(warm_ms, 3),
        },
    )


def _roundtrip_cache_triton(
    torch: Any,
    cache_obj: Any,
    encoding: KvEncoding,
    *,
    model_id: str,
    max_frame_bytes: int,
    max_decoded_bytes: int,
    staging_buf: Any,
    backend: str = "triton",
) -> tuple[Any, dict[str, Any]]:
    """Round-trip KV cache through production ``<=256 MiB`` chunked Triton ``MAGKV02\\0``."""
    from fabric.checksum import crc32c
    from fabric.kv_codec import KvChunkMeta, model_hash_for
    from fabric.kv_codec_gpu import (
        GpuKvChunkAssembler,
        decode_kv_frame_gpu,
        encode_kv_frame_view_gpu,
        extract_kv_tensors_gpu,
        to_transformers_dynamic_cache_gpu,
    )

    gpu_kv = extract_kv_tensors_gpu(cache_obj, device="cuda")
    shape = gpu_kv.shape
    eff_fp16 = shape.validate(encoding)
    plan = plan_kv_chunks(
        shape,
        encoding,
        max_frame_bytes=max_frame_bytes,
        fp16_k_layers=eff_fp16 if encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
    )
    dense_bytes = shape.dense_bytes()
    mhash = model_hash_for(model_id)
    if len(plan) == 1:
        with encode_kv_frame_view_gpu(
            gpu_kv.keys,
            gpu_kv.values,
            encoding,
            model_id=model_id,
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.CRC32C,
            max_frame_bytes=max_frame_bytes,
            backend=backend,
            staging_buffer=staging_buf,
        ) as (mv, enc_t):
            wire_bytes = mv.nbytes
            magic_ok = bytes(mv[:8]) == b"MAGKV02\x00"
            crc_hex = f"{crc32c(mv):08x}"
            _hdr, dec_kv, dec_t = decode_kv_frame_gpu(
                mv,
                device="cuda",
                max_frame_bytes=max_frame_bytes,
                max_decoded_bytes=max_decoded_bytes,
                backend=backend,
            )
        new_cache = to_transformers_dynamic_cache_gpu(dec_kv)
        return new_cache, {
            "chunk_count": 1,
            "dense_bytes": dense_bytes,
            "wire_bytes": wire_bytes,
            "compression_ratio": round(dense_bytes / max(1, wire_bytes), 4),
            "magkv02_magic_ok": magic_ok,
            "crc32c_hex": crc_hex,
            "encode_ms": round(enc_t.total_ms, 4),
            "decode_ms": round(dec_t.total_ms, 4),
            "backend": enc_t.backend,
        }

    assembler = GpuKvChunkAssembler(
        device="cuda",
        backend=backend,
        max_frame_bytes=max_frame_bytes,
        max_decoded_bytes=max_decoded_bytes,
        expected_request_id="quality-rt",
    )
    tot_wire = 0
    tot_enc = 0.0
    all_magic_ok = True
    chunk_crcs: list[str] = []
    for idx, (ls, lc, lfp16) in enumerate(plan):
        with encode_kv_frame_view_gpu(
            gpu_kv.keys[ls : ls + lc],
            gpu_kv.values[ls : ls + lc],
            encoding,
            model_id=model_id,
            wire_version=SCHEMA_V2,
            checksum_mode=ChecksumMode.CRC32C,
            fp16_k_layers=lfp16 if encoding is KvEncoding.ROTATED_K4V4_L01_FP16 else None,
            max_frame_bytes=max_frame_bytes,
            backend=backend,
            staging_buffer=staging_buf,
        ) as (mv, enc_t):
            all_magic_ok = all_magic_ok and (bytes(mv[:8]) == b"MAGKV02\x00")
            c_crc = crc32c(mv)
            chunk_crcs.append(f"{c_crc:08x}")
            tot_wire += mv.nbytes
            tot_enc += enc_t.total_ms
            meta = KvChunkMeta(
                request_id="quality-rt",
                chunk_index=idx,
                chunk_count=len(plan),
                layer_start=ls,
                layer_count=lc,
                total_num_layers=shape.num_layers,
                total_seq_len=shape.seq_len,
                num_kv_heads=shape.num_kv_heads,
                head_dim=shape.head_dim,
                encoding=encoding,
                model_hash=mhash,
                global_fp16_k_layers=eff_fp16,
                crc32c=c_crc,
            )
            assembler.add_chunk(meta, mv)
    _sum_hdr, dec_kv = assembler.finalize()
    new_cache = to_transformers_dynamic_cache_gpu(dec_kv)
    return new_cache, {
        "chunk_count": len(plan),
        "dense_bytes": dense_bytes,
        "wire_bytes": tot_wire,
        "compression_ratio": round(dense_bytes / max(1, tot_wire), 4),
        "magkv02_magic_ok": all_magic_ok,
        "crc32c_hex": chunk_crcs[0] if chunk_crcs else "",
        "chunk_crc32c_hexes": chunk_crcs,
        "encode_ms": round(tot_enc, 4),
        "decode_ms": round(assembler.h2d_ms + assembler.dequant_ms, 4),
        "backend": assembler.used_backend,
    }


def _greedy_generate_from_cache(
    torch: Any,
    model: Any,
    cache_obj: Any,
    first_tok: int,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
    stop_on_eos: bool = True,
    health_check: Callable[[], bool] | None = None,
) -> tuple[list[int], int | None]:
    tokens = [first_tok]
    eos_idx: int | None = 0 if (eos_token_id is not None and first_tok == eos_token_id) else None
    if stop_on_eos and eos_idx is not None:
        return tokens, eos_idx
    cur = torch.tensor([[first_tok]], dtype=torch.long, device="cuda")
    past = cache_obj
    with torch.no_grad():
        for step in range(1, max_new_tokens):
            if health_check is not None and not health_check():
                break
            out = model(
                input_ids=cur,
                use_cache=True,
                logits_to_keep=1,
                **_forward_cache_kwargs(model, past),
            )
            past = _extract_output_cache(out)
            tok = int(torch.argmax(out.logits[0, -1]).item())
            tokens.append(tok)
            if eos_idx is None and eos_token_id is not None and tok == eos_token_id:
                eos_idx = step
                if stop_on_eos:
                    break
            cur = torch.tensor([[tok]], dtype=torch.long, device="cuda")
    return tokens, eos_idx


def _compute_ppl_and_kl(
    torch: Any,
    model: Any,
    *,
    cache_obj: Any,
    eval_ids: list[int],
    ref_log_probs: Any | None = None,
) -> tuple[float, float, Any]:
    """Teacher-forced NLL/PPL & KL divergence on held-out continuation tokens."""
    import torch.nn.functional as F

    # First token is predicted from the last prompt logit separately? Better: pass eval_ids[:-1]
    # predicting eval_ids[1:] conditioned on KV cache (so cache is strictly unmodified via clone!).
    from transformers.cache_utils import DynamicCache

    cloned = DynamicCache()
    for li, (k, v) in enumerate(_extract_kv_pairs(cache_obj)):
        cloned.update(k.clone(), v.clone(), li)
    inp = torch.tensor([eval_ids[:-1]], dtype=torch.long, device="cuda")
    tgt = torch.tensor(eval_ids[1:], dtype=torch.long, device="cuda")
    with torch.no_grad():
        out = model(input_ids=inp, use_cache=True, **_forward_cache_kwargs(model, cloned))
        logits = out.logits[0].float()
        log_probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(log_probs, tgt, reduction="mean").item()
        ppl = math.exp(min(nll, 20.0))
        if ref_log_probs is not None:
            ref_p = ref_log_probs.exp()
            kl = float((ref_p * (ref_log_probs - log_probs)).sum(dim=-1).mean().item())
        else:
            kl = 0.0
    del out, cloned, logits, inp, tgt
    return float(nll), float(ppl), log_probs if ref_log_probs is None else kl


def _worker_quality(args: argparse.Namespace) -> dict[str, Any]:
    """Part 1: 5-workload Qwen3 chat-template quality, diversity, NIAH, and real-model PPL."""
    subset = getattr(args, "quality_subset", "all") or "all"
    pre_cool = cool_p8_v21(target_c=args.thermal_target_c, max_wait_s=360.0)
    torch, model, tokenizer, prep = _load_model_and_tokenizer(args.model_path)
    from fabric.kv_codec_gpu import warmup_gpu_codec

    staging_buf, codec_warm_ms = warmup_gpu_codec(
        device="cuda",
        backend="triton",
        head_dim=int(model.config.head_dim),
        staging_bytes=args.max_frame_bytes,
    )
    prep["codec_warmup_ms"] = round(codec_warm_ms, 3)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else None
    encodings = (
        KvEncoding.DENSE_FP16,
        KvEncoding.AFFINE_K8V4,
        KvEncoding.ROTATED_K4V4_L01_FP16,
    )

    mon = ThermalMonitorV21(interval_s=1.0, abort_temp_c=SUSTAINED_ABORT_TEMP_C)
    mon.start()
    t0 = time.monotonic()
    workload_rows: list[dict[str, Any]] = []
    ppl_rows: list[dict[str, Any]] = []
    try:
        # 1..4: Chat, Coding, Reasoning (natural), Summarization (S=2048 & S=4096)
        base_workloads = build_five_workloads()
        specs: list[tuple[str, list[dict[str, str]], list[int], int, bool, dict[str, Any]]] = []
        if subset in ("all", "chat", "coding", "reasoning", "summarization"):
            for wl in base_workloads:
                if subset != "all" and wl.workload_id != subset:
                    continue
                if wl.workload_id in ("chat", "coding", "reasoning"):
                    txt = tokenizer.apply_chat_template(
                        wl.messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    ids = [int(t) for t in tokenizer.encode(txt, add_special_tokens=False)]
                    specs.append(
                        (
                            wl.workload_id,
                            wl.messages,
                            ids,
                            512,
                            True,
                            {"expected_answer": wl.expected_answer},
                        )
                    )
                elif wl.workload_id == "summarization":
                    for s_len in (2048, 4096):
                        msgs, ids = build_exact_summarization_prompt(tokenizer, s_len)
                        specs.append(
                            (
                                "summarization",
                                msgs,
                                ids,
                                512,
                                True,
                                {"required_facts": SUMMARIZATION_FACTS},
                            )
                        )
        # 5: Long-context Retrieval (NIAH) across S in {512, 2048, 4096, 8192, 16384}
        if subset in ("all", "retrieval_short", "retrieval_long"):
            r_lens = (
                (512, 2048, 4096)
                if subset == "retrieval_short"
                else (
                    (8192, 16384)
                    if subset == "retrieval_long"
                    else (512, 2048, 4096, 8192, 16384)
                )
            )
            for s_len in r_lens:
                msgs, ids = build_exact_retrieval_prompt(tokenizer, s_len, needle_depth=0.5)
                specs.append(
                    (
                        "retrieval",
                        msgs,
                        ids,
                        128,
                        True,
                        {"needle_tokens": (NEEDLE_KEY, NEEDLE_VAULT, NEEDLE_CHECKSUM)},
                    )
                )

        for wid, _msgs, ids, max_gen, stop_eos, meta in specs:
            if not mon.check_health():
                break
            s_len = len(ids)
            ref_tokens: list[int] = []
            try:
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                first_tok = int(torch.argmax(out.logits[0, -1]).item())
                base_cache = _extract_output_cache(out)
                del out, inp
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                for enc in encodings:
                    workload_rows.append(
                        {
                            "workload_id": wid,
                            "seq_len": s_len,
                            "max_gen_tokens": max_gen,
                            "encoding": enc.cli_name,
                            "status": STATUS_VRAM_SPILL,
                            "reason": str(exc)[:240],
                        }
                    )
                continue

            for enc in encodings:
                if not mon.check_health():
                    break
                try:
                    rt_cache, rt_meta = _roundtrip_cache_triton(
                        torch,
                        base_cache,
                        enc,
                        model_id=args.profile,
                        max_frame_bytes=args.max_frame_bytes,
                        max_decoded_bytes=args.max_decoded_bytes,
                        staging_buf=staging_buf,
                        backend="triton",
                    )
                    gen_tokens, eos_idx = _greedy_generate_from_cache(
                        torch,
                        model,
                        rt_cache,
                        first_tok,
                        max_new_tokens=max_gen,
                        eos_token_id=eos_id,
                        stop_on_eos=stop_eos,
                        health_check=mon.check_health,
                    )
                    del rt_cache
                    torch.cuda.empty_cache()
                    if not mon.check_health():
                        break
                except torch.cuda.OutOfMemoryError as exc:
                    torch.cuda.empty_cache()
                    workload_rows.append(
                        {
                            "workload_id": wid,
                            "seq_len": s_len,
                            "max_gen_tokens": max_gen,
                            "encoding": enc.cli_name,
                            "status": STATUS_VRAM_SPILL,
                            "reason": str(exc)[:240],
                        }
                    )
                    continue

                if enc is KvEncoding.DENSE_FP16:
                    ref_tokens = list(gen_tokens)
                # Strip trailing EOS for readable text metrics if present.
                content_tokens = (
                    gen_tokens[:eos_idx] if (eos_idx is not None and eos_idx > 0) else gen_tokens
                )
                decoded_text = tokenizer.decode(content_tokens, skip_special_tokens=True)
                div = compute_diversity_metrics(content_tokens)
                cmp_res = compare_token_sequences(gen_tokens, ref_tokens, horizons=(128, 256, 512))
                row: dict[str, Any] = {
                    "workload_id": wid,
                    "seq_len": s_len,
                    "max_gen_tokens": max_gen,
                    "encoding": enc.cli_name,
                    "status": "ok",
                    "peak_prefill_vram_mib": round(peak_mib, 1),
                    "eos_index": eos_idx,
                    "tokens_generated_count": len(gen_tokens),
                    "content_tokens_count": len(content_tokens),
                    "codec": rt_meta,
                    "diversity": div,
                    "match_vs_fp16": cmp_res,
                    "text_preview": decoded_text[:320],
                }
                if wid == "reasoning":
                    score = score_reasoning_answer(
                        decoded_text, str(meta.get("expected_answer", REASONING_EXPECTED_ANSWER))
                    )
                    row.update(score)
                elif wid == "summarization":
                    score = score_fact_recall(decoded_text, meta["required_facts"])
                    row.update(score)
                elif wid == "retrieval":
                    score = score_needle_retrieval(decoded_text, meta["needle_tokens"])
                    row.update(score)
                workload_rows.append(row)
                print(
                    f"[QUAL] {wid} s={s_len} enc={enc.cli_name} "
                    f"toks={len(gen_tokens)} eos={eos_idx}",
                    file=sys.stderr,
                    flush=True,
                )
            del base_cache
            torch.cuda.empty_cache()

        # Real-model held-out continuation PPL & KL across S_ctx in {512, 2048, 4096, 8192}
        # Continuation prose uses offset=9000 (strictly disjoint from prompt prose!).
        from fabric_v21_lib import build_nonrepeating_prose

        held_out_text = "\n\n".join(build_nonrepeating_prose(6, seed=20269999, offset=9000))
        eval_ids = [int(t) for t in tokenizer.encode(held_out_text, add_special_tokens=False)[:256]]
        ppl_lens = (512, 2048, 4096, 8192) if subset in ("all", "ppl") else ()
        for s_ctx in ppl_lens:
            if not mon.check_health():
                break
            ctx_ids = build_exact_crossover_prompt(tokenizer, s_ctx, request_idx=77, style="chat")
            try:
                inp = torch.tensor([ctx_ids], dtype=torch.long, device="cuda")
                with torch.no_grad():
                    out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
                base_cache = _extract_output_cache(out)
                del out, inp
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                for enc in encodings:
                    ppl_rows.append(
                        {
                            "seq_len": s_ctx,
                            "eval_tokens": len(eval_ids) - 1,
                            "encoding": enc.cli_name,
                            "status": STATUS_VRAM_SPILL,
                            "reason": str(exc)[:240],
                        }
                    )
                continue
            ref_lp = None
            ref_ppl = 1.0
            for enc in encodings:
                if not mon.check_health():
                    break
                rt_cache, rt_meta = _roundtrip_cache_triton(
                    torch,
                    base_cache,
                    enc,
                    model_id=args.profile,
                    max_frame_bytes=args.max_frame_bytes,
                    max_decoded_bytes=args.max_decoded_bytes,
                    staging_buf=staging_buf,
                    backend="triton",
                )
                nll, ppl, third = _compute_ppl_and_kl(
                    torch,
                    model,
                    cache_obj=rt_cache,
                    eval_ids=eval_ids,
                    ref_log_probs=ref_lp,
                )
                del rt_cache
                torch.cuda.empty_cache()
                if enc is KvEncoding.DENSE_FP16:
                    ref_lp = third
                    ref_ppl = ppl
                    kl = 0.0
                else:
                    kl = float(third)
                ppl_rows.append(
                    {
                        "seq_len": s_ctx,
                        "eval_tokens": len(eval_ids) - 1,
                        "encoding": enc.cli_name,
                        "status": "ok",
                        "mean_nll": round(nll, 6),
                        "ppl": round(ppl, 6),
                        "delta_ppl": round(ppl - ref_ppl, 6),
                        "delta_ppl_pct": round(((ppl - ref_ppl) / max(1e-9, ref_ppl)) * 100.0, 4),
                        "mean_kl_div": round(kl, 6),
                        "codec": rt_meta,
                    }
                )
            del ref_lp, base_cache
            torch.cuda.empty_cache()
    finally:
        samples = mon.stop()
    wall_s = max(0.0, time.monotonic() - t0)
    thermal = {
        **pre_cool,
        **summarize_thermal_v21(
            samples,
            reject_temp_c=SUSTAINED_ABORT_TEMP_C,
            fallback_duration_s=wall_s,
            abort_reason=mon.abort_reason,
        ),
    }
    return {
        "schema": "fabric.v21.quality_ppl.v1",
        "status": "thermal_abort" if mon.emergency_abort else "ok",
        "emergency_abort": mon.emergency_abort,
        "abort_reason": mon.abort_reason,
        "model_profile": args.profile,
        "dtype": "fp16",
        "chat_template_enable_thinking": False,
        "codec_backend": "triton",
        "max_frame_bytes": args.max_frame_bytes,
        "max_decoded_bytes": args.max_decoded_bytes,
        "prep": prep,
        "wall_s": round(wall_s, 3),
        "thermal": thermal,
        "workloads": workload_rows,
        "ppl_sweep": ppl_rows,
    }


def _merge_caches_left_pad(
    torch: Any, active_items: list[dict[str, Any]]
) -> tuple[Any, Any, Any, Any]:
    """Merge heterogeneous-length KV caches via left-padding into one ``DynamicCache``.

    Verified exact token parity against unbatched decode on Qwen3-1.7B FP16.
    """
    from transformers.cache_utils import DynamicCache

    lens = [int(item["kv_len"]) for item in active_items]
    max_l = max(lens)
    num_layers = len(active_items[0]["kv_pairs"])
    mc = DynamicCache()
    for li in range(num_layers):
        k_list = []
        v_list = []
        for item, cur_l in zip(active_items, lens, strict=True):
            k_t, v_t = item["kv_pairs"][li]
            pad = max_l - cur_l
            if pad > 0:
                zp = torch.zeros(
                    (1, k_t.shape[1], pad, k_t.shape[3]),
                    dtype=k_t.dtype,
                    device=k_t.device,
                )
                k_list.append(torch.cat([zp, k_t], dim=2))
                v_list.append(torch.cat([zp, v_t], dim=2))
            else:
                k_list.append(k_t)
                v_list.append(v_t)
        mc.update(torch.cat(k_list, dim=0), torch.cat(v_list, dim=0), li)
    am_rows = [([0] * (max_l - cur_l) + [1] * (cur_l + 1)) for cur_l in lens]
    pos_rows = [[cur_l] for cur_l in lens]
    tok_rows = [[item["cur_tok"]] for item in active_items]
    return (
        mc,
        torch.tensor(tok_rows, dtype=torch.long, device="cuda"),
        torch.tensor(am_rows, dtype=torch.long, device="cuda"),
        torch.tensor(pos_rows, dtype=torch.long, device="cuda"),
    )


def _split_cache_to_items(cache_obj: Any, active_items: list[dict[str, Any]]) -> None:
    """Slice updated batched ``DynamicCache`` back into per-request tensors (dropping left pads)."""
    pairs = _extract_kv_pairs(cache_obj)
    for bi, item in enumerate(active_items):
        new_l = int(item["kv_len"]) + 1
        item["kv_pairs"] = [
            (k[bi : bi + 1, :, -new_l:, :].contiguous(), v[bi : bi + 1, :, -new_l:, :].contiguous())
            for (k, v) in pairs
        ]
        item["kv_len"] = new_l


def _worker_single_batch(args: argparse.Namespace) -> dict[str, Any]:
    """Monolithic worker supporting ``C>=1`` batched decode, static split, or work-conserving pull.

    If ``--pull-stdin`` is set, reads ``{"req_idx": k}`` / ``{"stop": true}`` lines from stdin
    and emits ``{"event":"done", ...}`` after each completed request so the orchestrator can
    drive a shared work-conserving queue with zero extra network ports.
    """
    torch, model, tokenizer, prep, pre_cool = _load_model_overlapped_with_cool(
        args.model_path, target_c=args.thermal_target_c, max_wait_s=300.0
    )
    req_indices = (
        [int(x) for x in args.req_indices.split(",") if x.strip()] if args.req_indices else [0]
    )
    prompt_style = args.prompt_style
    prompt_cache: dict[int, list[int]] = {}

    def _get_prompt(ridx: int) -> list[int]:
        if ridx not in prompt_cache:
            prompt_cache[ridx] = build_exact_crossover_prompt(
                tokenizer, args.seq_len, request_idx=ridx, style=prompt_style
            )
        return prompt_cache[ridx]

    # Pre-build prompts outside thermal monitor window!
    for ridx in req_indices:
        _get_prompt(ridx)
    if args.pull_stdin:
        for ridx in range(args.max_prefetch_prompts):
            _get_prompt(ridx)

    # Handshake for synchronized start in concurrent modes.
    print(json.dumps({"event": "ready", "prep": prep, "pre_cool": pre_cool}), flush=True)
    go_line = sys.stdin.readline()
    if not go_line:
        raise RuntimeError("missing GO signal on stdin")
    go_msg = json.loads(go_line)
    if go_msg.get("cmd") != "go":
        raise RuntimeError(f"unexpected start cmd: {go_msg!r}")

    mon_interval = 1.0 if args.sustained_seconds > 0 else 0.2
    mon = ThermalMonitorV21(interval_s=mon_interval, abort_temp_c=SUSTAINED_ABORT_TEMP_C)
    mon.start()
    t_wave0 = time.monotonic()
    completed: list[dict[str, Any]] = []
    vram_spill_reason: str | None = None
    try:
        if args.pull_stdin:
            # Work-conserving dynamic pull: 1 request at a time OR continuous batching.
            pending_in: queue.Queue[dict[str, Any]] = queue.Queue()

            def _reader() -> None:
                while True:
                    ln = sys.stdin.readline()
                    if not ln:
                        pending_in.put({"cmd": "stop"})
                        return
                    pending_in.put(json.loads(ln))

            threading.Thread(target=_reader, daemon=True).start()
            stop_requested = False
            active: list[dict[str, Any]] = []
            while not stop_requested or active:
                if not mon.check_health():
                    break
                # Pull available work when idle (or up to args.max_batch).
                while (not stop_requested) and len(active) < args.max_batch:
                    if not active:
                        msg = pending_in.get()
                    else:
                        try:
                            msg = pending_in.get_nowait()
                        except queue.Empty:
                            break
                    if msg.get("cmd") == "stop":
                        stop_requested = True
                        break
                    ridx = int(msg["req_idx"])
                    r_ids = _get_prompt(ridx)
                    r_start_s = time.monotonic() - t_wave0
                    inp = torch.tensor([r_ids], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    with torch.no_grad():
                        out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
                    torch.cuda.synchronize()
                    prefill_ms = (time.perf_counter() - tp0) * 1000.0
                    first_tok = int(torch.argmax(out.logits[0, -1]).item())
                    now_s = time.monotonic() - t_wave0
                    pairs = _extract_kv_pairs(_extract_output_cache(out))
                    del out, inp
                    ttft_val = (now_s - r_start_s) * 1000.0
                    item: dict[str, Any] = {
                        "req_idx": ridx,
                        "req_start_s": r_start_s,
                        "prefill_ms": prefill_ms,
                        "ttft_ms": ttft_val,
                        "first_tok_t": time.monotonic(),
                        "last_tok_t": time.monotonic(),
                        "itl_ms": [],
                        "tokens": [first_tok],
                        "cur_tok": first_tok,
                        "kv_pairs": [(k.contiguous(), v.contiguous()) for (k, v) in pairs],
                        "kv_len": len(r_ids),
                    }
                    if args.gen_len <= 1:
                        rec = {
                            "req_idx": ridx,
                            "done_s": round(time.monotonic() - t_wave0, 4),
                            "prefill_ms": round(prefill_ms, 4),
                            "ttft_ms": round(ttft_val, 4),
                            "itl_ms": [],
                            "tokens_count": 1,
                            "first_tokens": [first_tok],
                        }
                        completed.append(rec)
                        print(json.dumps({"event": "done", "req_idx": ridx}), flush=True)
                    else:
                        active.append(item)
                if not active:
                    continue
                # Execute one batched decode step.
                if len(active) == 1:
                    it = active[0]
                    from transformers.cache_utils import DynamicCache

                    sc = DynamicCache()
                    for li, (k, v) in enumerate(it["kv_pairs"]):
                        sc.update(k, v, li)
                    cur_t = torch.tensor([[it["cur_tok"]]], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        out = model(
                            input_ids=cur_t,
                            use_cache=True,
                            logits_to_keep=1,
                            **_forward_cache_kwargs(model, sc),
                        )
                    torch.cuda.synchronize()
                    now_t = time.monotonic()
                    ntok = int(torch.argmax(out.logits[0, -1]).item())
                    it["itl_ms"].append((now_t - it["last_tok_t"]) * 1000.0)
                    it["last_tok_t"] = now_t
                    it["tokens"].append(ntok)
                    it["cur_tok"] = ntok
                    it["kv_pairs"] = _extract_kv_pairs(_extract_output_cache(out))
                    it["kv_len"] += 1
                    del out, sc, cur_t
                else:
                    mc, cur_t, am, pos = _merge_caches_left_pad(torch, active)
                    cp = torch.tensor([am.shape[1] - 1], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        out = model(
                            input_ids=cur_t,
                            attention_mask=am,
                            position_ids=pos,
                            cache_position=cp,
                            use_cache=True,
                            logits_to_keep=1,
                            **_forward_cache_kwargs(model, mc),
                        )
                    torch.cuda.synchronize()
                    now_t = time.monotonic()
                    next_toks = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()
                    _split_cache_to_items(_extract_output_cache(out), active)
                    del out, mc, cur_t, am, pos, cp
                    for it, ntok in zip(active, next_toks, strict=True):
                        it["itl_ms"].append((now_t - it["last_tok_t"]) * 1000.0)
                        it["last_tok_t"] = now_t
                        it["tokens"].append(int(ntok))
                        it["cur_tok"] = int(ntok)
                still_active: list[dict[str, Any]] = []
                for it in active:
                    if len(it["tokens"]) >= args.gen_len:
                        completed.append(
                            {
                                "req_idx": it["req_idx"],
                                "done_s": round(time.monotonic() - t_wave0, 4),
                                "prefill_ms": round(it["prefill_ms"], 4),
                                "ttft_ms": round(it["ttft_ms"], 4),
                                "itl_ms": [round(x, 4) for x in it["itl_ms"]],
                                "tokens_count": len(it["tokens"]),
                                "first_tokens": it["tokens"][:8],
                            }
                        )
                        print(json.dumps({"event": "done", "req_idx": it["req_idx"]}), flush=True)
                    else:
                        still_active.append(it)
                active = still_active
        else:
            # Static list of req_indices (supports C=1 pure single & static 50/50 batched).
            queue_local = list(req_indices)
            active = []
            while queue_local or active:
                if not mon.check_health():
                    break
                while queue_local and len(active) < args.max_batch:
                    ridx = queue_local.pop(0)
                    r_ids = _get_prompt(ridx)
                    inp = torch.tensor([r_ids], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    tp0 = time.perf_counter()
                    with torch.no_grad():
                        out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
                    torch.cuda.synchronize()
                    prefill_ms = (time.perf_counter() - tp0) * 1000.0
                    first_tok = int(torch.argmax(out.logits[0, -1]).item())
                    now_t = time.monotonic()
                    pairs = _extract_kv_pairs(_extract_output_cache(out))
                    del out, inp
                    active.append(
                        {
                            "req_idx": ridx,
                            "prefill_ms": prefill_ms,
                            "ttft_ms": (now_t - t_wave0) * 1000.0,
                            "last_tok_t": now_t,
                            "itl_ms": [],
                            "tokens": [first_tok],
                            "cur_tok": first_tok,
                            "kv_pairs": [(k.contiguous(), v.contiguous()) for (k, v) in pairs],
                            "kv_len": len(r_ids),
                        }
                    )
                if len(active) == 1:
                    it = active[0]
                    from transformers.cache_utils import DynamicCache

                    sc = DynamicCache()
                    for li, (k, v) in enumerate(it["kv_pairs"]):
                        sc.update(k, v, li)
                    cur_t = torch.tensor([[it["cur_tok"]]], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        out = model(
                            input_ids=cur_t,
                            use_cache=True,
                            logits_to_keep=1,
                            **_forward_cache_kwargs(model, sc),
                        )
                    torch.cuda.synchronize()
                    now_t = time.monotonic()
                    ntok = int(torch.argmax(out.logits[0, -1]).item())
                    it["itl_ms"].append((now_t - it["last_tok_t"]) * 1000.0)
                    it["last_tok_t"] = now_t
                    it["tokens"].append(ntok)
                    it["cur_tok"] = ntok
                    it["kv_pairs"] = _extract_kv_pairs(_extract_output_cache(out))
                    it["kv_len"] += 1
                    del out, sc, cur_t
                else:
                    mc, cur_t, am, pos = _merge_caches_left_pad(torch, active)
                    cp = torch.tensor([am.shape[1] - 1], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        out = model(
                            input_ids=cur_t,
                            attention_mask=am,
                            position_ids=pos,
                            cache_position=cp,
                            use_cache=True,
                            logits_to_keep=1,
                            **_forward_cache_kwargs(model, mc),
                        )
                    torch.cuda.synchronize()
                    now_t = time.monotonic()
                    next_toks = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()
                    _split_cache_to_items(_extract_output_cache(out), active)
                    del out, mc, cur_t, am, pos, cp
                    for it, ntok in zip(active, next_toks, strict=True):
                        it["itl_ms"].append((now_t - it["last_tok_t"]) * 1000.0)
                        it["last_tok_t"] = now_t
                        it["tokens"].append(int(ntok))
                        it["cur_tok"] = int(ntok)
                still_active = []
                for it in active:
                    if len(it["tokens"]) >= args.gen_len:
                        completed.append(
                            {
                                "req_idx": it["req_idx"],
                                "done_s": round(time.monotonic() - t_wave0, 4),
                                "prefill_ms": round(it["prefill_ms"], 4),
                                "ttft_ms": round(it["ttft_ms"], 4),
                                "itl_ms": [round(x, 4) for x in it["itl_ms"]],
                                "tokens_count": len(it["tokens"]),
                                "first_tokens": it["tokens"][:8],
                            }
                        )
                    else:
                        still_active.append(it)
                active = still_active
    except torch.cuda.OutOfMemoryError as exc:
        vram_spill_reason = str(exc)[:300]
        torch.cuda.empty_cache()
    finally:
        samples = mon.stop()

    wall_s = max(1e-6, time.monotonic() - t_wave0)
    total_toks = sum(int(c["tokens_count"]) for c in completed)
    thermal = {
        **pre_cool,
        **summarize_thermal_v21(
            samples,
            reject_temp_c=(95.0 if args.sustained_seconds > 0 else args.thermal_reject_c),
            tokens_generated=total_toks,
            fallback_duration_s=wall_s,
        ),
    }
    raw_samples = (
        [
            {
                "elapsed_s": round(s.timestamp_s - t_wave0, 2),
                "temp_c": round(s.temp_c, 1),
                "sm_mhz": round(s.sm_mhz, 1),
                "power_w": round(s.power_w, 2),
                "throttle_mask": s.throttle_mask,
                "sw_thermal_slowdown": s.sw_thermal_slowdown,
            }
            for s in samples
        ]
        if args.sustained_seconds > 0
        else []
    )
    if vram_spill_reason is not None:
        return {
            "status": STATUS_VRAM_SPILL,
            "reason": vram_spill_reason,
            "thermal": thermal,
            "wall_s": round(wall_s, 4),
        }
    all_ttft = [float(c["ttft_ms"]) for c in completed]
    all_itl = [x for c in completed for x in c["itl_ms"]]
    # Compact completed records for sustained runs to avoid huge JSON.
    compact_reqs = [
        {
            "req_idx": c["req_idx"],
            "done_s": c["done_s"],
            "prefill_ms": c["prefill_ms"],
            "ttft_ms": c["ttft_ms"],
            "itl_p50": round(percentile(c["itl_ms"], 50.0), 4),
            "itl_p95": round(percentile(c["itl_ms"], 95.0), 4),
            "itl_p99": round(percentile(c["itl_ms"], 99.0), 4),
            "tokens_count": c["tokens_count"],
        }
        for c in completed
    ]
    if mon.emergency_abort:
        print(json.dumps({"event": "abort", "reason": mon.abort_reason}), flush=True)
    sb_status = (
        "thermal_abort"
        if mon.emergency_abort
        else ("ok" if (thermal["pure"] or args.sustained_seconds > 0) else "thermal_rejected")
    )
    return {
        "status": sb_status,
        "emergency_abort": mon.emergency_abort,
        "abort_reason": mon.abort_reason,
        "seq_len": args.seq_len,
        "gen_len": args.gen_len,
        "wall_s": round(wall_s, 4),
        "tokens_generated": total_toks,
        "tok_s": round(total_toks / wall_s, 4),
        "ttft_p50_ms": round(percentile(all_ttft, 50.0), 4),
        "ttft_p95_ms": round(percentile(all_ttft, 95.0), 4),
        "itl_p50_ms": round(percentile(all_itl, 50.0), 4),
        "itl_p95_ms": round(percentile(all_itl, 95.0), 4),
        "itl_p99_ms": round(percentile(all_itl, 99.0), 4),
        "requests": compact_reqs,
        "samples_1hz": raw_samples,
        "prep": prep,
        "thermal": thermal,
    }


def _worker_prefill_stream(args: argparse.Namespace) -> dict[str, Any]:
    """Prefill ``C`` requests sequentially (or sustained loop), Triton-encode, stream over TCP."""
    host, port_s = args.connect.rsplit(":", 1)
    port = int(port_s)
    torch, model, tokenizer, prep, pre_cool = _load_model_overlapped_with_cool(
        args.model_path, target_c=args.thermal_target_c, max_wait_s=300.0
    )
    from fabric.kv_codec_gpu import extract_kv_tensors_gpu, send_kv_gpu, warmup_gpu_codec

    staging_buf, codec_warm_ms = warmup_gpu_codec(
        device="cuda",
        backend="triton",
        head_dim=int(model.config.head_dim),
        staging_bytes=args.max_frame_bytes,
    )
    prep["codec_warmup_ms"] = round(codec_warm_ms, 3)
    enc = KvEncoding.parse(args.encoding)
    prompt_cache: dict[int, list[int]] = {}

    def _get_prompt(ridx: int) -> list[int]:
        if ridx not in prompt_cache:
            prompt_cache[ridx] = build_exact_crossover_prompt(
                tokenizer, args.seq_len, request_idx=(ridx % 32), style=args.prompt_style
            )
        return prompt_cache[ridx]

    count = args.concurrency if args.sustained_seconds <= 0 else 64
    for ridx in range(min(count, 32)):
        _get_prompt(ridx)

    # Wait for orchestrator GO AFTER both nodes finish parallel cool_p8 + load + warmup.
    print(json.dumps({"event": "ready", "prep": prep, "pre_cool": pre_cool}), flush=True)
    go_line = sys.stdin.readline()
    if not go_line:
        raise RuntimeError("missing GO signal on stdin")
    sock = socket.create_connection((host, port), timeout=120.0)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16 * 1024 * 1024)
    sock.sendall(b"G")

    mon_interval = 1.0 if args.sustained_seconds > 0 else 0.2
    mon = ThermalMonitorV21(interval_s=mon_interval, abort_temp_c=SUSTAINED_ABORT_TEMP_C)
    mon.start()
    t0 = time.monotonic()
    sent_recs: list[dict[str, Any]] = []
    vram_spill_reason: str | None = None
    try:
        with TcpZeroCopyTransport(
            sock, max_frame_bytes=args.max_frame_bytes, io_timeout_s=180.0
        ) as tr:
            assert isinstance(tr, TcpZeroCopyTransport)
            ridx = 0
            while True:
                if not mon.check_health():
                    break
                if args.sustained_seconds > 0:
                    if time.monotonic() - t0 >= args.sustained_seconds:
                        break
                    # Backpressure gate: wait for decode ack if queue full (sent via 1-byte credit).
                elif ridx >= args.concurrency:
                    break
                r_ids = _get_prompt(ridx)
                inp = torch.tensor([r_ids], dtype=torch.long, device="cuda")
                torch.cuda.synchronize()
                tp0 = time.perf_counter()
                with torch.no_grad():
                    out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
                torch.cuda.synchronize()
                prefill_ms = (time.perf_counter() - tp0) * 1000.0
                first_tok = int(torch.argmax(out.logits[0, -1]).item())
                gpu_kv = extract_kv_tensors_gpu(_extract_output_cache(out), device="cuda")
                dense_bytes = gpu_kv.shape.dense_bytes()
                del out, inp
                req_id = f"v21-r{ridx}-{enc.cli_name}-s{args.seq_len}"
                receipt, enc_t, chunk_count, wire_bytes = send_kv_gpu(
                    tr,
                    req_id,
                    gpu_kv.keys,
                    gpu_kv.values,
                    enc,
                    model_id=args.profile,
                    wire_version=SCHEMA_V2,
                    checksum_mode=ChecksumMode.CRC32C,
                    max_frame_bytes=args.max_frame_bytes,
                    backend="triton",
                    staging_buffer=staging_buf,
                )
                del gpu_kv
                _send_len_json(
                    tr._sock,
                    {
                        "done": False,
                        "req_idx": ridx,
                        "first_token_id": first_tok,
                        "prefill_ms": round(prefill_ms, 4),
                        "encode_ms": round(enc_t.total_ms, 4),
                        "transfer_ms": round(receipt.transfer_ms, 4),
                        "wire_bytes": wire_bytes,
                        "dense_bytes": dense_bytes,
                        "chunk_count": chunk_count,
                        "crc32c_hex": receipt.crc32c_hex,
                        "sent_elapsed_s": round(time.monotonic() - t0, 4),
                    },
                    deadline=time.monotonic() + 60.0,
                )
                sent_recs.append(
                    {
                        "req_idx": ridx,
                        "prefill_ms": round(prefill_ms, 4),
                        "encode_ms": round(enc_t.total_ms, 4),
                        "transfer_ms": round(receipt.transfer_ms, 4),
                        "throughput_gbps": round(receipt.throughput_gbps, 4),
                        "wire_bytes": wire_bytes,
                        "dense_bytes": dense_bytes,
                        "chunk_count": chunk_count,
                        "crc32c_hex": receipt.crc32c_hex,
                    }
                )
                ridx += 1
                if args.sustained_seconds > 0 and ridx >= args.concurrency:
                    cred = sys.stdin.readline()
                    if not cred or json.loads(cred).get("cmd") == "stop":
                        break
            # Closing transport cleanly signals EOF to decode worker.
    except torch.cuda.OutOfMemoryError as exc:
        vram_spill_reason = str(exc)[:300]
        torch.cuda.empty_cache()
    except OSError as exc:
        # Decode may close early on VRAM spill.
        if vram_spill_reason is None:
            vram_spill_reason = f"transport_closed:{exc}"
    finally:
        samples = mon.stop()

    wall_s = max(1e-6, time.monotonic() - t0)
    thermal = {
        **pre_cool,
        **summarize_thermal_v21(
            samples,
            reject_temp_c=(95.0 if args.sustained_seconds > 0 else args.thermal_reject_c),
            tokens_generated=len(sent_recs),
            fallback_duration_s=wall_s,
        ),
    }
    raw_samples = (
        [
            {
                "elapsed_s": round(s.timestamp_s - t0, 2),
                "temp_c": round(s.temp_c, 1),
                "sm_mhz": round(s.sm_mhz, 1),
                "power_w": round(s.power_w, 2),
                "throttle_mask": s.throttle_mask,
                "sw_thermal_slowdown": s.sw_thermal_slowdown,
            }
            for s in samples
        ]
        if args.sustained_seconds > 0
        else []
    )
    if vram_spill_reason is not None and not vram_spill_reason.startswith("transport_closed:"):
        return {
            "status": STATUS_VRAM_SPILL,
            "reason": vram_spill_reason,
            "thermal": thermal,
            "sent": sent_recs,
        }
    if mon.emergency_abort:
        print(json.dumps({"event": "abort", "reason": mon.abort_reason}), flush=True)
    pf_status = (
        "thermal_abort"
        if mon.emergency_abort
        else ("ok" if (thermal["pure"] or args.sustained_seconds > 0) else "thermal_rejected")
    )
    return {
        "status": pf_status,
        "emergency_abort": mon.emergency_abort,
        "abort_reason": mon.abort_reason,
        "sent_count": len(sent_recs),
        "sent": sent_recs,
        "samples_1hz": raw_samples,
        "prep": prep,
        "thermal": thermal,
    }


def _worker_decode_stream(args: argparse.Namespace) -> dict[str, Any]:
    """Receive ``MAGKV02\\0`` snapshots on background thread & run batched dynamic decode."""
    host, port_s = args.bind.rsplit(":", 1)
    port = int(port_s)
    # Bind listener FIRST so prefill can launch concurrently during cool_p8 + model load!
    listener, bound_port = TcpZeroCopyTransport.listen_and_accept(
        host, port, accept_timeout_s=360.0
    )
    print(json.dumps({"event": "listening", "port": bound_port}), flush=True)
    torch, model, _tokenizer, prep, pre_cool = _load_model_overlapped_with_cool(
        args.model_path, target_c=args.thermal_target_c, max_wait_s=300.0
    )
    from fabric.kv_codec_gpu import to_transformers_dynamic_cache_gpu, warmup_gpu_codec

    _stg, codec_warm_ms = warmup_gpu_codec(
        device="cuda",
        backend="triton",
        head_dim=int(model.config.head_dim),
        staging_bytes=0,
    )
    del _stg
    prep["codec_warmup_ms"] = round(codec_warm_ms, 3)
    print(json.dumps({"event": "ready", "prep": prep, "pre_cool": pre_cool}), flush=True)

    ready_q: queue.Queue[dict[str, Any]] = queue.Queue()
    recv_errors: list[BaseException] = []
    vram_spill_box: list[str] = []

    with listener:
        conn, _ = listener.accept()
        # Synchronize t0 on exact 1-byte GO marker from prefill!
        go_byte = bytearray(1)
        _recv_exact_into(conn, go_byte, deadline=time.monotonic() + 300.0)
        t0 = time.monotonic()
        mon_interval = 1.0 if args.sustained_seconds > 0 else 0.2
        mon = ThermalMonitorV21(interval_s=mon_interval, abort_temp_c=SUSTAINED_ABORT_TEMP_C)
        mon.start()

        def _recv_loop() -> None:
            try:
                with TcpZeroCopyTransport(
                    conn, max_frame_bytes=args.max_frame_bytes, io_timeout_s=180.0
                ) as tr:
                    assert isinstance(tr, TcpZeroCopyTransport)
                    while True:
                        if args.sustained_seconds <= 0 and len(recv_meta) >= args.concurrency:
                            break
                        try:
                            req_id, _hdr, gpu_kv, dec_kv_ms, rec, _gt = tr.recv_snapshot_gpu(
                                device="cuda",
                                backend="triton",
                                max_decoded_bytes=args.max_decoded_bytes,
                            )
                        except EOFError:
                            break
                        except (RuntimeError, ValueError) as exc:
                            recv_errors.append(exc)
                            break
                        except OSError as exc:
                            if (
                                not mon.emergency_abort
                                and args.sustained_seconds <= 0
                                and len(recv_meta) < args.concurrency
                            ):
                                recv_errors.append(exc)
                            break
                        handoff = _recv_len_json(tr._sock, deadline=time.monotonic() + 60.0)
                        if handoff.get("done"):
                            break
                        recv_done_s = time.monotonic() - t0
                        item_meta = {
                            "request_id": req_id,
                            "req_idx": int(handoff["req_idx"]),
                            "first_tok": int(handoff["first_token_id"]),
                            "prefill_ms": float(handoff["prefill_ms"]),
                            "encode_ms": float(handoff["encode_ms"]),
                            "transfer_ms": float(rec.transfer_ms),
                            "decode_kv_ms": float(dec_kv_ms),
                            "wire_bytes": int(rec.wire_bytes),
                            "chunk_count": int(rec.chunk_count),
                            "crc32c_ok": bool(rec.crc32c_ok),
                            "crc32c_hex": str(rec.crc32c_hex),
                            "throughput_gbps": float(rec.throughput_gbps),
                            "sent_elapsed_s": float(handoff.get("sent_elapsed_s", 0.0)),
                            "recv_done_s": recv_done_s,
                            "gpu_kv": gpu_kv,
                        }
                        recv_meta.append({k: v for k, v in item_meta.items() if k != "gpu_kv"})
                        ready_q.put(item_meta)
            except torch.cuda.OutOfMemoryError as exc:
                vram_spill_box.append(str(exc)[:300])
                torch.cuda.empty_cache()
            except BaseException as exc:
                recv_errors.append(exc)
            finally:
                ready_q.put({"eof": True})

        recv_meta: list[dict[str, Any]] = []
        rthread = threading.Thread(target=_recv_loop, daemon=True)
        rthread.start()

        completed: list[dict[str, Any]] = []
        active: list[dict[str, Any]] = []
        eof_seen = False
        try:
            while not (eof_seen and not active):
                if (not mon.check_health()) or vram_spill_box:
                    break
                while (not eof_seen) and len(active) < args.max_batch:
                    if not active:
                        msg = ready_q.get(timeout=180.0)
                    else:
                        try:
                            msg = ready_q.get_nowait()
                        except queue.Empty:
                            break
                    if msg.get("eof"):
                        eof_seen = True
                        break
                    gkv = msg.pop("gpu_kv")
                    tw0 = time.perf_counter()
                    cache_obj = to_transformers_dynamic_cache_gpu(gkv)
                    torch.cuda.synchronize()
                    wrap_ms = (time.perf_counter() - tw0) * 1000.0
                    pairs = _extract_kv_pairs(cache_obj)
                    del gkv, cache_obj
                    now_t = time.monotonic()
                    req_origin_s = max(
                        0.0,
                        float(msg["sent_elapsed_s"])
                        - (
                            float(msg["prefill_ms"])
                            + float(msg["encode_ms"])
                            + float(msg["transfer_ms"])
                        )
                        / 1000.0,
                    )
                    service_ttft_ms = (now_t - t0 - req_origin_s) * 1000.0
                    burst_ttft_ms = (now_t - t0) * 1000.0
                    eff_ttft_ms = service_ttft_ms if args.sustained_seconds > 0 else burst_ttft_ms
                    active.append(
                        {
                            **msg,
                            "decode_wrap_ms": round(wrap_ms, 4),
                            "ttft_ms": eff_ttft_ms,
                            "service_ttft_ms": service_ttft_ms,
                            "last_tok_t": now_t,
                            "itl_ms": [],
                            "tokens": [msg["first_tok"]],
                            "cur_tok": msg["first_tok"],
                            "kv_pairs": [(k.contiguous(), v.contiguous()) for (k, v) in pairs],
                            "kv_len": args.seq_len,
                        }
                    )
                if not active:
                    continue
                if len(active) == 1:
                    it = active[0]
                    from transformers.cache_utils import DynamicCache

                    sc = DynamicCache()
                    for li, (k, v) in enumerate(it["kv_pairs"]):
                        sc.update(k, v, li)
                    cur_t = torch.tensor([[it["cur_tok"]]], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        out = model(
                            input_ids=cur_t,
                            use_cache=True,
                            logits_to_keep=1,
                            **_forward_cache_kwargs(model, sc),
                        )
                    torch.cuda.synchronize()
                    now_t = time.monotonic()
                    ntok = int(torch.argmax(out.logits[0, -1]).item())
                    it["itl_ms"].append((now_t - it["last_tok_t"]) * 1000.0)
                    it["last_tok_t"] = now_t
                    it["tokens"].append(ntok)
                    it["cur_tok"] = ntok
                    it["kv_pairs"] = _extract_kv_pairs(_extract_output_cache(out))
                    it["kv_len"] += 1
                    del out, sc, cur_t
                else:
                    mc, cur_t, am, pos = _merge_caches_left_pad(torch, active)
                    cp = torch.tensor([am.shape[1] - 1], dtype=torch.long, device="cuda")
                    torch.cuda.synchronize()
                    with torch.no_grad():
                        out = model(
                            input_ids=cur_t,
                            attention_mask=am,
                            position_ids=pos,
                            cache_position=cp,
                            use_cache=True,
                            logits_to_keep=1,
                            **_forward_cache_kwargs(model, mc),
                        )
                    torch.cuda.synchronize()
                    now_t = time.monotonic()
                    next_toks = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()
                    _split_cache_to_items(_extract_output_cache(out), active)
                    del out, mc, cur_t, am, pos, cp
                    for it, ntok in zip(active, next_toks, strict=True):
                        it["itl_ms"].append((now_t - it["last_tok_t"]) * 1000.0)
                        it["last_tok_t"] = now_t
                        it["tokens"].append(int(ntok))
                        it["cur_tok"] = int(ntok)
                still_active = []
                for it in active:
                    if len(it["tokens"]) >= args.gen_len:
                        completed.append(
                            {
                                "req_idx": it["req_idx"],
                                "done_s": round(time.monotonic() - t0, 4),
                                "prefill_ms": round(it["prefill_ms"], 4),
                                "encode_ms": round(it["encode_ms"], 4),
                                "transfer_ms": round(it["transfer_ms"], 4),
                                "decode_kv_ms": round(it["decode_kv_ms"] + it["decode_wrap_ms"], 4),
                                "wire_bytes": it["wire_bytes"],
                                "chunk_count": it["chunk_count"],
                                "crc32c_ok": it["crc32c_ok"],
                                "crc32c_hex": it["crc32c_hex"],
                                "throughput_gbps": round(it["throughput_gbps"], 4),
                                "ttft_ms": round(it["ttft_ms"], 4),
                                "itl_p50": round(percentile(it["itl_ms"], 50.0), 4),
                                "itl_p95": round(percentile(it["itl_ms"], 95.0), 4),
                                "itl_p99": round(percentile(it["itl_ms"], 99.0), 4),
                                "itl_ms_raw": [round(x, 4) for x in it["itl_ms"]]
                                if args.sustained_seconds <= 0
                                else [],
                                "tokens_count": len(it["tokens"]),
                                "first_tokens": it["tokens"][:8],
                            }
                        )
                        if args.sustained_seconds > 0:
                            print(
                                json.dumps({"event": "done", "req_idx": it["req_idx"]}),
                                flush=True,
                            )
                    else:
                        still_active.append(it)
                active = still_active
        except torch.cuda.OutOfMemoryError as exc:
            vram_spill_box.append(str(exc)[:300])
            torch.cuda.empty_cache()
        finally:
            if rthread.is_alive():
                with contextlib.suppress(OSError):
                    conn.shutdown(socket.SHUT_RDWR)
                rthread.join(timeout=5.0)
            samples = mon.stop()

    wall_s = max(1e-6, time.monotonic() - t0)
    total_toks = sum(int(c["tokens_count"]) for c in completed)
    thermal = {
        **pre_cool,
        **summarize_thermal_v21(
            samples,
            reject_temp_c=(95.0 if args.sustained_seconds > 0 else args.thermal_reject_c),
            tokens_generated=total_toks,
            fallback_duration_s=wall_s,
        ),
    }
    raw_samples = (
        [
            {
                "elapsed_s": round(s.timestamp_s - t0, 2),
                "temp_c": round(s.temp_c, 1),
                "sm_mhz": round(s.sm_mhz, 1),
                "power_w": round(s.power_w, 2),
                "throttle_mask": s.throttle_mask,
                "sw_thermal_slowdown": s.sw_thermal_slowdown,
            }
            for s in samples
        ]
        if args.sustained_seconds > 0
        else []
    )
    if vram_spill_box:
        return {
            "status": STATUS_VRAM_SPILL,
            "reason": vram_spill_box[0],
            "thermal": thermal,
            "wall_s": round(wall_s, 4),
        }
    if recv_errors:
        raise recv_errors[0]
    if mon.emergency_abort:
        print(json.dumps({"event": "abort", "reason": mon.abort_reason}), flush=True)
    all_ttft = [float(c["ttft_ms"]) for c in completed]
    all_itl = [x for c in completed for x in c["itl_ms_raw"]]
    expected_ok = (
        bool(completed)
        and (args.sustained_seconds > 0 or len(completed) == args.concurrency)
        and all(bool(c["crc32c_ok"]) for c in completed)
    )
    dec_status = (
        "thermal_abort"
        if mon.emergency_abort
        else (
            "error_integrity"
            if not expected_ok
            else ("ok" if (thermal["pure"] or args.sustained_seconds > 0) else "thermal_rejected")
        )
    )
    return {
        "status": dec_status,
        "emergency_abort": mon.emergency_abort,
        "abort_reason": mon.abort_reason,
        "seq_len": args.seq_len,
        "gen_len": args.gen_len,
        "concurrency": args.concurrency,
        "wall_s": round(wall_s, 4),
        "tokens_generated": total_toks,
        "tok_s": round(total_toks / wall_s, 4),
        "ttft_p50_ms": round(percentile(all_ttft, 50.0), 4),
        "ttft_p95_ms": round(percentile(all_ttft, 95.0), 4),
        "itl_p50_ms": round(
            percentile(all_itl, 50.0)
            if all_itl
            else percentile([float(c["itl_p50"]) for c in completed], 50.0),
            4,
        ),
        "itl_p95_ms": round(
            percentile(all_itl, 95.0)
            if all_itl
            else percentile([float(c["itl_p95"]) for c in completed], 95.0),
            4,
        ),
        "itl_p99_ms": round(
            percentile(all_itl, 99.0)
            if all_itl
            else percentile([float(c["itl_p99"]) for c in completed], 99.0),
            4,
        ),
        "crc32c_all_ok": expected_ok,
        "requests": [{k: v for k, v in c.items() if k != "itl_ms_raw"} for c in completed],
        "samples_1hz": raw_samples,
        "prep": prep,
        "thermal": thermal,
    }


def _read_final_json_line(stdout_text: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return dict(json.loads(ln))
    raise RuntimeError(f"no JSON object found in stdout tail: {stdout_text[-500:]!r}")


class _RemoteOrchestrator:
    """SSH orchestrator for the two GPU workers."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._ssh_ctrl_dir = tempfile.mkdtemp(prefix="fabric-ssh-")
        atexit.register(shutil.rmtree, self._ssh_ctrl_dir, True)
        self.nodes = {
            "node_a": {
                "ssh": args.node_a_ssh,
                "tcp_ip": args.node_a_tcp_ip,
                "python": args.node_a_python,
                "model": args.node_a_model,
            },
            "node_b": {
                "ssh": args.node_b_ssh,
                "tcp_ip": args.node_b_tcp_ip,
                "python": args.node_b_python,
                "model": args.node_b_model,
            },
        }
        self.remote_dir = args.remote_dir

    def _script(self, node: str) -> list[str]:
        return [
            self.nodes[node]["python"],
            f"{self.remote_dir}/scripts/run_fabric_v21_crossover.py",
        ]

    def _popen_ssh(self, node: str, cmd_args: list[str]) -> subprocess.Popen[str]:
        remote = " ".join(shlex.quote(x) for x in [*self._script(node), *cmd_args])
        ctrl_path = f"{self._ssh_ctrl_dir}/cm-%C"
        return subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ControlMaster=auto",
                "-o",
                "ControlPersist=30m",
                "-o",
                f"ControlPath={ctrl_path}",
                self.nodes[node]["ssh"],
                remote,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def run_single(
        self,
        node: str,
        *,
        seq_len: int,
        gen_len: int,
        prompt_style: str = "chat",
        max_batch: int = 1,
    ) -> dict[str, Any]:
        for attempt in range(1, self.args.max_thermal_retries + 2):
            proc = self._popen_ssh(
                node,
                [
                    "--worker-mode",
                    "single_batch",
                    "--model-path",
                    self.nodes[node]["model"],
                    "--seq-len",
                    str(seq_len),
                    "--gen-len",
                    str(gen_len),
                    "--prompt-style",
                    prompt_style,
                    "--req-indices",
                    "0",
                    "--max-batch",
                    str(max_batch),
                    "--max-frame-bytes",
                    str(self.args.max_frame_bytes),
                    "--max-decoded-bytes",
                    str(self.args.max_decoded_bytes),
                    "--thermal-target-c",
                    str(self.args.thermal_target_c),
                    "--thermal-reject-c",
                    str(self.args.thermal_reject_c),
                ],
            )
            assert proc.stdout is not None and proc.stdin is not None
            ready = proc.stdout.readline()
            if not ready:
                err = proc.communicate(timeout=30)[1]
                raise RuntimeError(f"single worker failed on {node}: {err}")
            proc.stdin.write(json.dumps({"cmd": "go"}) + "\n")
            proc.stdin.flush()
            out, err = proc.communicate(timeout=600)
            if proc.returncode != 0:
                raise RuntimeError(f"single worker exit {proc.returncode} on {node}: {err}")
            res = _read_final_json_line(out)
            res["attempt"] = attempt
            if (
                res.get("status") in ("ok", STATUS_VRAM_SPILL, "thermal_abort")
                or res.get("emergency_abort")
            ):
                return res
        return res

    def run_disagg(
        self,
        prefill_node: str,
        decode_node: str,
        *,
        seq_len: int,
        gen_len: int,
        encoding: str,
        concurrency: int = 1,
        max_batch: int | None = None,
        prompt_style: str = "chat",
    ) -> dict[str, Any]:
        eff_batch = concurrency if max_batch is None else max_batch
        bind_ip = self.nodes[decode_node]["tcp_ip"]
        for attempt in range(1, self.args.max_thermal_retries + 2):
            d_proc = self._popen_ssh(
                decode_node,
                [
                    "--worker-mode",
                    "decode_stream",
                    "--bind",
                    f"{bind_ip}:{self.args.oob_port}",
                    "--model-path",
                    self.nodes[decode_node]["model"],
                    "--seq-len",
                    str(seq_len),
                    "--gen-len",
                    str(gen_len),
                    "--concurrency",
                    str(concurrency),
                    "--max-batch",
                    str(eff_batch),
                    "--max-frame-bytes",
                    str(self.args.max_frame_bytes),
                    "--max-decoded-bytes",
                    str(self.args.max_decoded_bytes),
                    "--thermal-target-c",
                    str(self.args.thermal_target_c),
                    "--thermal-reject-c",
                    str(self.args.thermal_reject_c),
                ],
            )
            assert d_proc.stdout is not None
            listen_line = d_proc.stdout.readline()
            if not listen_line:
                err = d_proc.communicate(timeout=30)[1]
                raise RuntimeError(f"decode worker failed on {decode_node}: {err}")
            bound_port = int(json.loads(listen_line)["port"])
            p_proc = self._popen_ssh(
                prefill_node,
                [
                    "--worker-mode",
                    "prefill_stream",
                    "--connect",
                    f"{bind_ip}:{bound_port}",
                    "--encoding",
                    encoding,
                    "--profile",
                    self.args.profile,
                    "--model-path",
                    self.nodes[prefill_node]["model"],
                    "--seq-len",
                    str(seq_len),
                    "--gen-len",
                    str(gen_len),
                    "--concurrency",
                    str(concurrency),
                    "--prompt-style",
                    prompt_style,
                    "--max-frame-bytes",
                    str(self.args.max_frame_bytes),
                    "--max-decoded-bytes",
                    str(self.args.max_decoded_bytes),
                    "--thermal-target-c",
                    str(self.args.thermal_target_c),
                    "--thermal-reject-c",
                    str(self.args.thermal_reject_c),
                ],
            )
            assert p_proc.stdout is not None and p_proc.stdin is not None
            assert d_proc.stdout is not None
            d_ready = d_proc.stdout.readline()
            p_ready = p_proc.stdout.readline()
            if not d_ready:
                err = d_proc.communicate(timeout=30)[1]
                p_proc.terminate()
                p_proc.communicate(timeout=30)
                raise RuntimeError(f"decode worker ready failed on {decode_node}: {err}")
            if not p_ready:
                err = p_proc.communicate(timeout=30)[1]
                d_proc.terminate()
                d_proc.communicate(timeout=30)
                raise RuntimeError(f"prefill worker failed on {prefill_node}: {err}")
            p_proc.stdin.write(json.dumps({"cmd": "go"}) + "\n")
            p_proc.stdin.flush()
            p_out, p_err = p_proc.communicate(timeout=900)
            d_out, d_err = d_proc.communicate(timeout=900)
            if d_proc.returncode != 0:
                raise RuntimeError(f"decode exit {d_proc.returncode}: {d_err}")
            if p_proc.returncode != 0:
                raise RuntimeError(f"prefill exit {p_proc.returncode}: {p_err}")
            p_res = _read_final_json_line(p_out)
            d_res = _read_final_json_line(d_out)
            if p_res.get("status") == STATUS_VRAM_SPILL or d_res.get("status") == STATUS_VRAM_SPILL:
                return {
                    "status": STATUS_VRAM_SPILL,
                    "reason": str(p_res.get("reason") or d_res.get("reason")),
                    "prefill": p_res,
                    "decode": d_res,
                    "attempt": attempt,
                }
            comb_e = float(p_res["thermal"]["energy_j"]) + float(d_res["thermal"]["energy_j"])
            tot_tok = int(d_res.get("tokens_generated", 0))
            crc_ok = bool(d_res.get("crc32c_all_ok", False))
            tokens_complete = tot_tok == concurrency * gen_len
            pure = (
                (p_res.get("status") == "ok")
                and (d_res.get("status") == "ok")
                and crc_ok
                and tokens_complete
            )
            disagg_status = (
                "thermal_abort"
                if (p_res.get("emergency_abort") or d_res.get("emergency_abort"))
                else (
                    "error_integrity"
                    if (
                        p_res.get("status") == "ok"
                        and d_res.get("status") == "ok"
                        and not (crc_ok and tokens_complete)
                    )
                    else ("ok" if pure else "thermal_rejected")
                )
            )
            out = {
                "status": disagg_status,
                "attempt": attempt,
                "seq_len": seq_len,
                "gen_len": gen_len,
                "concurrency": concurrency,
                "encoding": encoding,
                "system_tok_s": float(d_res["tok_s"]),
                "end_to_end_tok_s": float(d_res["tok_s"]),
                "ttft_p50_ms": float(d_res["ttft_p50_ms"]),
                "ttft_p95_ms": float(d_res["ttft_p95_ms"]),
                "itl_p50_ms": float(d_res["itl_p50_ms"]),
                "itl_p95_ms": float(d_res["itl_p95_ms"]),
                "itl_p99_ms": float(d_res["itl_p99_ms"]),
                "combined_energy_j": round(comb_e, 6),
                "combined_joules_per_token": round(comb_e / max(1, tot_tok), 6),
                "crc32c_all_ok": crc_ok,
                "prefill": p_res,
                "decode": d_res,
            }
            if pure or disagg_status in ("thermal_abort", "error_integrity"):
                return out
        return out

    def run_dual_independent(
        self,
        *,
        seq_len: int,
        gen_len: int,
        concurrency: int,
        work_conserving: bool,
        prompt_style: str = "chat",
    ) -> dict[str, Any]:
        """Run dual-independent baseline: static 50/50 split OR shared work-conserving queue."""
        for attempt in range(1, self.args.max_thermal_retries + 2):
            if not work_conserving:
                idxs_a = [i for i in range(concurrency) if i % 2 == 0]
                idxs_b = [i for i in range(concurrency) if i % 2 == 1]
                procs: dict[str, subprocess.Popen[str]] = {}
                for node, idxs in (("node_a", idxs_a), ("node_b", idxs_b)):
                    if not idxs:
                        continue
                    procs[node] = self._popen_ssh(
                        node,
                        [
                            "--worker-mode",
                            "single_batch",
                            "--model-path",
                            self.nodes[node]["model"],
                            "--seq-len",
                            str(seq_len),
                            "--gen-len",
                            str(gen_len),
                            "--prompt-style",
                            prompt_style,
                            "--req-indices",
                            ",".join(str(i) for i in idxs),
                            "--max-batch",
                            str(len(idxs)),
                            "--max-frame-bytes",
                            str(self.args.max_frame_bytes),
                            "--max-decoded-bytes",
                            str(self.args.max_decoded_bytes),
                            "--thermal-target-c",
                            str(self.args.thermal_target_c),
                            "--thermal-reject-c",
                            str(self.args.thermal_reject_c),
                        ],
                    )
                for node, pr in procs.items():
                    assert pr.stdout is not None
                    if not pr.stdout.readline():
                        err = pr.communicate(timeout=30)[1]
                        raise RuntimeError(f"dual 50/50 ready failed on {node}: {err}")
                t0 = time.monotonic()
                for pr in procs.values():
                    assert pr.stdin is not None
                    pr.stdin.write(json.dumps({"cmd": "go"}) + "\n")
                    pr.stdin.flush()
                results_ab: dict[str, dict[str, Any]] = {}
                for node, pr in procs.items():
                    out, err = pr.communicate(timeout=900)
                    if pr.returncode != 0:
                        raise RuntimeError(f"dual 50/50 exit {pr.returncode} on {node}: {err}")
                    results_ab[node] = _read_final_json_line(out)
                wall_s = max(1e-6, time.monotonic() - t0)
            else:
                # Shared work-conserving queue over SSH stdin/stdout!
                shared_q: queue.Queue[int] = queue.Queue()
                for i in range(concurrency):
                    shared_q.put(i)
                max_b = max(1, (concurrency + 1) // 2)
                procs_wc = {}
                for node in ("node_a", "node_b"):
                    procs_wc[node] = self._popen_ssh(
                        node,
                        [
                            "--worker-mode",
                            "single_batch",
                            "--model-path",
                            self.nodes[node]["model"],
                            "--seq-len",
                            str(seq_len),
                            "--gen-len",
                            str(gen_len),
                            "--prompt-style",
                            prompt_style,
                            "--pull-stdin",
                            "--max-prefetch-prompts",
                            str(concurrency),
                            "--max-batch",
                            str(max_b),
                            "--max-frame-bytes",
                            str(self.args.max_frame_bytes),
                            "--max-decoded-bytes",
                            str(self.args.max_decoded_bytes),
                            "--thermal-target-c",
                            str(self.args.thermal_target_c),
                            "--thermal-reject-c",
                            str(self.args.thermal_reject_c),
                        ],
                    )
                for node, pr in procs_wc.items():
                    assert pr.stdout is not None
                    if not pr.stdout.readline():
                        err = pr.communicate(timeout=30)[1]
                        raise RuntimeError(f"dual wc ready failed on {node}: {err}")
                t0 = time.monotonic()
                q_lock = threading.Lock()
                # Feed initial GO + initial work items (fill up to max_b; refill on done).
                results_ab = {}
                done_counts = {"node_a": 0, "node_b": 0}
                wc_errs: list[BaseException] = []

                def _feed_worker(
                    n: str,
                    pr: subprocess.Popen[str],
                    _max_b: int = max_b,
                    _q_lock: threading.Lock = q_lock,
                    _shared_q: queue.Queue[int] = shared_q,
                    _done_counts: dict[str, int] = done_counts,
                    _results_ab: dict[str, dict[str, Any]] = results_ab,
                    _wc_errs: list[BaseException] = wc_errs,
                ) -> None:
                    try:
                        assert pr.stdin is not None and pr.stdout is not None
                        pr.stdin.write(json.dumps({"cmd": "go"}) + "\n")
                        in_flight = 0
                        for _ in range(_max_b):
                            with _q_lock:
                                if _shared_q.empty():
                                    break
                                idx = _shared_q.get_nowait()
                            pr.stdin.write(json.dumps({"req_idx": idx}) + "\n")
                            in_flight += 1
                        pr.stdin.flush()
                        if in_flight == 0:
                            pr.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                            pr.stdin.flush()
                        lines: list[str] = []
                        stop_sent = in_flight == 0
                        for ln in pr.stdout:
                            s = ln.strip()
                            if not s:
                                continue
                            if s.startswith('{"event": "done"') or s.startswith('{"event":"done"'):
                                _done_counts[n] += 1
                                in_flight -= 1
                                with _q_lock:
                                    if not _shared_q.empty():
                                        idx = _shared_q.get_nowait()
                                        with contextlib.suppress(BrokenPipeError, OSError):
                                            pr.stdin.write(json.dumps({"req_idx": idx}) + "\n")
                                            pr.stdin.flush()
                                        in_flight += 1
                                    elif not stop_sent:
                                        with contextlib.suppress(BrokenPipeError, OSError):
                                            pr.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                                            pr.stdin.flush()
                                        stop_sent = True
                            else:
                                lines.append(s)
                        if not stop_sent:
                            with contextlib.suppress(BrokenPipeError, OSError):
                                pr.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                                pr.stdin.flush()
                        _out, err = pr.communicate(timeout=60)
                        if pr.returncode != 0:
                            raise RuntimeError(f"dual wc exit {pr.returncode} on {n}: {err}")
                        _results_ab[n] = _read_final_json_line("\n".join(lines))
                    except BaseException as exc:
                        _wc_errs.append(exc)

                ta = threading.Thread(target=_feed_worker, args=("node_a", procs_wc["node_a"]))
                tb = threading.Thread(target=_feed_worker, args=("node_b", procs_wc["node_b"]))
                ta.start()
                tb.start()
                ta.join(timeout=960)
                tb.join(timeout=960)
                if ta.is_alive() or tb.is_alive():
                    for pr_kill in procs_wc.values():
                        with contextlib.suppress(OSError):
                            pr_kill.terminate()
                    raise RuntimeError("dual_indep_work_conserving worker thread timed out")
                wall_s = max(1e-6, time.monotonic() - t0)
                if wc_errs:
                    raise wc_errs[0]

            if any(r.get("status") == STATUS_VRAM_SPILL for r in results_ab.values()):
                return {
                    "status": STATUS_VRAM_SPILL,
                    "reason": "vram_spill_on_dual_node",
                    "attempt": attempt,
                    "nodes": results_ab,
                }
            # Combine true wave throughput using max node wall_s (synchronized GO).
            eff_wall = max(float(r.get("wall_s", wall_s)) for r in results_ab.values())
            tot_tok = sum(int(r.get("tokens_generated", 0)) for r in results_ab.values())
            comb_e = sum(float(r["thermal"]["energy_j"]) for r in results_ab.values())
            all_ttft = [
                float(rq["ttft_ms"]) for r in results_ab.values() for rq in r.get("requests", [])
            ]
            all_p50 = [float(r.get("itl_p50_ms", 0.0)) for r in results_ab.values()]
            all_p95 = [float(r.get("itl_p95_ms", 0.0)) for r in results_ab.values()]
            all_p99 = [float(r.get("itl_p99_ms", 0.0)) for r in results_ab.values()]
            any_abort = any(
                bool(r.get("emergency_abort")) or r.get("status") == "thermal_abort"
                for r in results_ab.values()
            )
            abort_reason = next(
                (r.get("abort_reason") for r in results_ab.values() if r.get("abort_reason")),
                None,
            )
            pure = (not any_abort) and all(r.get("status") == "ok" for r in results_ab.values())
            dual_status = "thermal_abort" if any_abort else ("ok" if pure else "thermal_rejected")
            result_dict: dict[str, Any] = {
                "status": dual_status,
                "emergency_abort": any_abort,
                "abort_reason": abort_reason,
                "attempt": attempt,
                "seq_len": seq_len,
                "gen_len": gen_len,
                "concurrency": concurrency,
                "work_conserving": work_conserving,
                "wall_s": round(eff_wall, 4),
                "system_tok_s": round(tot_tok / max(1e-6, eff_wall), 4),
                "ttft_p50_ms": round(percentile(all_ttft, 50.0), 4),
                "ttft_p95_ms": round(percentile(all_ttft, 95.0), 4),
                "itl_p50_ms": round(max(all_p50) if all_p50 else 0.0, 4),
                "itl_p95_ms": round(max(all_p95) if all_p95 else 0.0, 4),
                "itl_p99_ms": round(max(all_p99) if all_p99 else 0.0, 4),
                "combined_energy_j": round(comb_e, 6),
                "combined_joules_per_token": round(comb_e / max(1, tot_tok), 6),
                "node_a_reqs": len(results_ab.get("node_a", {}).get("requests", [])),
                "node_b_reqs": len(results_ab.get("node_b", {}).get("requests", [])),
                "nodes": results_ab,
            }
            if pure or any_abort:
                return result_dict
        return result_dict

    def run_sustained_arm(
        self,
        arm_id: str,
        *,
        duration_s: int,
        seq_len: int,
        gen_len: int,
        concurrency: int,
    ) -> dict[str, Any]:
        """Run one 15-min sustained-load arm with 1 Hz dual-GPU telemetry & minute buckets."""
        if arm_id in ("dual_indep_work_conserving", "dual_indep_50_50"):
            work_cons = arm_id == "dual_indep_work_conserving"
            max_b = max(1, (concurrency + 1) // 2)
            procs = {}
            for node in ("node_a", "node_b"):
                procs[node] = self._popen_ssh(
                    node,
                    [
                        "--worker-mode",
                        "single_batch",
                        "--model-path",
                        self.nodes[node]["model"],
                        "--seq-len",
                        str(seq_len),
                        "--gen-len",
                        str(gen_len),
                        "--prompt-style",
                        "chat",
                        "--pull-stdin",
                        "--max-prefetch-prompts",
                        "32",
                        "--max-batch",
                        str(max_b),
                        "--sustained-seconds",
                        str(duration_s),
                        "--max-frame-bytes",
                        str(self.args.max_frame_bytes),
                        "--max-decoded-bytes",
                        str(self.args.max_decoded_bytes),
                        "--thermal-target-c",
                        str(self.args.thermal_target_c),
                        "--thermal-reject-c",
                        "95.0",
                    ],
                )
            for node, pr in procs.items():
                assert pr.stdout is not None
                if not pr.stdout.readline():
                    err = pr.communicate(timeout=30)[1]
                    raise RuntimeError(f"sustained ready failed on {node}: {err}")
            t0 = time.monotonic()
            next_idx = 0
            q_lock = threading.Lock()
            results_ab: dict[str, dict[str, Any]] = {}
            errs: list[BaseException] = []

            abort_evt = threading.Event()

            def _stop_all_peers() -> None:
                abort_evt.set()
                for peer_pr in procs.values():
                    if peer_pr.stdin is not None:
                        with contextlib.suppress(BrokenPipeError, OSError, ValueError):
                            peer_pr.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                            peer_pr.stdin.flush()

            def _next_req() -> int | None:
                nonlocal next_idx
                if abort_evt.is_set() or (time.monotonic() - t0 >= duration_s):
                    return None
                with q_lock:
                    val = next_idx % 32
                    next_idx += 1
                    return val

            def _drive(n: str, pr: subprocess.Popen[str]) -> None:
                try:
                    assert pr.stdin is not None and pr.stdout is not None
                    with contextlib.suppress(BrokenPipeError, OSError):
                        pr.stdin.write(json.dumps({"cmd": "go"}) + "\n")
                        for _slot_i in range(max_b):
                            r = _next_req()
                            if r is not None:
                                use_r = (
                                    (r * 2 + (0 if n == "node_a" else 1)) % 32
                                    if not work_cons
                                    else r
                                )
                                pr.stdin.write(json.dumps({"req_idx": use_r}) + "\n")
                        pr.stdin.flush()
                    lines: list[str] = []
                    stopped = False
                    for ln in pr.stdout:
                        s = ln.strip()
                        if not s:
                            continue
                        if s.startswith('{"event": "abort"') or s.startswith('{"event":"abort"'):
                            _stop_all_peers()
                            continue
                        if s.startswith('{"event": "done"') or s.startswith('{"event":"done"'):
                            r = _next_req()
                            if r is not None:
                                use_r = (
                                    (r * 2 + (0 if n == "node_a" else 1)) % 32
                                    if not work_cons
                                    else r
                                )
                                with contextlib.suppress(BrokenPipeError, OSError):
                                    pr.stdin.write(json.dumps({"req_idx": use_r}) + "\n")
                                    pr.stdin.flush()
                            elif not stopped:
                                with contextlib.suppress(BrokenPipeError, OSError):
                                    pr.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                                    pr.stdin.flush()
                                stopped = True
                        else:
                            lines.append(s)
                    if not stopped:
                        with contextlib.suppress(BrokenPipeError, OSError):
                            pr.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                            pr.stdin.flush()
                    _out, err = pr.communicate(timeout=120)
                    if pr.returncode != 0:
                        _stop_all_peers()
                        raise RuntimeError(f"sustained exit {pr.returncode} on {n}: {err}")
                    parsed = _read_final_json_line("\n".join(lines))
                    results_ab[n] = parsed
                    if parsed.get("emergency_abort"):
                        _stop_all_peers()
                except BaseException as exc:
                    _stop_all_peers()
                    errs.append(exc)

            ta = threading.Thread(target=_drive, args=("node_a", procs["node_a"]))
            tb = threading.Thread(target=_drive, args=("node_b", procs["node_b"]))
            ta.start()
            tb.start()
            ta.join(timeout=duration_s + 300)
            tb.join(timeout=duration_s + 300)
            if ta.is_alive() or tb.is_alive():
                _stop_all_peers()
                for peer_pr in procs.values():
                    with contextlib.suppress(OSError):
                        peer_pr.terminate()
                raise RuntimeError("sustained dual_indep worker thread timed out")
            if errs:
                raise errs[0]
            return _summarize_sustained(
                arm_id,
                duration_s,
                seq_len,
                gen_len,
                concurrency,
                results_ab["node_a"],
                results_ab["node_b"],
            )

        # Sustained pipelined_disagg_k8v4!
        bind_ip = self.nodes["node_b"]["tcp_ip"]
        d_proc = self._popen_ssh(
            "node_b",
            [
                "--worker-mode",
                "decode_stream",
                "--bind",
                f"{bind_ip}:{self.args.oob_port}",
                "--model-path",
                self.nodes["node_b"]["model"],
                "--seq-len",
                str(seq_len),
                "--gen-len",
                str(gen_len),
                "--concurrency",
                str(concurrency),
                "--max-batch",
                str(concurrency),
                "--sustained-seconds",
                str(duration_s),
                "--max-frame-bytes",
                str(self.args.max_frame_bytes),
                "--max-decoded-bytes",
                str(self.args.max_decoded_bytes),
                "--thermal-target-c",
                str(self.args.thermal_target_c),
                "--thermal-reject-c",
                "95.0",
            ],
        )
        assert d_proc.stdout is not None
        listen_line = d_proc.stdout.readline()
        if not listen_line:
            err = d_proc.communicate(timeout=30)[1]
            raise RuntimeError(f"sustained decode listen failed: {err}")
        bound_port = int(json.loads(listen_line)["port"])
        p_proc = self._popen_ssh(
            "node_a",
            [
                "--worker-mode",
                "prefill_stream",
                "--connect",
                f"{bind_ip}:{bound_port}",
                "--encoding",
                "k8v4",
                "--profile",
                self.args.profile,
                "--model-path",
                self.nodes["node_a"]["model"],
                "--seq-len",
                str(seq_len),
                "--gen-len",
                str(gen_len),
                "--concurrency",
                str(concurrency),
                "--sustained-seconds",
                str(duration_s),
                "--max-frame-bytes",
                str(self.args.max_frame_bytes),
                "--max-decoded-bytes",
                str(self.args.max_decoded_bytes),
                "--thermal-target-c",
                str(self.args.thermal_target_c),
                "--thermal-reject-c",
                "95.0",
            ],
        )
        assert p_proc.stdout is not None and p_proc.stdin is not None
        assert d_proc.stdout is not None
        if not d_proc.stdout.readline():
            err = d_proc.communicate(timeout=30)[1]
            p_proc.terminate()
            p_proc.communicate(timeout=30)
            raise RuntimeError(f"sustained decode ready failed: {err}")
        if not p_proc.stdout.readline():
            err = p_proc.communicate(timeout=30)[1]
            d_proc.terminate()
            d_proc.communicate(timeout=30)
            raise RuntimeError(f"sustained prefill ready failed: {err}")
        p_proc.stdin.write(json.dumps({"cmd": "go"}) + "\n")
        p_proc.stdin.flush()
        d_lines: list[str] = []
        p_lines: list[str] = []
        abort_evt = threading.Event()
        p_lock = threading.Lock()

        def _stop_disagg_peers() -> None:
            abort_evt.set()
            if p_proc.stdin is None:
                return
            with p_lock, contextlib.suppress(BrokenPipeError, OSError):
                p_proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                p_proc.stdin.flush()

        def _watch_prefill() -> None:
            assert p_proc.stdout is not None
            for pln in p_proc.stdout:
                ps = pln.strip()
                if not ps:
                    continue
                if ps.startswith('{"event": "abort"') or ps.startswith('{"event":"abort"'):
                    _stop_disagg_peers()
                    continue
                p_lines.append(ps)

        p_watcher = threading.Thread(target=_watch_prefill, daemon=True)
        p_watcher.start()
        t0 = time.monotonic()
        for ln in d_proc.stdout:
            s = ln.strip()
            if not s:
                continue
            if s.startswith('{"event": "abort"') or s.startswith('{"event":"abort"'):
                _stop_disagg_peers()
                continue
            if s.startswith('{"event": "done"') or s.startswith('{"event":"done"'):
                with p_lock, contextlib.suppress(BrokenPipeError, OSError):
                    if abort_evt.is_set() or (time.monotonic() - t0 >= duration_s):
                        p_proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                    else:
                        p_proc.stdin.write(json.dumps({"cmd": "credit"}) + "\n")
                    p_proc.stdin.flush()
            else:
                d_lines.append(s)
        _stop_disagg_peers()
        p_watcher.join(timeout=duration_s + 300)
        if p_watcher.is_alive():
            with contextlib.suppress(OSError):
                p_proc.terminate()
            raise RuntimeError("sustained prefill watcher timed out")
        assert p_proc.stderr is not None and d_proc.stderr is not None
        p_err = p_proc.stderr.read()
        d_err = d_proc.stderr.read()
        p_rc = p_proc.wait(timeout=120)
        d_rc = d_proc.wait(timeout=120)
        if p_rc != 0 or d_rc != 0:
            raise RuntimeError(f"sustained disagg error: p={p_err} d={d_err}")
        p_res = _read_final_json_line("\n".join(p_lines))
        d_res = _read_final_json_line("\n".join(d_lines))
        return _summarize_sustained(arm_id, duration_s, seq_len, gen_len, concurrency, p_res, d_res)


def _summarize_sustained(
    arm_id: str,
    duration_s: int,
    seq_len: int,
    gen_len: int,
    concurrency: int,
    res_a: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    is_disagg = "disagg" in arm_id
    reqs = (
        list(res_b.get("requests", []))
        if is_disagg
        else list(res_a.get("requests", [])) + list(res_b.get("requests", []))
    )
    sa = list(res_a.get("samples_1hz", []))
    sb = list(res_b.get("samples_1hz", []))
    n_min = max(1, int(math.ceil(duration_s / 60.0)))
    buckets: list[dict[str, Any]] = []
    for m in range(1, n_min + 1):
        lo_s, hi_s = (m - 1) * 60.0, m * 60.0
        m_reqs = [r for r in reqs if lo_s <= float(r["done_s"]) < hi_s]
        m_sa = [s for s in sa if lo_s <= float(s["elapsed_s"]) < hi_s]
        m_sb = [s for s in sb if lo_s <= float(s["elapsed_s"]) < hi_s]
        m_tok = sum(int(r["tokens_count"]) for r in m_reqs)
        m_ea = sum(float(s["power_w"]) for s in m_sa)
        m_eb = sum(float(s["power_w"]) for s in m_sb)
        m_ttft = [float(r["ttft_ms"]) for r in m_reqs]
        m_itl_p50 = [float(r["itl_p50"]) for r in m_reqs]
        m_itl_p95 = [float(r["itl_p95"]) for r in m_reqs]
        m_itl_p99 = [float(r["itl_p99"]) for r in m_reqs]
        a_aborted = bool(res_a.get("emergency_abort"))
        b_aborted = bool(res_b.get("emergency_abort"))
        a_status = "ok" if m_sa else ("missing_post_abort" if a_aborted else "missing")
        b_status = "ok" if m_sb else ("missing_post_abort" if b_aborted else "missing")
        buckets.append(
            {
                "minute": m,
                "requests_completed": len(m_reqs),
                "tokens_generated": m_tok,
                "tok_s": round(m_tok / 60.0, 4),
                "ttft_p50_ms": round(percentile(m_ttft, 50.0), 3),
                "ttft_p95_ms": round(percentile(m_ttft, 95.0), 3),
                "itl_p50_ms": round(percentile(m_itl_p50, 50.0), 3),
                "itl_p95_ms": round(percentile(m_itl_p95, 95.0), 3),
                "itl_p99_ms": round(percentile(m_itl_p99, 99.0), 3),
                "node_a_valid_samples": len(m_sa),
                "node_b_valid_samples": len(m_sb),
                "node_a_telemetry_status": a_status,
                "node_b_telemetry_status": b_status,
                "node_a_mean_sm_mhz": (
                    round(sum(float(s["sm_mhz"]) for s in m_sa) / len(m_sa), 1) if m_sa else None
                ),
                "node_b_mean_sm_mhz": (
                    round(sum(float(s["sm_mhz"]) for s in m_sb) / len(m_sb), 1) if m_sb else None
                ),
                "node_a_max_temp_c": (
                    round(max(float(s["temp_c"]) for s in m_sa), 1) if m_sa else None
                ),
                "node_b_max_temp_c": (
                    round(max(float(s["temp_c"]) for s in m_sb), 1) if m_sb else None
                ),
                "node_a_mean_power_w": (
                    round(sum(float(s["power_w"]) for s in m_sa) / len(m_sa), 2) if m_sa else None
                ),
                "node_b_mean_power_w": (
                    round(sum(float(s["power_w"]) for s in m_sb) / len(m_sb), 2) if m_sb else None
                ),
                "combined_j_per_tok": (
                    round((m_ea + m_eb) / m_tok, 4) if (m_tok > 0 and m_sa and m_sb) else None
                ),
            }
        )

    def _throttle_info(samples: list[dict[str, Any]]) -> dict[str, Any]:
        sw_hits = [float(s["elapsed_s"]) for s in samples if s.get("sw_thermal_slowdown")]
        hw_hits = [
            float(s["elapsed_s"])
            for s in samples
            if int(s.get("throttle_mask", 0))
            & (HW_THERMAL_SLOWDOWN_BIT | HW_POWER_BRAKE_SLOWDOWN_BIT)
        ]
        return {
            "sw_thermal_onset_s": round(sw_hits[0], 1) if sw_hits else None,
            "sw_thermal_duration_s": len(sw_hits),
            "hw_throttle_duration_s": len(hw_hits),
            "max_temp_c": round(max(float(s["temp_c"]) for s in samples), 1) if samples else None,
            "min_sm_mhz": round(min(float(s["sm_mhz"]) for s in samples), 1) if samples else None,
            "max_sm_mhz": round(max(float(s["sm_mhz"]) for s in samples), 1) if samples else None,
            "samples_count": len(samples),
        }

    tot_tok = sum(int(r["tokens_count"]) for r in reqs)
    tot_e = float(res_a["thermal"]["energy_j"]) + float(res_b["thermal"]["energy_j"])
    m1 = buckets[0]
    m_last = buckets[-1]
    steady = buckets[-5:] if len(buckets) >= 5 else buckets
    decay_pct = (
        ((m_last["tok_s"] - m1["tok_s"]) / max(1e-9, m1["tok_s"])) * 100.0 if m1["tok_s"] else 0.0
    )
    a_m1_sm = m1["node_a_mean_sm_mhz"]
    a_ml_sm = m_last["node_a_mean_sm_mhz"]
    b_m1_sm = m1["node_b_mean_sm_mhz"]
    b_ml_sm = m_last["node_b_mean_sm_mhz"]
    a_sm_drift: float | None = (
        round(((a_ml_sm - a_m1_sm) / max(1.0, a_m1_sm)) * 100.0, 2)
        if (a_m1_sm is not None and a_ml_sm is not None)
        else None
    )
    b_sm_drift: float | None = (
        round(((b_ml_sm - b_m1_sm) / max(1.0, b_m1_sm)) * 100.0, 2)
        if (b_m1_sm is not None and b_ml_sm is not None)
        else None
    )
    a_steady_vals = [
        float(b["node_a_max_temp_c"]) for b in steady if b["node_a_max_temp_c"] is not None
    ]
    b_steady_vals = [
        float(b["node_b_max_temp_c"]) for b in steady if b["node_b_max_temp_c"] is not None
    ]
    return {
        "arm_id": arm_id,
        "arm_label": f"{arm_id} (S={seq_len}, G={gen_len}, C={concurrency})",
        "duration_s": duration_s,
        "seq_len": seq_len,
        "gen_len": gen_len,
        "concurrency": concurrency,
        "emergency_abort": bool(res_a.get("emergency_abort") or res_b.get("emergency_abort")),
        "abort_reason": res_a.get("abort_reason") or res_b.get("abort_reason"),
        "total_requests": len(reqs),
        "total_tokens": tot_tok,
        "overall_tok_s": round(tot_tok / max(1.0, float(duration_s)), 4),
        "total_energy_j": round(tot_e, 3),
        "overall_combined_j_per_tok": round(tot_e / max(1, tot_tok), 4),
        "min1_tok_s": m1["tok_s"],
        "min_last_tok_s": m_last["tok_s"],
        "tok_s_decay_pct": round(decay_pct, 2),
        "node_a_sm_drift_pct": a_sm_drift,
        "node_b_sm_drift_pct": b_sm_drift,
        "node_a_steady_temp_c": (
            round(sum(a_steady_vals) / len(a_steady_vals), 1) if a_steady_vals else None
        ),
        "node_b_steady_temp_c": (
            round(sum(b_steady_vals) / len(b_steady_vals), 1) if b_steady_vals else None
        ),
        "node_a_throttle": _throttle_info(sa),
        "node_b_throttle": _throttle_info(sb),
        "node_a_pre_cool": {
            k: v
            for k, v in res_a["thermal"].items()
            if k.startswith("pre_") or k.startswith("cool_")
        },
        "node_b_pre_cool": {
            k: v
            for k, v in res_b["thermal"].items()
            if k.startswith("pre_") or k.startswith("cool_")
        },
        "minute_buckets": buckets,
    }


def _aggregate_stage1_cell(trials: list[dict[str, Any]], key: str) -> dict[str, Any]:
    ok_trials = [t for t in trials if t.get("status") == "ok"]
    if not ok_trials:
        spill = [t for t in trials if t.get("status") == STATUS_VRAM_SPILL]
        return {
            "status": STATUS_VRAM_SPILL if spill else "thermal_rejected",
            "n_ok": 0,
            "reason": spill[0].get("reason") if spill else "all_attempts_rejected",
        }
    vals = [float(t[key]) for t in ok_trials]
    jtoks = [
        float(t.get("combined_joules_per_token", t.get("thermal", {}).get("joules_per_token", 0.0)))
        for t in ok_trials
    ]
    ttfts = [float(t.get("ttft_p50_ms", 0.0)) for t in ok_trials]
    ttft95s = [float(t.get("ttft_p95_ms", ttfts[i])) for i, t in enumerate(ok_trials)]
    itl50 = [float(t.get("itl_p50_ms", 0.0)) for t in ok_trials]
    itl95 = [float(t.get("itl_p95_ms", 0.0)) for t in ok_trials]
    itl99 = [float(t.get("itl_p99_ms", 0.0)) for t in ok_trials]
    return {
        "status": "ok",
        "n_ok": len(ok_trials),
        f"median_{key}": round(percentile(vals, 50.0), 4),
        "values": [round(v, 4) for v in vals],
        "median_ttft_p50_ms": round(percentile(ttfts, 50.0), 3),
        "median_ttft_p95_ms": round(percentile(ttft95s, 50.0), 3),
        "median_itl_p50_ms": round(percentile(itl50, 50.0), 3),
        "median_itl_p95_ms": round(percentile(itl95, 50.0), 3),
        "median_itl_p99_ms": round(percentile(itl99, 50.0), 3),
        "median_joules_per_token": round(percentile(jtoks, 50.0), 4),
    }


def _run_phase_stage1(orch: _RemoteOrchestrator, args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(20261221)
    # Slice 1: Context sweep (G=128, C=1, Chat) across S in {512, 2048, 4096, 8192, 16384}
    ctx_summary: list[dict[str, Any]] = []
    ctx_raw: list[dict[str, Any]] = []
    ctx_arms = (
        ("single_a", lambda s: orch.run_single("node_a", seq_len=s, gen_len=128)),
        ("single_b", lambda s: orch.run_single("node_b", seq_len=s, gen_len=128)),
        (
            "disagg_ab_fp16",
            lambda s: orch.run_disagg("node_a", "node_b", seq_len=s, gen_len=128, encoding="fp16"),
        ),
        (
            "disagg_ab_k8v4",
            lambda s: orch.run_disagg("node_a", "node_b", seq_len=s, gen_len=128, encoding="k8v4"),
        ),
        (
            "disagg_ab_k4v4_l01",
            lambda s: orch.run_disagg(
                "node_a", "node_b", seq_len=s, gen_len=128, encoding="k4v4_l01"
            ),
        ),
        (
            "disagg_ba_k8v4",
            lambda s: orch.run_disagg("node_b", "node_a", seq_len=s, gen_len=128, encoding="k8v4"),
        ),
    )
    for s_len in (512, 2048, 4096, 8192, 16384):
        per_arm: dict[str, list[dict[str, Any]]] = {aid: [] for aid, _ in ctx_arms}
        spill_arms: set[str] = set()
        for rep in range(2):
            order = list(ctx_arms)
            rng.shuffle(order)
            for aid, fn in order:
                if aid in spill_arms:
                    continue
                res = fn(s_len)
                res_row = {"arm_id": aid, "seq_len": s_len, "gen_len": 128, "rep": rep, **res}
                if "tok_s" in res and "end_to_end_tok_s" not in res:
                    res_row["end_to_end_tok_s"] = res["tok_s"]
                per_arm[aid].append(res_row)
                ctx_raw.append(res_row)
                if res.get("status") == STATUS_VRAM_SPILL:
                    spill_arms.add(aid)
                print(
                    f"[S1-CTX] s={s_len} rep={rep} arm={aid} status={res.get('status')} "
                    f"e2e={res_row.get('end_to_end_tok_s', 0)} "
                    f"att={res.get('attempt', 1)}",
                    file=sys.stderr,
                    flush=True,
                )
        for aid, _ in ctx_arms:
            agg = _aggregate_stage1_cell(per_arm[aid], "end_to_end_tok_s")
            ctx_summary.append(
                {"arm_id": aid, "seq_len": s_len, "gen_len": 128, "concurrency": 1, **agg}
            )

    # Slice 2: Generation-length sweep (S=4096, C=1, Coding) across G in {128, 256, 512}
    gen_summary: list[dict[str, Any]] = []
    gen_raw: list[dict[str, Any]] = []
    gen_arms = (
        (
            "single_a",
            lambda g: orch.run_single("node_a", seq_len=4096, gen_len=g, prompt_style="coding"),
        ),
        (
            "single_b",
            lambda g: orch.run_single("node_b", seq_len=4096, gen_len=g, prompt_style="coding"),
        ),
        (
            "disagg_ab_k8v4",
            lambda g: orch.run_disagg(
                "node_a", "node_b", seq_len=4096, gen_len=g, encoding="k8v4", prompt_style="coding"
            ),
        ),
    )
    for g_len in (128, 256, 512):
        per_arm = {aid: [] for aid, _ in gen_arms}
        for rep in range(2):
            order_g = list(gen_arms)
            rng.shuffle(order_g)
            for aid, fn in order_g:
                res = fn(g_len)
                res_row = {"arm_id": aid, "seq_len": 4096, "gen_len": g_len, "rep": rep, **res}
                if "tok_s" in res and "end_to_end_tok_s" not in res:
                    res_row["end_to_end_tok_s"] = res["tok_s"]
                per_arm[aid].append(res_row)
                gen_raw.append(res_row)
                print(
                    f"[S1-GEN] g={g_len} rep={rep} arm={aid} status={res.get('status')} "
                    f"e2e={res_row.get('end_to_end_tok_s', 0)} "
                    f"att={res.get('attempt', 1)}",
                    file=sys.stderr,
                    flush=True,
                )
        for aid, _ in gen_arms:
            agg = _aggregate_stage1_cell(per_arm[aid], "end_to_end_tok_s")
            gen_summary.append(
                {"arm_id": aid, "seq_len": 4096, "gen_len": g_len, "concurrency": 1, **agg}
            )

    # Slice 3: Concurrency & Pipelining sweep (S in {2048, 4096}, G=128, C in {1, 2, 4, 8, 16})
    conc_summary: list[dict[str, Any]] = []
    conc_raw: list[dict[str, Any]] = []
    for s_len in (2048, 4096):
        for c_val in (1, 2, 4, 8, 16):
            c_arms: tuple[tuple[str, Callable[[], dict[str, Any]]], ...]
            if c_val == 1:
                c_arms = (
                    (
                        "dual_indep_50_50",
                        functools.partial(orch.run_single, "node_b", seq_len=s_len, gen_len=128),
                    ),
                    (
                        "pipelined_disagg_k8v4",
                        functools.partial(
                            orch.run_disagg,
                            "node_a",
                            "node_b",
                            seq_len=s_len,
                            gen_len=128,
                            encoding="k8v4",
                            concurrency=1,
                        ),
                    ),
                )
            else:
                c_arms = (
                    (
                        "dual_indep_50_50",
                        functools.partial(
                            orch.run_dual_independent,
                            seq_len=s_len,
                            gen_len=128,
                            concurrency=c_val,
                            work_conserving=False,
                        ),
                    ),
                    (
                        "dual_indep_work_conserving",
                        functools.partial(
                            orch.run_dual_independent,
                            seq_len=s_len,
                            gen_len=128,
                            concurrency=c_val,
                            work_conserving=True,
                        ),
                    ),
                    (
                        "pipelined_disagg_k8v4",
                        functools.partial(
                            orch.run_disagg,
                            "node_a",
                            "node_b",
                            seq_len=s_len,
                            gen_len=128,
                            encoding="k8v4",
                            concurrency=c_val,
                        ),
                    ),
                )
            per_arm_c: dict[str, list[dict[str, Any]]] = {aid: [] for aid, _ in c_arms}
            spill_c: set[str] = set()
            for rep in range(2):
                order_c = list(c_arms)
                rng.shuffle(order_c)
                for aid, fn in order_c:
                    if aid in spill_c:
                        continue
                    res = fn()
                    res_row = {
                        "arm_id": aid,
                        "seq_len": s_len,
                        "gen_len": 128,
                        "concurrency": c_val,
                        "rep": rep,
                        **res,
                    }
                    if "tok_s" in res and "system_tok_s" not in res:
                        res_row["system_tok_s"] = res["tok_s"]
                    per_arm_c[aid].append(res_row)
                    conc_raw.append(res_row)
                    if res.get("status") == STATUS_VRAM_SPILL:
                        spill_c.add(aid)
                    print(
                        f"[S1-CONC] s={s_len} c={c_val} rep={rep} arm={aid} "
                        f"status={res.get('status')} sys={res_row.get('system_tok_s', 0)} "
                        f"att={res.get('attempt', 1)}",
                        file=sys.stderr,
                        flush=True,
                    )
            for aid, _ in c_arms:
                agg = _aggregate_stage1_cell(per_arm_c[aid], "system_tok_s")
                conc_summary.append(
                    {"arm_id": aid, "seq_len": s_len, "gen_len": 128, "concurrency": c_val, **agg}
                )

    return {
        "schema": "fabric.v21.stage1_crossover.v1",
        "purpose": "discovery_scout_only_never_pooled_with_stage2",
        "n_per_cell": 2,
        "network": "10GbE MTU 9000 TCP",
        "codec_backend": "triton",
        "logits_to_keep": 1,
        "max_frame_bytes": args.max_frame_bytes,
        "max_decoded_bytes": args.max_decoded_bytes,
        "thermal_guard": {
            "cool_target_c": args.thermal_target_c,
            "cool_pstate": "P8",
            "reject_temp_c": args.thermal_reject_c,
            "throttle_mask_rejected": f"0x{THERMAL_THROTTLE_MASK:x}",
        },
        "context_sweep": ctx_summary,
        "gen_length_sweep": gen_summary,
        "concurrency_sweep": conc_summary,
        "raw_counts": {
            "context_trials": len(ctx_raw),
            "gen_length_trials": len(gen_raw),
            "concurrency_trials": len(conc_raw),
        },
        "raw_context_trials": [
            {k: v for k, v in r.items() if k not in ("requests", "samples_1hz")} for r in ctx_raw
        ],
        "raw_gen_length_trials": [
            {k: v for k, v in r.items() if k not in ("requests", "samples_1hz")} for r in gen_raw
        ],
        "raw_concurrency_trials": [
            {k: v for k, v in r.items() if k not in ("requests", "samples_1hz")} for r in conc_raw
        ],
    }


def _extract_metric(row: dict[str, Any], field: str) -> float:
    if field == "energy_j_per_tok":
        if "combined_joules_per_token" in row:
            return float(row["combined_joules_per_token"])
        return float(row.get("thermal", {}).get("joules_per_token", 0.0))
    return float(row[field])


def _run_phase_stage2(orch: _RemoteOrchestrator, args: argparse.Namespace) -> dict[str, Any]:
    """Fresh N=10 randomized complete-block paired confirmation (ZERO Stage 1 pooling!)."""
    n_pairs = args.stage2_n
    conc_s = args.stage2_conc_seq_len
    conc_c = args.stage2_conc_c
    rng = random.Random(20261222)

    blocks: list[dict[str, Any]] = [
        {
            "op_id": "op1_short_control_s512_g128",
            "seq_len": 512,
            "gen_len": 128,
            "concurrency": 1,
            "arms": {
                "single_b": lambda: orch.run_single("node_b", seq_len=512, gen_len=128),
                "disagg_ab_k8v4": lambda: orch.run_disagg(
                    "node_a", "node_b", seq_len=512, gen_len=128, encoding="k8v4"
                ),
            },
            "comparisons": [
                (
                    "op1_e2e_ab_vs_single_b",
                    "Short S=512 G=128: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "end_to_end_tok_s",
                    True,
                    PRACTICAL_THRESH_THROUGHPUT_PCT,
                ),
                (
                    "op1_ttft_ab_vs_single_b",
                    "Short S=512 G=128 TTFT: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "ttft_p50_ms",
                    False,
                    PRACTICAL_THRESH_LATENCY_PCT,
                ),
                (
                    "op1_energy_ab_vs_single_b",
                    "Short S=512 G=128 J/tok: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "energy_j_per_tok",
                    False,
                    PRACTICAL_THRESH_ENERGY_PCT,
                ),
            ],
        },
        {
            "op_id": "op2_crossover_s4096_g256_rcbd",
            "seq_len": 4096,
            "gen_len": 256,
            "concurrency": 1,
            "arms": {
                "single_b": lambda: orch.run_single(
                    "node_b", seq_len=4096, gen_len=256, prompt_style="coding"
                ),
                "disagg_ab_k8v4": lambda: orch.run_disagg(
                    "node_a",
                    "node_b",
                    seq_len=4096,
                    gen_len=256,
                    encoding="k8v4",
                    prompt_style="coding",
                ),
                "disagg_ba_k8v4": lambda: orch.run_disagg(
                    "node_b",
                    "node_a",
                    seq_len=4096,
                    gen_len=256,
                    encoding="k8v4",
                    prompt_style="coding",
                ),
            },
            "comparisons": [
                (
                    "op2_e2e_ab_vs_single_b",
                    "Crossover S=4096 G=256: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "end_to_end_tok_s",
                    True,
                    PRACTICAL_THRESH_THROUGHPUT_PCT,
                ),
                (
                    "op2_ttft_ab_vs_single_b",
                    "Crossover S=4096 G=256 TTFT: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "ttft_p50_ms",
                    False,
                    PRACTICAL_THRESH_LATENCY_PCT,
                ),
                (
                    "op2_e2e_ab_vs_ba_reversed",
                    "Placement S=4096 G=256: A->B vs Reversed B->A",
                    "disagg_ab_k8v4",
                    "disagg_ba_k8v4",
                    "end_to_end_tok_s",
                    True,
                    PRACTICAL_THRESH_THROUGHPUT_PCT,
                ),
                (
                    "op2_energy_ab_vs_single_b",
                    "Crossover S=4096 G=256 J/tok: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "energy_j_per_tok",
                    False,
                    PRACTICAL_THRESH_ENERGY_PCT,
                ),
            ],
        },
        {
            "op_id": "op3_long_ctx_s8192_g128",
            "seq_len": 8192,
            "gen_len": 128,
            "concurrency": 1,
            "arms": {
                "single_b": lambda: orch.run_single("node_b", seq_len=8192, gen_len=128),
                "disagg_ab_k8v4": lambda: orch.run_disagg(
                    "node_a", "node_b", seq_len=8192, gen_len=128, encoding="k8v4"
                ),
            },
            "comparisons": [
                (
                    "op3_e2e_ab_vs_single_b",
                    "Long S=8192 G=128: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "end_to_end_tok_s",
                    True,
                    PRACTICAL_THRESH_THROUGHPUT_PCT,
                ),
                (
                    "op3_ttft_ab_vs_single_b",
                    "Long S=8192 G=128 TTFT: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "ttft_p50_ms",
                    False,
                    PRACTICAL_THRESH_LATENCY_PCT,
                ),
                (
                    "op3_energy_ab_vs_single_b",
                    "Long S=8192 G=128 J/tok: A->B K8V4 vs Single B",
                    "disagg_ab_k8v4",
                    "single_b",
                    "energy_j_per_tok",
                    False,
                    PRACTICAL_THRESH_ENERGY_PCT,
                ),
            ],
        },
        {
            "op_id": f"op4_concurrent_s{conc_s}_c{conc_c}_g128",
            "seq_len": conc_s,
            "gen_len": 128,
            "concurrency": conc_c,
            "arms": {
                "dual_indep_50_50": lambda: orch.run_dual_independent(
                    seq_len=conc_s, gen_len=128, concurrency=conc_c, work_conserving=False
                ),
                "dual_indep_work_conserving": lambda: orch.run_dual_independent(
                    seq_len=conc_s, gen_len=128, concurrency=conc_c, work_conserving=True
                ),
                "pipelined_disagg_k8v4": lambda: orch.run_disagg(
                    "node_a",
                    "node_b",
                    seq_len=conc_s,
                    gen_len=128,
                    encoding="k8v4",
                    concurrency=conc_c,
                ),
            },
            "comparisons": [
                (
                    "op4_toks_pipe_vs_wc",
                    f"Conc S={conc_s} C={conc_c}: Pipelined vs Work-Cons",
                    "pipelined_disagg_k8v4",
                    "dual_indep_work_conserving",
                    "system_tok_s",
                    True,
                    PRACTICAL_THRESH_THROUGHPUT_PCT,
                ),
                (
                    "op4_toks_pipe_vs_5050",
                    f"Conc S={conc_s} C={conc_c}: Pipelined vs Static 50/50",
                    "pipelined_disagg_k8v4",
                    "dual_indep_50_50",
                    "system_tok_s",
                    True,
                    PRACTICAL_THRESH_THROUGHPUT_PCT,
                ),
                (
                    "op4_itl99_pipe_vs_wc",
                    f"Conc S={conc_s} C={conc_c} ITL p99: Pipelined vs Work-Cons",
                    "pipelined_disagg_k8v4",
                    "dual_indep_work_conserving",
                    "itl_p99_ms",
                    False,
                    PRACTICAL_THRESH_LATENCY_PCT,
                ),
                (
                    "op4_energy_pipe_vs_wc",
                    f"Conc S={conc_s} C={conc_c} J/tok: Pipelined vs Work-Cons",
                    "pipelined_disagg_k8v4",
                    "dual_indep_work_conserving",
                    "energy_j_per_tok",
                    False,
                    PRACTICAL_THRESH_ENERGY_PCT,
                ),
            ],
        },
    ]

    op_data: dict[str, Any] = {}
    all_comparisons: list[dict[str, Any]] = []
    for blk in blocks:
        op_id = blk["op_id"]
        arm_names = list(blk["arms"].keys())
        paired_records: list[dict[str, Any]] = []
        for pair_idx in range(n_pairs):
            order = list(arm_names)
            rng.shuffle(order)
            round_box: dict[str, dict[str, Any]] = {"order": {"perm": order}}
            for aid in order:
                res = blk["arms"][aid]()
                if "tok_s" in res and "end_to_end_tok_s" not in res:
                    res["end_to_end_tok_s"] = res["tok_s"]
                if "tok_s" in res and "system_tok_s" not in res:
                    res["system_tok_s"] = res["tok_s"]
                round_box[aid] = {
                    k: v for k, v in res.items() if k not in ("requests", "samples_1hz")
                }
                print(
                    f"[S2] {op_id} pair={pair_idx}/{n_pairs} arm={aid} "
                    f"status={res.get('status')} tok_s={res.get('end_to_end_tok_s', 0)} "
                    f"att={res.get('attempt', 1)}",
                    file=sys.stderr,
                    flush=True,
                )
            paired_records.append({"pair_index": pair_idx, "order": order, "trials": round_box})
            if args.json_out:
                op_data[op_id] = {
                    "seq_len": blk["seq_len"],
                    "gen_len": blk["gen_len"],
                    "concurrency": blk["concurrency"],
                    "pairs": paired_records,
                }
                ckpt = {
                    "schema": "fabric.v21.stage2_ci10.v1",
                    "in_progress": True,
                    "n_pairs": n_pairs,
                    "operating_points": op_data,
                }
                ckpt_p = Path(args.json_out)
                ckpt_p.parent.mkdir(parents=True, exist_ok=True)
                ckpt_p.write_text(dump_strict_json(ckpt), encoding="utf-8")

        op_data[op_id] = {
            "seq_len": blk["seq_len"],
            "gen_len": blk["gen_len"],
            "concurrency": blk["concurrency"],
            "pairs": paired_records,
        }
        for cid, label, cand, base, metric, higher_better, thresh in blk["comparisons"]:
            ok_pairs = [
                p
                for p in paired_records
                if p["trials"][cand].get("status") == "ok"
                and p["trials"][base].get("status") == "ok"
            ]
            if not ok_pairs:
                all_comparisons.append(
                    {
                        "comparison_id": cid,
                        "op_id": op_id,
                        "label": label,
                        "candidate": cand,
                        "baseline": base,
                        "metric": metric,
                        "practical_threshold_pct": thresh,
                        "status": STATUS_VRAM_SPILL,
                        "stats": {
                            "verdict": "INCONCLUSIVE",
                            "wilcoxon_two_sided_p": 1.0,
                            "wilcoxon_p_holm": 1.0,
                            "bootstrap_95_ci_mean": [0.0, 0.0],
                            "delta_stats": {"mean": 0.0},
                            "baseline_stats": {"mean": 0.0},
                            "higher_is_better": higher_better,
                        },
                    }
                )
                continue
            cand_vals = [_extract_metric(p["trials"][cand], metric) for p in ok_pairs]
            base_vals = [_extract_metric(p["trials"][base], metric) for p in ok_pairs]
            st = compare_paired_samples(
                cand_vals,
                base_vals,
                higher_is_better=higher_better,
                practical_threshold_pct=thresh,
                n_boot=10_000,
                seed=20261220 + len(all_comparisons) * 17,
            )
            all_comparisons.append(
                {
                    "comparison_id": cid,
                    "op_id": op_id,
                    "label": label,
                    "candidate": cand,
                    "baseline": base,
                    "metric": metric,
                    "n_valid_pairs": len(ok_pairs),
                    "practical_threshold_pct": thresh,
                    "status": "ok",
                    "stats": st,
                }
            )

    # Apply Holm-Bonferroni correction across ALL primary comparisons!
    apply_holm_bonferroni_to_comparisons(all_comparisons, alpha=0.05)

    return {
        "schema": "fabric.v21.stage2_ci10.v1",
        "purpose": "fresh_confirmatory_trials_zero_stage1_pooling",
        "n_pairs": n_pairs,
        "multiple_testing_correction": "holm_bonferroni",
        "practical_thresholds_pct": {
            "throughput": PRACTICAL_THRESH_THROUGHPUT_PCT,
            "latency": PRACTICAL_THRESH_LATENCY_PCT,
            "energy": PRACTICAL_THRESH_ENERGY_PCT,
        },
        "network": "10GbE MTU 9000 TCP",
        "codec_backend": "triton",
        "logits_to_keep": 1,
        "max_frame_bytes": args.max_frame_bytes,
        "max_decoded_bytes": args.max_decoded_bytes,
        "thermal_guard": {
            "cool_target_c": args.thermal_target_c,
            "cool_pstate": "P8",
            "reject_temp_c": args.thermal_reject_c,
            "throttle_mask_rejected": f"0x{THERMAL_THROTTLE_MASK:x}",
        },
        "comparisons": all_comparisons,
        "operating_points": op_data,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fabric V2.1 Crossover, Quality, CI & Sustained Runner")
    p.add_argument(
        "--worker-mode",
        choices=["", "quality", "single_batch", "prefill_stream", "decode_stream"],
        default="",
    )
    p.add_argument(
        "--phase",
        choices=["", "quality", "stage1", "stage2", "sustained", "charts"],
        default="",
    )
    p.add_argument("--profile", default="qwen3-1.7b")
    p.add_argument("--quality-subset", default="all")
    p.add_argument("--model-path", default="")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--gen-len", type=int, default=128)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-batch", type=int, default=1)
    p.add_argument("--req-indices", default="")
    p.add_argument("--pull-stdin", action="store_true")
    p.add_argument("--max-prefetch-prompts", type=int, default=32)
    p.add_argument("--prompt-style", choices=["chat", "coding"], default="chat")
    p.add_argument("--encoding", default="k8v4")
    p.add_argument("--bind", default="127.0.0.1:43920")
    p.add_argument("--connect", default="127.0.0.1:43920")
    p.add_argument("--sustained-seconds", type=int, default=0)
    p.add_argument("--sustained-arm-a", default="dual_indep_work_conserving")
    p.add_argument("--sustained-arm-b", default="pipelined_disagg_k8v4")
    p.add_argument("--sustained-seq-len", type=int, default=2048)
    p.add_argument("--sustained-gen-len", type=int, default=128)
    p.add_argument("--sustained-concurrency", type=int, default=4)
    p.add_argument("--stage2-n", type=int, default=10)
    p.add_argument("--stage2-conc-seq-len", type=int, default=2048)
    p.add_argument("--stage2-conc-c", type=int, default=4)
    p.add_argument("--max-frame-bytes", type=int, default=DEFAULT_MAX_FRAME_BYTES)
    p.add_argument("--max-decoded-bytes", type=int, default=DEFAULT_V21_MAX_DECODED_BYTES)
    p.add_argument("--thermal-target-c", type=float, default=THERMAL_TARGET_C)
    p.add_argument("--thermal-reject-c", type=float, default=THERMAL_REJECT_C)
    p.add_argument("--max-thermal-retries", type=int, default=DEFAULT_MAX_THERMAL_RETRIES)
    p.add_argument("--oob-port", type=int, default=DEFAULT_OOB_PORT)
    p.add_argument("--node-a-ssh", default="")
    p.add_argument("--node-b-ssh", default="")
    p.add_argument("--node-a-tcp-ip", default="")
    p.add_argument("--node-b-tcp-ip", default="")
    p.add_argument("--node-a-python", default="")
    p.add_argument("--node-b-python", default="")
    p.add_argument("--node-a-model", default="")
    p.add_argument("--node-b-model", default="")
    p.add_argument("--remote-dir", default="")
    p.add_argument("--json-out", default="")
    p.add_argument("--receipts-dir", default="live_receipts")
    return p


def _run_phase_quality(orch: _RemoteOrchestrator, args: argparse.Namespace) -> dict[str, Any]:
    """Run quality/PPL subsets sequentially, failing closed immediately on any abort/non-ok."""
    subsets = (
        "chat",
        "coding",
        "reasoning",
        "summarization",
        "retrieval_short",
        "retrieval_long",
        "ppl",
    )
    all_wl: list[dict[str, Any]] = []
    all_ppl: list[dict[str, Any]] = []
    sub_thermals: list[dict[str, Any]] = []
    completed_subsets: list[str] = []
    total_wall = 0.0
    final_status = "ok"
    emergency_abort = False
    abort_reason: str | None = None
    failed_subset: str | None = None
    for sub in subsets:
        print(f"[ORCH] quality subset={sub}...", flush=True)
        proc = orch._popen_ssh(
            "node_a",
            [
                "--worker-mode",
                "quality",
                "--quality-subset",
                sub,
                "--model-path",
                orch.nodes["node_a"]["model"],
                "--profile",
                args.profile,
                "--max-frame-bytes",
                str(args.max_frame_bytes),
                "--max-decoded-bytes",
                str(args.max_decoded_bytes),
                "--thermal-target-c",
                str(args.thermal_target_c),
            ],
        )
        out, err = proc.communicate(timeout=900)
        if err:
            print(err, file=sys.stderr, end="", flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"quality subset={sub} failed ({proc.returncode}): {err}")
        part = _read_final_json_line(out)
        all_wl.extend(part.get("workloads", []))
        all_ppl.extend(part.get("ppl_sweep", []))
        sub_thermals.append({"subset": sub, "thermal": part.get("thermal")})
        total_wall += float(part.get("wall_s", 0.0))
        part_status = str(part.get("status", "error"))
        part_abort = bool(part.get("emergency_abort", False))
        if part_abort or part_status != "ok":
            final_status = "thermal_abort" if part_abort else part_status
            emergency_abort = part_abort
            abort_reason = part.get("abort_reason")
            failed_subset = sub
            break
        completed_subsets.append(sub)
    return {
        "schema": "fabric.v21.quality_ppl.v1",
        "status": final_status,
        "emergency_abort": emergency_abort,
        "abort_reason": abort_reason,
        "failed_subset": failed_subset,
        "completed_subsets": completed_subsets,
        "model_profile": args.profile,
        "dtype": "fp16",
        "chat_template_enable_thinking": False,
        "codec_backend": "triton",
        "max_frame_bytes": args.max_frame_bytes,
        "max_decoded_bytes": args.max_decoded_bytes,
        "wall_s": round(total_wall, 3),
        "thermal_per_subset": sub_thermals,
        "workloads": all_wl,
        "ppl_sweep": all_ppl,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_frame_bytes > DEFAULT_MAX_FRAME_BYTES:
        raise SystemExit(
            f"refusing max_frame_bytes={args.max_frame_bytes} > {DEFAULT_MAX_FRAME_BYTES} "
            "(256 MiB production cap must stay strictly invariant)"
        )
    if args.worker_mode == "quality":
        print(dump_strict_json(_worker_quality(args), compact=True), end="")
        return 0
    if args.worker_mode == "single_batch":
        print(dump_strict_json(_worker_single_batch(args), compact=True), end="")
        return 0
    if args.worker_mode == "prefill_stream":
        print(dump_strict_json(_worker_prefill_stream(args), compact=True), end="")
        return 0
    if args.worker_mode == "decode_stream":
        print(dump_strict_json(_worker_decode_stream(args), compact=True), end="")
        return 0

    if args.phase == "charts":
        rdir = Path(args.receipts_dir)
        cdir = rdir / "charts"
        cdir.mkdir(parents=True, exist_ok=True)
        q_path = rdir / "fabric_v21_quality_ppl.json"
        s1_path = rdir / "fabric_v21_stage1_crossover.json"
        s2_path = rdir / "fabric_v21_stage2_ci10.json"
        sus_path = rdir / "fabric_v21_sustained_load.json"
        if q_path.exists():
            (cdir / "v21_quality_ppl_retrieval.svg").write_text(
                render_quality_svg(json.loads(q_path.read_text(encoding="utf-8"))),
                encoding="utf-8",
            )
        if s1_path.exists():
            (cdir / "v21_stage1_crossover.svg").write_text(
                render_stage1_crossover_svg(json.loads(s1_path.read_text(encoding="utf-8"))),
                encoding="utf-8",
            )
        if s2_path.exists():
            (cdir / "v21_stage2_paired_ci.svg").write_text(
                render_stage2_ci_svg(json.loads(s2_path.read_text(encoding="utf-8"))),
                encoding="utf-8",
            )
        if sus_path.exists():
            (cdir / "v21_sustained_load.svg").write_text(
                render_sustained_load_svg(json.loads(sus_path.read_text(encoding="utf-8"))),
                encoding="utf-8",
            )
        print("CHARTS_OK")
        return 0

    if not args.phase:
        raise SystemExit("specify --worker-mode or --phase")

    orch = _RemoteOrchestrator(args)
    if args.phase == "quality":
        report = _run_phase_quality(orch, args)
    elif args.phase == "stage1":
        report = _run_phase_stage1(orch, args)
    elif args.phase == "stage2":
        report = _run_phase_stage2(orch, args)
    elif args.phase == "sustained":
        dur = args.sustained_seconds if args.sustained_seconds > 0 else 900
        arm1 = orch.run_sustained_arm(
            args.sustained_arm_a,
            duration_s=dur,
            seq_len=args.sustained_seq_len,
            gen_len=args.sustained_gen_len,
            concurrency=args.sustained_concurrency,
        )
        if args.json_out:
            ckpt_s = {
                "schema": "fabric.v21.sustained_load.v1",
                "in_progress": True,
                "duration_s_per_arm": dur,
                "telemetry_hz": 1.0,
                "emergency_abort_temp_c": SUSTAINED_ABORT_TEMP_C,
                "cooldown_between_arms_target_c": args.thermal_target_c,
                "arms": [arm1],
            }
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(dump_strict_json(ckpt_s), encoding="utf-8")
        arm2 = orch.run_sustained_arm(
            args.sustained_arm_b,
            duration_s=dur,
            seq_len=args.sustained_seq_len,
            gen_len=args.sustained_gen_len,
            concurrency=args.sustained_concurrency,
        )
        report = {
            "schema": "fabric.v21.sustained_load.v1",
            "duration_s_per_arm": dur,
            "telemetry_hz": 1.0,
            "emergency_abort_temp_c": SUSTAINED_ABORT_TEMP_C,
            "cooldown_between_arms_target_c": args.thermal_target_c,
            "arms": [arm1, arm2],
        }
    else:
        raise SystemExit(f"unknown phase: {args.phase}")

    body = dump_strict_json(report)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(body, encoding="utf-8")
    print(f"PHASE_{args.phase.upper()}_OK -> {args.json_out or 'stdout'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
