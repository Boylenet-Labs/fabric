# SPDX-License-Identifier: Apache-2.0
"""Optional ``boylenet.ecosystem.v1`` capability declaration for Boylenet Fabric.

Pure Python standard library implementation with zero runtime dependency on
``boylenet-ecosystem`` or any sibling repository. Importing this module or
calling ``get_capability()`` performs zero I/O, zero network egress, and zero
subprocess execution.
"""

from __future__ import annotations

from typing import Any, Final

CAPABILITY_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.capability.v1"
ENTRY_POINT_GROUP: Final[str] = "boylenet.ecosystem.v1"
PROJECT_ID: Final[str] = "fabric"
PACKAGE_VERSION: Final[str] = "0.1.0"
ROLE: Final[str] = "workload_runtime"
EXECUTION_MODE: Final[str] = "live_optional"
CONSUMES_SCHEMAS: Final[tuple[str, ...]] = ()
PRODUCES_SCHEMAS: Final[tuple[str, ...]] = (
    "fabric.dual_t4_gpu_codec_ab.v1",
    "fabric.dual_t4_matrix.v1",
    "fabric.kv_flow.v1",
    "fabric.loopback_bench.v1",
)
POWER_METER_SOURCES: Final[tuple[str, ...]] = ("nvml_board",)
LEGACY_ADAPTED: Final[bool] = False
SOURCE_SCHEMA: Final[str] = "fabric.dual_t4_gpu_codec_ab.v1"
NOTES: Final[str] = (
    "Disaggregated KV-cache serving runtime "
    "(AffineK8V4 / RotatedK4V4_L01Fp16 / unbiased K3V2,K2V3,K2V2, <=256 MiB MAGKV02 chunks). "
    "Default CPU/loopback mode performs zero network egress and requires no GPU or sibling "
    "repos. Optional live mode supports TCP/fail-closed RoCEv2 transport, "
    "CUDA/Triton codec, read-only NVML board power (excludes wall overhead), and opt-in "
    "fabric.kv_flow.v1 HTTPS telemetry (disabled by default via url=''; allowlisted, "
    "no-redirect, HMAC-pseudonymized)."
)


def get_capability() -> dict[str, Any]:
    """Return a fresh ``boylenet.ecosystem.capability.v1`` manifest for Boylenet Fabric.

    Returns newly allocated containers on every call so callers cannot mutate
    module-level state.
    """
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "project_id": PROJECT_ID,
        "version": PACKAGE_VERSION,
        "role": ROLE,
        "execution_mode": EXECUTION_MODE,
        "side_effects": {
            "network_egress": True,
            "live_hardware_mutation": False,
            "subprocess_execution": True,
        },
        "consumes_schemas": list(CONSUMES_SCHEMAS),
        "produces_schemas": list(PRODUCES_SCHEMAS),
        "power_meter_sources": list(POWER_METER_SOURCES),
        "legacy_adapted": LEGACY_ADAPTED,
        "source_schema": SOURCE_SCHEMA,
        "notes": NOTES,
    }


__all__ = [
    "CAPABILITY_SCHEMA_VERSION",
    "CONSUMES_SCHEMAS",
    "ENTRY_POINT_GROUP",
    "EXECUTION_MODE",
    "LEGACY_ADAPTED",
    "NOTES",
    "PACKAGE_VERSION",
    "POWER_METER_SOURCES",
    "PRODUCES_SCHEMAS",
    "PROJECT_ID",
    "ROLE",
    "SOURCE_SCHEMA",
    "get_capability",
]
