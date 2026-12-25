# SPDX-License-Identifier: Apache-2.0
"""Contract tests for optional ``boylenet.ecosystem.v1`` capability discovery."""

from __future__ import annotations

import ast
import copy
import importlib
import json
import re
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import fabric
from fabric.ecosystem import get_capability
from fabric.observatory_emitter import EVENT_SCHEMA, ObservatoryEmitter

REPO_ROOT = Path(__file__).resolve().parent.parent
ECOSYSTEM_MODULE = REPO_ROOT / "fabric" / "ecosystem.py"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
RECEIPT_AB_PATH = REPO_ROOT / "live_receipts" / "dual_t4_gpu_codec_ab.json"
RECEIPT_MATRIX_PATH = REPO_ROOT / "live_receipts" / "dual_t4_live_matrix.json"

# Standalone snapshot of boylenet.ecosystem.capability.v1 Draft 2020-12 schema
# (inlined so tests require zero sibling repos or external files).
CAPABILITY_V1_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://boylenet-labs.github.io/schemas/boylenet.ecosystem.capability.v1.schema.json",
    "title": "Boylenet Ecosystem Capability Manifest v1",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "schema_version",
        "project_id",
        "version",
        "role",
        "execution_mode",
        "side_effects",
        "consumes_schemas",
        "produces_schemas",
        "power_meter_sources",
        "legacy_adapted",
        "source_schema",
        "notes",
    ],
    "properties": {
        "schema_version": {"const": "boylenet.ecosystem.capability.v1"},
        "project_id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9._-]{1,63}$"},
        "version": {
            "type": "string",
            "pattern": r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$",
        },
        "role": {
            "type": "string",
            "enum": [
                "topology",
                "power_admission",
                "workload_runtime",
                "benchmark_verifier",
                "public_observatory",
                "adapter",
            ],
        },
        "execution_mode": {
            "type": "string",
            "enum": ["simulation_only", "offline_analysis", "live_optional"],
        },
        "side_effects": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "network_egress",
                "live_hardware_mutation",
                "subprocess_execution",
            ],
            "properties": {
                "network_egress": {"type": "boolean"},
                "live_hardware_mutation": {"type": "boolean"},
                "subprocess_execution": {"type": "boolean"},
            },
        },
        "consumes_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "produces_schemas": {
            "type": "array",
            "items": {"type": "string", "minLength": 1, "maxLength": 128},
            "uniqueItems": True,
        },
        "power_meter_sources": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "rapl_pkg",
                    "rapl_psys",
                    "nvml_board",
                    "wall_ups",
                    "pdu_outlet",
                    "redfish_psu",
                    "external_wall_meter",
                ],
            },
            "uniqueItems": True,
        },
        "legacy_adapted": {"type": "boolean"},
        "source_schema": {"type": ["string", "null"], "maxLength": 128},
        "notes": {"type": "string", "maxLength": 512},
    },
    "allOf": [
        {
            "if": {"properties": {"execution_mode": {"const": "simulation_only"}}},
            "then": {
                "properties": {
                    "side_effects": {
                        "properties": {
                            "network_egress": {"const": False},
                            "live_hardware_mutation": {"const": False},
                            "subprocess_execution": {"const": False},
                        }
                    }
                }
            },
        },
        {
            "if": {"properties": {"project_id": {"const": "boylenet-grid"}}},
            "then": {"properties": {"execution_mode": {"const": "simulation_only"}}},
        },
    ],
}

_REQUIRED_KEYS = frozenset(CAPABILITY_V1_SCHEMA["required"])
_SIDE_EFFECT_KEYS = frozenset(CAPABILITY_V1_SCHEMA["properties"]["side_effects"]["required"])
_ALLOWED_ROLES = frozenset(CAPABILITY_V1_SCHEMA["properties"]["role"]["enum"])
_ALLOWED_MODES = frozenset(CAPABILITY_V1_SCHEMA["properties"]["execution_mode"]["enum"])
_ALLOWED_METERS = frozenset(
    CAPABILITY_V1_SCHEMA["properties"]["power_meter_sources"]["items"]["enum"]
)
_PROJECT_ID_RE = re.compile(CAPABILITY_V1_SCHEMA["properties"]["project_id"]["pattern"])
_SEMVER_RE = re.compile(CAPABILITY_V1_SCHEMA["properties"]["version"]["pattern"])

_FORBIDDEN_IMPORTS = frozenset(
    {
        "boylenet_ecosystem",
        "ctypes",
        "fabric",
        "http",
        "jsonschema",
        "numpy",
        "os",
        "paramiko",
        "pathlib",
        "requests",
        "shutil",
        "signal",
        "socket",
        "subprocess",
        "torch",
        "urllib",
    }
)

_IPV4_RE = re.compile(
    r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?!\d|\.\d)"
)
_PRIVATE_IPV4_RANGES = (
    (0x0A000000, 0x0AFFFFFF),
    (0x64400000, 0x647FFFFF),
    (0x7F000000, 0x7FFFFFFF),
    (0xA9FE0000, 0xA9FEFFFF),
    (0xAC100000, 0xAC1FFFFF),
    (0xC0A80000, 0xC0A8FFFF),
)
# Split literal prefixes so this test file stays clean under scripts/opsec_hygiene_check.py.
_OPSEC_PATTERNS = (
    (
        "user_home_path",
        re.compile(r"(?i)(?<![A-Za-z0-9_])/(?:ho" + r"me|Us" + r"ers)/[A-Za-z0-9._-]+"),
    ),
    ("root_home_path", re.compile(r"(?<![A-Za-z0-9_])/ro" + r"ot/(?:[A-Za-z0-9._-]+)?")),
    ("ipv6_ula", re.compile(r"(?<![0-9A-Fa-f:])[fF][cCdD][0-9A-Fa-f]{2}:[0-9A-Fa-f:]*")),
    (
        "mac_address",
        re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])"),
    ),
    (
        "internal_dns_suffix",
        re.compile(r"(?i)\b[a-z0-9-]+\.(?:loc" + r"al|lan|home\.arpa|internal|corp)\b"),
    ),
    (
        "private_key_header",
        re.compile(
            r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE " + r"KEY-----"
        ),
    ),
    ("token_prefix_github", re.compile(r"\b(?:gh" + r"[pousr])_[A-Za-z0-9]{20,}\b")),
    ("token_prefix_openai", re.compile(r"\bsk" + r"-[A-Za-z0-9_-]{20,}\b")),
    ("token_prefix_aws", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b")),
)
_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "access_token",
        "private_key",
        "password",
        "secret",
        "ssh_key",
        "mac_address",
        "bmc_ip",
        "mgmt_ip",
        "host_ip",
        "internal_ip",
    }
)


def _validate_capability_v1_stdlib(obj: Any) -> list[str]:
    """Pure-stdlib validator mirroring capability.v1.schema.json fail-closed rules."""
    errors: list[str] = []
    if not isinstance(obj, Mapping):
        return ["root must be an object"]

    keys = set(obj.keys())
    missing = sorted(_REQUIRED_KEYS - keys)
    extra = sorted(keys - _REQUIRED_KEYS)
    if missing:
        errors.append(f"missing required keys: {missing}")
    if extra:
        errors.append(f"unexpected additional keys: {extra}")
    if errors:
        return errors

    if obj["schema_version"] != "boylenet.ecosystem.capability.v1":
        errors.append(f"invalid schema_version: {obj['schema_version']!r}")

    project_id = obj["project_id"]
    if not isinstance(project_id, str) or not _PROJECT_ID_RE.fullmatch(project_id):
        errors.append(f"invalid project_id: {project_id!r}")

    version = obj["version"]
    if not isinstance(version, str) or not _SEMVER_RE.fullmatch(version):
        errors.append(f"invalid version: {version!r}")

    role = obj["role"]
    if not isinstance(role, str) or role not in _ALLOWED_ROLES:
        errors.append(f"invalid role: {role!r}")

    execution_mode = obj["execution_mode"]
    if not isinstance(execution_mode, str) or execution_mode not in _ALLOWED_MODES:
        errors.append(f"invalid execution_mode: {execution_mode!r}")

    side_effects = obj["side_effects"]
    if not isinstance(side_effects, Mapping) or set(side_effects.keys()) != _SIDE_EFFECT_KEYS:
        errors.append("side_effects must have exact boolean flag keys")
    else:
        for flag_name in sorted(_SIDE_EFFECT_KEYS):
            if type(side_effects[flag_name]) is not bool:
                errors.append(f"side_effects.{flag_name} must be a boolean")
        if execution_mode == "simulation_only" and any(
            side_effects[k] is True for k in _SIDE_EFFECT_KEYS
        ):
            errors.append("simulation_only forbids any enabled side_effects flag")

    if project_id == "boylenet-grid" and execution_mode != "simulation_only":
        errors.append("boylenet-grid requires execution_mode == 'simulation_only'")

    for field in ("consumes_schemas", "produces_schemas"):
        arr = obj[field]
        if not isinstance(arr, list):
            errors.append(f"{field} must be a list")
        else:
            seen: set[str] = set()
            for elem in arr:
                if not isinstance(elem, str) or not (1 <= len(elem) <= 128):
                    errors.append(f"{field} element invalid: {elem!r}")
                elif elem in seen:
                    errors.append(f"{field} duplicate element: {elem!r}")
                else:
                    seen.add(elem)

    meters = obj["power_meter_sources"]
    if not isinstance(meters, list):
        errors.append("power_meter_sources must be a list")
    else:
        seen_meters: set[str] = set()
        for meter in meters:
            if not isinstance(meter, str) or meter not in _ALLOWED_METERS:
                errors.append(f"invalid power_meter_sources entry: {meter!r}")
            elif meter in seen_meters:
                errors.append(f"duplicate power_meter_sources entry: {meter!r}")
            else:
                seen_meters.add(meter)

    if type(obj["legacy_adapted"]) is not bool:
        errors.append("legacy_adapted must be a boolean")

    source_schema = obj["source_schema"]
    if source_schema is not None and (
        not isinstance(source_schema, str) or len(source_schema) > 128
    ):
        errors.append(f"invalid source_schema: {source_schema!r}")

    notes = obj["notes"]
    if not isinstance(notes, str) or len(notes) > 512:
        errors.append("notes must be a string <= 512 chars")

    return errors


def _optional_jsonschema_validator() -> Any | None:
    try:
        from jsonschema import Draft202012Validator
    except ImportError:
        return None
    Draft202012Validator.check_schema(CAPABILITY_V1_SCHEMA)
    return Draft202012Validator(CAPABILITY_V1_SCHEMA)


def _loads_strict_json(raw: str) -> Any:
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"forbidden non-RFC-8259 JSON constant: {token!r}")

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON object key: {k!r}")
            out[k] = v
        return out

    return json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_reject_dup_keys)


def _ipv4_to_int(addr: str) -> int:
    a, b, c, d = (int(part) for part in addr.split("."))
    return (a << 24) | (b << 16) | (c << 8) | d


def _scan_opsec(text: str) -> list[str]:
    hits: list[str] = []
    for match in _IPV4_RE.finditer(text):
        ip_int = _ipv4_to_int(match.group(0))
        if any(lo <= ip_int <= hi for lo, hi in _PRIVATE_IPV4_RANGES):
            hits.append("private_ipv4")
            break
    for code, pat in _OPSEC_PATTERNS:
        if pat.search(text):
            hits.append(code)
    return hits


def test_capability_conforms_to_v1_schema_and_strict_json() -> None:
    cap = get_capability()
    assert _validate_capability_v1_stdlib(cap) == []

    validator = _optional_jsonschema_validator()
    if validator is not None:
        errors = [err.message for err in validator.iter_errors(cap)]
        assert errors == []

    pyproject = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    ab_receipt = json.loads(RECEIPT_AB_PATH.read_text(encoding="utf-8"))
    matrix_receipt = json.loads(RECEIPT_MATRIX_PATH.read_text(encoding="utf-8"))

    assert cap["schema_version"] == "boylenet.ecosystem.capability.v1"
    assert cap["project_id"] == "fabric"
    assert cap["version"] == fabric.__version__ == pyproject["project"]["version"]
    assert cap["role"] == "workload_runtime"
    assert cap["execution_mode"] == "live_optional"
    assert cap["side_effects"] == {
        "network_egress": True,
        "live_hardware_mutation": False,
        "subprocess_execution": True,
    }
    assert cap["consumes_schemas"] == []
    assert cap["produces_schemas"] == [
        "fabric.dual_t4_gpu_codec_ab.v1",
        "fabric.dual_t4_matrix.v1",
        "fabric.kv_flow.v1",
        "fabric.loopback_bench.v1",
    ]
    assert ab_receipt["schema"] in cap["produces_schemas"]
    assert matrix_receipt["schema"] in cap["produces_schemas"]
    assert EVENT_SCHEMA in cap["produces_schemas"]
    assert cap["power_meter_sources"] == ["nvml_board"]
    assert cap["legacy_adapted"] is False
    assert cap["source_schema"] == "fabric.dual_t4_gpu_codec_ab.v1"
    assert 0 < len(cap["notes"]) <= 512

    serialized = json.dumps(cap, allow_nan=False, sort_keys=True, separators=(",", ":"))
    assert _loads_strict_json(serialized) == cap


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.__setitem__("schema_version", "boylenet.ecosystem.capability.v0"),
        lambda c: c.__setitem__("extra_field", True),
        lambda c: c.pop("notes"),
        lambda c: c.__setitem__("project_id", "INVALID_ID!"),
        lambda c: c.__setitem__("version", "v0.1"),
        lambda c: c.__setitem__("role", "unknown_role"),
        lambda c: c.__setitem__("execution_mode", "unrestricted"),
        lambda c: c.__setitem__("execution_mode", "simulation_only"),
        lambda c: (
            c.__setitem__("project_id", "boylenet-grid"),
            c.__setitem__("execution_mode", "live_optional"),
        ),
        lambda c: c["side_effects"].__setitem__("network_egress", 1),
        lambda c: c["side_effects"].__setitem__("extra_flag", False),
        lambda c: c["produces_schemas"].append("fabric.kv_flow.v1"),
        lambda c: c["power_meter_sources"].append("invalid_meter"),
        lambda c: c["power_meter_sources"].append("nvml_board"),
        lambda c: c.__setitem__("notes", "x" * 513),
        lambda c: c.__setitem__("source_schema", "s" * 129),
    ],
)
def test_schema_rejects_invalid_and_unsafe_mutations(mutator: Any) -> None:
    mutated = copy.deepcopy(get_capability())
    mutator(mutated)
    assert _validate_capability_v1_stdlib(mutated), "expected stdlib schema validation to fail"

    validator = _optional_jsonschema_validator()
    if validator is not None:
        assert list(validator.iter_errors(mutated)), "expected Draft 2020-12 validation to fail"


def test_capability_returns_fresh_unaliased_containers() -> None:
    first = get_capability()
    first["execution_mode"] = "simulation_only"
    first["side_effects"]["live_hardware_mutation"] = True
    first["consumes_schemas"].append("tampered.v99")
    first["produces_schemas"].clear()
    first["power_meter_sources"].clear()
    first["injected"] = "bad"

    second = get_capability()
    assert second is not first
    assert second["side_effects"] is not first["side_effects"]
    assert second["consumes_schemas"] is not first["consumes_schemas"]
    assert second["produces_schemas"] is not first["produces_schemas"]
    assert second["power_meter_sources"] is not first["power_meter_sources"]
    assert second["execution_mode"] == "live_optional"
    assert second["side_effects"]["live_hardware_mutation"] is False
    assert second["consumes_schemas"] == []
    assert "fabric.kv_flow.v1" in second["produces_schemas"]
    assert second["power_meter_sources"] == ["nvml_board"]
    assert "injected" not in second


def test_entry_point_and_zero_ecosystem_dependency_in_pyproject() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    entry_points = data["project"]["entry-points"]
    target = entry_points["boylenet.ecosystem.v1"]["fabric"]
    assert target == "fabric.ecosystem:get_capability"

    mod_name, attr_name = target.split(":", 1)
    loaded = getattr(importlib.import_module(mod_name), attr_name)
    assert loaded is get_capability
    assert loaded() == get_capability()

    deps = list(data["project"].get("dependencies", ()))
    for opt_deps in data["project"].get("optional-dependencies", {}).values():
        deps.extend(opt_deps)
    for dep in deps:
        lower = dep.lower()
        assert "boylenet-ecosystem" not in lower
        assert "boylenet_ecosystem" not in lower


def test_ecosystem_module_ast_pure_stdlib_no_forbidden_imports() -> None:
    tree = ast.parse(ECOSYSTEM_MODULE.read_text(encoding="utf-8"), filename=str(ECOSYSTEM_MODULE))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_IMPORTS or root not in sys.stdlib_module_names:
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in _FORBIDDEN_IMPORTS or root not in sys.stdlib_module_names:
                violations.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "__import__":
                violations.append("dynamic __import__()")
            elif isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                violations.append("dynamic import_module()")
    assert violations == [], f"forbidden or non-stdlib imports in fabric/ecosystem.py: {violations}"


def test_standalone_execution_without_boylenet_ecosystem_or_site_packages() -> None:
    # 1. Pure-stdlib isolated execution (-I -S: no site-packages, no numpy, no sibling repos).
    pure_stdlib_script = (
        "import importlib.util, json, sys\n"
        f"spec = importlib.util.spec_from_file_location('_fabric_eco', {str(ECOSYSTEM_MODULE)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "assert 'numpy' not in sys.modules\n"
        "assert 'boylenet_ecosystem' not in sys.modules\n"
        "print(json.dumps(mod.get_capability(), allow_nan=False, sort_keys=True))\n"
    )
    proc_stdlib = subprocess.run(
        [sys.executable, "-I", "-S", "-c", pure_stdlib_script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc_stdlib.stdout) == get_capability()

    # 2. Normal package import with boylenet_ecosystem actively blocked on sys.meta_path.
    blocked_sibling_script = (
        "import importlib.abc, json, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "class _BlockSibling(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root == 'boylenet_ecosystem':\n"
        "            raise AssertionError('unexpected sibling import: ' + fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockSibling())\n"
        "from fabric.ecosystem import get_capability\n"
        "assert not any(m == 'boylenet_ecosystem' or m.startswith('boylenet_ecosystem.') "
        "for m in sys.modules)\n"
        "print(json.dumps(get_capability(), allow_nan=False, sort_keys=True))\n"
    )
    proc_pkg = subprocess.run(
        [sys.executable, "-I", "-c", blocked_sibling_script],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc_pkg.stdout) == get_capability()


def test_capability_opsec_cleanliness_and_opt_in_emitter_default_disabled() -> None:
    # Positive controls proving the local OPSEC scanner catches synthetic leaks.
    assert "private_ipv4" in _scan_opsec(".".join(("192", "168", "0", "10")))
    assert "private_ipv4" in _scan_opsec(".".join(("10", "0", "0", "1")))
    assert "user_home_path" in _scan_opsec("/" + "ho" + "me/demo/file")
    assert "internal_dns_suffix" in _scan_opsec("node." + "loc" + "al")
    assert "private_key_header" in _scan_opsec("-----BEGIN " + "PRIVATE " + "KEY-----")

    cap = get_capability()
    serialized = json.dumps(cap, allow_nan=False, sort_keys=True)
    assert _scan_opsec(serialized) == []

    def _check_keys(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, val in obj.items():
                assert str(key).lower() not in _FORBIDDEN_KEYS
                _check_keys(val)
        elif isinstance(obj, list):
            for item in obj:
                _check_keys(item)

    _check_keys(cap)

    # Opt-in fabric.kv_flow.v1 telemetry emitter must stay disabled by default.
    emitter = ObservatoryEmitter()
    assert emitter.enabled is False
    assert emitter.stats()["emitted_count"] == 0
