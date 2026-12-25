# SPDX-License-Identifier: Apache-2.0
"""Ring Mesh Reboot-Pause Safety Validator & Partition-Free Failover Simulator.

Models planned maintenance on a unidirectional point-to-point ring mesh
(``node_0 -> node_1 -> ... -> node_{n-1} -> node_0``) paired with alternate
failover links (shared underlay, counter-ring, or bypass chords):

1. **Peer-Pause Ordering & ``EAGAIN`` Stall Prevention:**
   Rebooting a ring node while its downstream peer still has an active ring mesh
   daemon or active ring-healer timer exposes the downstream endpoint to an
   ``EAGAIN`` I/O stall hazard. Pausing a mesh daemon while its local healer
   timer is still armed creates a healer-resurrection race. Resuming the
   downstream peer before the rebooting target is ready and its mesh daemon is
   running re-triggers the stall hazard.

2. **Partition-Free Failover Simulation:**
   Pausing both ``target`` and ``downstream(target)`` takes three consecutive
   ring edges offline (``upstream -> target``, ``target -> downstream``, and
   ``downstream -> next_downstream``). At every maintenance step, the simulator
   computes exact strongly connected components (Tarjan's algorithm), shortest
   directed failover paths, widest-path bottleneck bandwidth, Shared Risk Link
   Group (SRLG) fate-sharing collapses, and optional KV-flow link utilization.

3. **Deterministic SHA-256 Maintenance Plans:**
   Generates canonical, fail-closed rolling or non-adjacent wave maintenance
   plans with RFC-8259 strict JSON serialization and constant-time SHA-256
   tamper verification.

Pure Python standard library with zero runtime ``assert`` statements so every
safety invariant holds identically under ``python3 -O``.
"""

from __future__ import annotations

import hashlib
import heapq
import hmac
import json
import math
import re
from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

RING_PLAN_SCHEMA_VERSION: Final[str] = "fabric.ring_maintenance_plan.v1"
MIN_RING_NODES: Final[int] = 3
MAX_RING_NODES: Final[int] = 256
MAX_STEPS_PER_PLAN: Final[int] = 4096
_MAX_NOTE_LEN: Final[int] = 128
_MAX_UNREACHABLE_SAMPLE: Final[int] = 16

# Generic node labels (e.g., node-01..node-08); deliberately excludes dots,
# slashes, whitespace, IP literals, email addresses, and filesystem paths.
# Uses \A...\Z (not ^...$) so trailing newlines are rejected fail-closed.
_NODE_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[a-z][a-z0-9_-]{0,63}\Z")
_TOKEN_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[a-z][a-z0-9._-]{0,63}\Z")
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"\A[0-9a-f]{64}\Z")


class RingGuardError(ValueError):
    """Base error for ring mesh safety validation and maintenance planning."""


class RingValidationError(RingGuardError):
    """Raised on invalid topology, policy, maintenance step, or plan schema."""


class RingMaintenanceError(RingGuardError):
    """Fail-closed error raised when a maintenance plan fails safety checks."""

    def __init__(
        self,
        message: str,
        *,
        plan: MaintenancePlan | None = None,
        validation: MaintenanceValidationResult | None = None,
    ) -> None:
        super().__init__(message)
        self.plan = plan
        self.validation = validation


class StepAction(StrEnum):
    """Ordered maintenance lifecycle primitives for a ring node."""

    DRAIN_TRAFFIC = "drain_traffic"
    PAUSE_HEALER = "pause_healer"
    PAUSE_MESH = "pause_mesh"
    REBOOT_NODE = "reboot_node"
    WAIT_READY = "wait_ready"
    RESUME_MESH = "resume_mesh"
    RESUME_HEALER = "resume_healer"
    RESTORE_TRAFFIC = "restore_traffic"


class ViolationCode(StrEnum):
    """Machine-readable safety violation codes emitted by the validator."""

    UNKNOWN_NODE = "unknown_node"
    ACTION_ON_OFFLINE_NODE = "action_on_offline_node"
    ALREADY_REBOOTING = "already_rebooting"
    NOT_REBOOTING = "not_rebooting"
    HEALER_PAUSE_ORDER_HAZARD = "healer_pause_order_hazard"
    HEALER_RESUME_ORDER_HAZARD = "healer_resume_order_hazard"
    TARGET_HEALER_UNPAUSED = "target_healer_unpaused"
    TARGET_MESH_UNPAUSED = "target_mesh_unpaused"
    TARGET_NOT_DRAINED = "target_not_drained"
    DOWNSTREAM_EAGAIN_STALL_HAZARD = "downstream_eagain_stall_hazard"
    UPSTREAM_UNPAUSED_HAZARD = "upstream_unpaused_hazard"
    PREMATURE_DOWNSTREAM_RESUME = "premature_downstream_resume"
    DOWNSTREAM_RESUME_BEFORE_TARGET_MESH = "downstream_resume_before_target_mesh"
    RESUME_BEFORE_READY = "resume_before_ready"
    RESTORE_BEFORE_MESH_ACTIVE = "restore_before_mesh_active"
    CONCURRENT_REBOOT_LIMIT_EXCEEDED = "concurrent_reboot_limit_exceeded"
    ADJACENT_REBOOT_HAZARD = "adjacent_reboot_hazard"
    PARTITION_DETECTED = "partition_detected"
    ALTERNATE_PATH_HOP_LIMIT_EXCEEDED = "alternate_path_hop_limit_exceeded"
    INSUFFICIENT_FAILOVER_BANDWIDTH = "insufficient_failover_bandwidth"
    FLOW_CAPACITY_EXCEEDED = "flow_capacity_exceeded"
    REDUNDANT_STATE_TRANSITION = "redundant_state_transition"
    UNCLOSED_REBOOT = "unclosed_reboot"
    LEAKED_PAUSED_MESH = "leaked_paused_mesh"
    LEAKED_PAUSED_HEALER = "leaked_paused_healer"
    LEAKED_DRAINED_STATE = "leaked_drained_state"
    POLICY_WEAKER_THAN_REQUIRED = "policy_weaker_than_required"


def _validate_node_id(value: object, *, field: str = "node") -> str:
    if not isinstance(value, str) or not _NODE_ID_RE.match(value):
        raise RingValidationError(
            f"invalid {field} identifier {value!r}: must match {_NODE_ID_RE.pattern!r}"
        )
    return value


def _validate_token(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not _TOKEN_ID_RE.match(value):
        raise RingValidationError(
            f"invalid {field} token {value!r}: must match {_TOKEN_ID_RE.pattern!r}"
        )
    return value


def _validate_bool(value: object, *, field: str) -> bool:
    if type(value) is not bool:
        raise RingValidationError(f"{field} must be a bool, got {type(value).__name__}")
    return value


def _validate_int(
    value: object,
    *,
    field: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) is not int:
        raise RingValidationError(f"{field} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise RingValidationError(f"{field} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise RingValidationError(f"{field} must be <= {maximum}, got {value}")
    return value


def _validate_float(
    value: object,
    *,
    field: str,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RingValidationError(f"{field} must be a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise RingValidationError(f"{field} must be finite, got {value!r}")
    if result == 0.0:
        result = 0.0  # Canonicalize -0.0 -> +0.0 for deterministic hashing.
    if positive and result <= 0.0:
        raise RingValidationError(f"{field} must be > 0, got {result}")
    if non_negative and result < 0.0:
        raise RingValidationError(f"{field} must be >= 0, got {result}")
    return result


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _sha256_canonical(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _loads_strict_json(raw: str) -> Any:
    if not isinstance(raw, str):
        raise RingValidationError(f"JSON input must be str, got {type(raw).__name__}")

    def _reject_constant(token: str) -> Any:
        raise RingValidationError(f"forbidden non-RFC-8259 JSON constant: {token!r}")

    def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in pairs:
            if key in out:
                raise RingValidationError(f"duplicate JSON object key: {key!r}")
            out[key] = val
        return out

    try:
        return json.loads(
            raw,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise RingValidationError(f"invalid JSON payload: {exc}") from exc


@dataclass(frozen=True, slots=True)
class AlternateLink:
    """An alternate failover link supplementing the primary unidirectional ring."""

    src: str
    dst: str
    transport: str = "underlay_eth"
    bandwidth_gbps: float = 1.0
    latency_ms: float = 0.25
    bidirectional: bool = True
    up: bool = True
    shared_risk_group: str | None = None
    shared_nic: bool = False

    def __post_init__(self) -> None:
        src = _validate_node_id(self.src, field="src")
        dst = _validate_node_id(self.dst, field="dst")
        if src == dst:
            raise RingValidationError(f"alternate link cannot be a self-loop on {src!r}")
        transport = _validate_token(self.transport, field="transport")
        bw = _validate_float(self.bandwidth_gbps, field="bandwidth_gbps", positive=True)
        lat = _validate_float(self.latency_ms, field="latency_ms", non_negative=True)
        bidir = _validate_bool(self.bidirectional, field="bidirectional")
        up = _validate_bool(self.up, field="up")
        srg = (
            None
            if self.shared_risk_group is None
            else _validate_token(self.shared_risk_group, field="shared_risk_group")
        )
        shared_nic = _validate_bool(self.shared_nic, field="shared_nic")
        object.__setattr__(self, "src", src)
        object.__setattr__(self, "dst", dst)
        object.__setattr__(self, "transport", transport)
        object.__setattr__(self, "bandwidth_gbps", bw)
        object.__setattr__(self, "latency_ms", lat)
        object.__setattr__(self, "bidirectional", bidir)
        object.__setattr__(self, "up", up)
        object.__setattr__(self, "shared_risk_group", srg)
        object.__setattr__(self, "shared_nic", shared_nic)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "bandwidth_gbps": self.bandwidth_gbps,
            "bidirectional": self.bidirectional,
            "dst": self.dst,
            "latency_ms": self.latency_ms,
            "shared_nic": self.shared_nic,
            "shared_risk_group": self.shared_risk_group,
            "src": self.src,
            "transport": self.transport,
            "up": self.up,
        }

    def _sort_key(self) -> tuple[str, str, str, bool, bool, bool, str, float, float]:
        return (
            self.src,
            self.dst,
            self.transport,
            self.bidirectional,
            self.up,
            self.shared_nic,
            "" if self.shared_risk_group is None else self.shared_risk_group,
            self.bandwidth_gbps,
            self.latency_ms,
        )


@dataclass(frozen=True, slots=True)
class RingTopology:
    """Ordered unidirectional point-to-point ring paired with alternate failover links."""

    nodes: tuple[str, ...]
    ring_link_bandwidth_gbps: float = 10.0
    ring_link_latency_ms: float = 0.05
    alternate_links: tuple[AlternateLink, ...] = ()
    node_reboot_srg_impacts: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.nodes, (str, bytes)):
            raise RingValidationError("nodes must be a sequence of node identifiers, not str/bytes")
        node_tuple = tuple(_validate_node_id(n, field="nodes") for n in self.nodes)
        if len(node_tuple) < MIN_RING_NODES:
            raise RingValidationError(
                f"unidirectional ring requires at least {MIN_RING_NODES} nodes, "
                f"got {len(node_tuple)}"
            )
        if len(node_tuple) > MAX_RING_NODES:
            raise RingValidationError(
                f"ring exceeds maximum of {MAX_RING_NODES} nodes, got {len(node_tuple)}"
            )
        if len(set(node_tuple)) != len(node_tuple):
            raise RingValidationError("ring nodes must be unique")

        ring_bw = _validate_float(
            self.ring_link_bandwidth_gbps,
            field="ring_link_bandwidth_gbps",
            positive=True,
        )
        ring_lat = _validate_float(
            self.ring_link_latency_ms,
            field="ring_link_latency_ms",
            non_negative=True,
        )

        node_set = frozenset(node_tuple)
        alt_list: list[AlternateLink] = []
        for link in self.alternate_links:
            if not isinstance(link, AlternateLink):
                raise RingValidationError(
                    f"alternate_links entries must be AlternateLink, got {type(link).__name__}"
                )
            if link.src not in node_set or link.dst not in node_set:
                raise RingValidationError(
                    f"alternate link {link.src!r}->{link.dst!r} references unknown ring node"
                )
            alt_list.append(link)
        alt_tuple = tuple(sorted(alt_list, key=lambda item: item._sort_key()))

        seen_srg_nodes: set[str] = set()
        normalized_srg: list[tuple[str, tuple[str, ...]]] = []
        for entry in self.node_reboot_srg_impacts:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise RingValidationError(
                    "node_reboot_srg_impacts entries must be (node, (srg, ...)) tuples"
                )
            node_name, raw_srgs = entry
            node_id = _validate_node_id(node_name, field="node_reboot_srg_impacts.node")
            if node_id not in node_set:
                raise RingValidationError(
                    f"node_reboot_srg_impacts references unknown ring node {node_id!r}"
                )
            if node_id in seen_srg_nodes:
                raise RingValidationError(f"duplicate node {node_id!r} in node_reboot_srg_impacts")
            seen_srg_nodes.add(node_id)
            if isinstance(raw_srgs, (str, bytes)):
                raise RingValidationError("SRG list for a node must be a sequence, not str/bytes")
            srg_tokens = tuple(
                sorted({_validate_token(s, field="shared_risk_group") for s in raw_srgs})
            )
            if srg_tokens:
                normalized_srg.append((node_id, srg_tokens))
        normalized_srg.sort(key=lambda item: item[0])

        object.__setattr__(self, "nodes", node_tuple)
        object.__setattr__(self, "ring_link_bandwidth_gbps", ring_bw)
        object.__setattr__(self, "ring_link_latency_ms", ring_lat)
        object.__setattr__(self, "alternate_links", alt_tuple)
        object.__setattr__(self, "node_reboot_srg_impacts", tuple(normalized_srg))

    @classmethod
    def create(
        cls,
        nodes: Sequence[str],
        *,
        ring_link_bandwidth_gbps: float = 10.0,
        ring_link_latency_ms: float = 0.05,
        alternate_links: Sequence[AlternateLink] = (),
        node_reboot_srg_impacts: Mapping[str, Sequence[str]] | None = None,
    ) -> RingTopology:
        """Construct a :class:`RingTopology` from ergonomic sequences/mappings."""
        srg_tuple: tuple[tuple[str, tuple[str, ...]], ...] = ()
        if node_reboot_srg_impacts is not None:
            srg_tuple = tuple((node, tuple(srgs)) for node, srgs in node_reboot_srg_impacts.items())
        return cls(
            nodes=tuple(nodes),
            ring_link_bandwidth_gbps=ring_link_bandwidth_gbps,
            ring_link_latency_ms=ring_link_latency_ms,
            alternate_links=tuple(alternate_links),
            node_reboot_srg_impacts=srg_tuple,
        )

    @classmethod
    def with_shared_underlay(
        cls,
        nodes: Sequence[str],
        *,
        ring_link_bandwidth_gbps: float = 10.0,
        ring_link_latency_ms: float = 0.05,
        underlay_bandwidth_gbps: float = 1.0,
        underlay_latency_ms: float = 0.25,
        underlay_transport: str = "underlay_eth",
        underlay_nodes: Sequence[str] | None = None,
        shared_risk_group: str | None = None,
        node_reboot_srg_impacts: Mapping[str, Sequence[str]] | None = None,
    ) -> RingTopology:
        """Build a unidirectional ring backed by a shared L2/L3 underlay fabric.

        Each underlay-attached node shares a single physical NIC (egress and
        ingress capacity ``underlay_bandwidth_gbps``) across all underlay peers.
        """
        if underlay_nodes is not None and isinstance(underlay_nodes, (str, bytes)):
            raise RingValidationError(
                "underlay_nodes must be a sequence of node IDs, not str/bytes"
            )
        node_tuple = tuple(nodes)
        members = node_tuple if underlay_nodes is None else tuple(underlay_nodes)
        if len(set(members)) != len(members):
            raise RingValidationError("underlay_nodes must not contain duplicate node IDs")
        links: list[AlternateLink] = []
        for idx, src in enumerate(members):
            for dst in members[idx + 1 :]:
                links.append(
                    AlternateLink(
                        src=src,
                        dst=dst,
                        transport=underlay_transport,
                        bandwidth_gbps=underlay_bandwidth_gbps,
                        latency_ms=underlay_latency_ms,
                        bidirectional=True,
                        up=True,
                        shared_risk_group=shared_risk_group,
                        shared_nic=True,
                    )
                )
        return cls.create(
            node_tuple,
            ring_link_bandwidth_gbps=ring_link_bandwidth_gbps,
            ring_link_latency_ms=ring_link_latency_ms,
            alternate_links=links,
            node_reboot_srg_impacts=node_reboot_srg_impacts,
        )

    @classmethod
    def with_counter_ring(
        cls,
        nodes: Sequence[str],
        *,
        ring_link_bandwidth_gbps: float = 10.0,
        ring_link_latency_ms: float = 0.05,
        counter_bandwidth_gbps: float = 10.0,
        counter_latency_ms: float = 0.05,
        counter_transport: str = "counter_ring",
        bidirectional: bool = False,
        node_reboot_srg_impacts: Mapping[str, Sequence[str]] | None = None,
    ) -> RingTopology:
        """Build a unidirectional ring plus a reverse (or bidirectional) counter-ring."""
        node_tuple = tuple(nodes)
        n = len(node_tuple)
        links = [
            AlternateLink(
                src=node_tuple[(idx + 1) % n],
                dst=node_tuple[idx],
                transport=counter_transport,
                bandwidth_gbps=counter_bandwidth_gbps,
                latency_ms=counter_latency_ms,
                bidirectional=bidirectional,
                up=True,
            )
            for idx in range(n)
        ]
        return cls.create(
            node_tuple,
            ring_link_bandwidth_gbps=ring_link_bandwidth_gbps,
            ring_link_latency_ms=ring_link_latency_ms,
            alternate_links=links,
            node_reboot_srg_impacts=node_reboot_srg_impacts,
        )

    @classmethod
    def with_bypass_chords(
        cls,
        nodes: Sequence[str],
        *,
        stride: int = 2,
        ring_link_bandwidth_gbps: float = 10.0,
        ring_link_latency_ms: float = 0.05,
        chord_bandwidth_gbps: float = 2.5,
        chord_latency_ms: float = 0.15,
        chord_transport: str = "bypass_chord",
        bidirectional: bool = True,
        node_reboot_srg_impacts: Mapping[str, Sequence[str]] | None = None,
    ) -> RingTopology:
        """Build a unidirectional ring augmented with fixed-stride bypass chords."""
        node_tuple = tuple(nodes)
        n = len(node_tuple)
        checked_stride = _validate_int(stride, field="stride", minimum=2, maximum=max(2, n - 1))
        if n <= checked_stride:
            raise RingValidationError(
                f"bypass stride {checked_stride} requires at least {checked_stride + 1} ring nodes"
            )
        seen_pairs: set[tuple[str, str]] = set()
        links: list[AlternateLink] = []
        for idx in range(n):
            src = node_tuple[idx]
            dst = node_tuple[(idx + checked_stride) % n]
            key = (min(src, dst), max(src, dst)) if bidirectional else (src, dst)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            links.append(
                AlternateLink(
                    src=src,
                    dst=dst,
                    transport=chord_transport,
                    bandwidth_gbps=chord_bandwidth_gbps,
                    latency_ms=chord_latency_ms,
                    bidirectional=bidirectional,
                    up=True,
                )
            )
        return cls.create(
            node_tuple,
            ring_link_bandwidth_gbps=ring_link_bandwidth_gbps,
            ring_link_latency_ms=ring_link_latency_ms,
            alternate_links=links,
            node_reboot_srg_impacts=node_reboot_srg_impacts,
        )

    def _index_of(self, node: str) -> int:
        try:
            return self.nodes.index(node)
        except ValueError as exc:
            raise RingValidationError(f"unknown ring node {node!r}") from exc

    def downstream_of(self, node: str) -> str:
        """Return the immediate clockwise downstream peer ``node -> downstream``."""
        idx = self._index_of(node)
        return self.nodes[(idx + 1) % len(self.nodes)]

    def upstream_of(self, node: str) -> str:
        """Return the immediate counter-clockwise upstream peer ``upstream -> node``."""
        idx = self._index_of(node)
        return self.nodes[(idx - 1) % len(self.nodes)]

    def are_adjacent(self, node_a: str, node_b: str) -> bool:
        """Return True iff ``node_a`` and ``node_b`` are direct ring neighbors."""
        idx_a = self._index_of(node_a)
        idx_b = self._index_of(node_b)
        n = len(self.nodes)
        return (idx_a + 1) % n == idx_b or (idx_b + 1) % n == idx_a

    def ring_edges(self) -> tuple[tuple[str, str], ...]:
        """Return all primary directed ring edges in clockwise order."""
        n = len(self.nodes)
        return tuple((self.nodes[i], self.nodes[(i + 1) % n]) for i in range(n))

    def srg_impacts_for(self, node: str) -> frozenset[str]:
        """Return SRLGs tripped when ``node`` is offline or rebooting."""
        self._index_of(node)
        for item_node, srgs in self.node_reboot_srg_impacts:
            if item_node == node:
                return frozenset(srgs)
        return frozenset()

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "alternate_links": [link.canonical_dict() for link in self.alternate_links],
            "node_reboot_srg_impacts": {
                node: list(srgs) for node, srgs in self.node_reboot_srg_impacts
            },
            "nodes": list(self.nodes),
            "ring_link_bandwidth_gbps": self.ring_link_bandwidth_gbps,
            "ring_link_latency_ms": self.ring_link_latency_ms,
        }

    def sha256(self) -> str:
        """Return deterministic SHA-256 hex digest of this topology definition."""
        return _sha256_canonical(self.canonical_dict())


@dataclass(frozen=True, slots=True)
class FlowDemand:
    """Directed KV/control traffic demand used to verify failover capacity."""

    src: str
    dst: str
    demand_gbps: float
    label: str = "kv_flow"

    def __post_init__(self) -> None:
        src = _validate_node_id(self.src, field="src")
        dst = _validate_node_id(self.dst, field="dst")
        if src == dst:
            raise RingValidationError(f"flow demand cannot be a self-loop on {src!r}")
        demand = _validate_float(self.demand_gbps, field="demand_gbps", positive=True)
        label = _validate_token(self.label, field="label")
        object.__setattr__(self, "src", src)
        object.__setattr__(self, "dst", dst)
        object.__setattr__(self, "demand_gbps", demand)
        object.__setattr__(self, "label", label)


@dataclass(frozen=True, slots=True)
class RebootSafetyPolicy:
    """Configurable invariants enforced during ring maintenance validation."""

    require_drain_before_reboot: bool = True
    require_upstream_pause: bool = False
    require_target_resume_before_downstream: bool = True
    require_clean_restore: bool = True
    max_concurrent_reboots: int = 1
    forbid_adjacent_concurrent_reboots: bool = True
    min_online_nodes: int = 2
    min_failover_bandwidth_gbps: float = 0.0
    max_failover_hops: int | None = None
    strict_redundant_actions: bool = False

    def __post_init__(self) -> None:
        req_drain = _validate_bool(
            self.require_drain_before_reboot,
            field="require_drain_before_reboot",
        )
        req_up = _validate_bool(
            self.require_upstream_pause,
            field="require_upstream_pause",
        )
        req_tgt_resume = _validate_bool(
            self.require_target_resume_before_downstream,
            field="require_target_resume_before_downstream",
        )
        req_clean = _validate_bool(
            self.require_clean_restore,
            field="require_clean_restore",
        )
        max_conc = _validate_int(
            self.max_concurrent_reboots,
            field="max_concurrent_reboots",
            minimum=1,
            maximum=MAX_RING_NODES,
        )
        forbid_adj = _validate_bool(
            self.forbid_adjacent_concurrent_reboots,
            field="forbid_adjacent_concurrent_reboots",
        )
        min_online = _validate_int(
            self.min_online_nodes,
            field="min_online_nodes",
            minimum=1,
            maximum=MAX_RING_NODES,
        )
        min_bw = _validate_float(
            self.min_failover_bandwidth_gbps,
            field="min_failover_bandwidth_gbps",
            non_negative=True,
        )
        max_hops = (
            None
            if self.max_failover_hops is None
            else _validate_int(
                self.max_failover_hops,
                field="max_failover_hops",
                minimum=1,
                maximum=MAX_RING_NODES,
            )
        )
        strict_red = _validate_bool(
            self.strict_redundant_actions,
            field="strict_redundant_actions",
        )
        object.__setattr__(self, "require_drain_before_reboot", req_drain)
        object.__setattr__(self, "require_upstream_pause", req_up)
        object.__setattr__(self, "require_target_resume_before_downstream", req_tgt_resume)
        object.__setattr__(self, "require_clean_restore", req_clean)
        object.__setattr__(self, "max_concurrent_reboots", max_conc)
        object.__setattr__(self, "forbid_adjacent_concurrent_reboots", forbid_adj)
        object.__setattr__(self, "min_online_nodes", min_online)
        object.__setattr__(self, "min_failover_bandwidth_gbps", min_bw)
        object.__setattr__(self, "max_failover_hops", max_hops)
        object.__setattr__(self, "strict_redundant_actions", strict_red)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "forbid_adjacent_concurrent_reboots": self.forbid_adjacent_concurrent_reboots,
            "max_concurrent_reboots": self.max_concurrent_reboots,
            "max_failover_hops": self.max_failover_hops,
            "min_failover_bandwidth_gbps": self.min_failover_bandwidth_gbps,
            "min_online_nodes": self.min_online_nodes,
            "require_clean_restore": self.require_clean_restore,
            "require_drain_before_reboot": self.require_drain_before_reboot,
            "require_target_resume_before_downstream": self.require_target_resume_before_downstream,
            "require_upstream_pause": self.require_upstream_pause,
            "strict_redundant_actions": self.strict_redundant_actions,
        }

    def weakening_reasons(self, required: RebootSafetyPolicy) -> tuple[str, ...]:
        """Return deterministic descriptions of every field weaker than ``required``."""
        if not isinstance(required, RebootSafetyPolicy):
            raise RingValidationError(
                f"required policy must be RebootSafetyPolicy, got {type(required).__name__}"
            )
        reasons: list[str] = []
        if required.forbid_adjacent_concurrent_reboots and not (
            self.forbid_adjacent_concurrent_reboots
        ):
            reasons.append("forbid_adjacent_concurrent_reboots=False (required True)")
        if self.max_concurrent_reboots > required.max_concurrent_reboots:
            reasons.append(
                f"max_concurrent_reboots={self.max_concurrent_reboots} "
                f"(required <= {required.max_concurrent_reboots})"
            )
        if required.max_failover_hops is not None and (
            self.max_failover_hops is None or self.max_failover_hops > required.max_failover_hops
        ):
            reasons.append(
                f"max_failover_hops={self.max_failover_hops} "
                f"(required <= {required.max_failover_hops})"
            )
        if self.min_failover_bandwidth_gbps + 1e-9 < required.min_failover_bandwidth_gbps:
            reasons.append(
                f"min_failover_bandwidth_gbps={self.min_failover_bandwidth_gbps} "
                f"(required >= {required.min_failover_bandwidth_gbps})"
            )
        if self.min_online_nodes < required.min_online_nodes:
            reasons.append(
                f"min_online_nodes={self.min_online_nodes} "
                f"(required >= {required.min_online_nodes})"
            )
        if required.require_clean_restore and not self.require_clean_restore:
            reasons.append("require_clean_restore=False (required True)")
        if required.require_drain_before_reboot and not self.require_drain_before_reboot:
            reasons.append("require_drain_before_reboot=False (required True)")
        if required.require_target_resume_before_downstream and not (
            self.require_target_resume_before_downstream
        ):
            reasons.append("require_target_resume_before_downstream=False (required True)")
        if required.require_upstream_pause and not self.require_upstream_pause:
            reasons.append("require_upstream_pause=False (required True)")
        if required.strict_redundant_actions and not self.strict_redundant_actions:
            reasons.append("strict_redundant_actions=False (required True)")
        return tuple(reasons)

    def meets_or_exceeds(self, required: RebootSafetyPolicy) -> bool:
        """Return ``True`` iff every field is at least as strict as ``required``."""
        return len(self.weakening_reasons(required)) == 0

    def strictest_with(self, other: RebootSafetyPolicy) -> RebootSafetyPolicy:
        """Return the join policy enforcing the stricter setting of ``self`` and ``other``."""
        if not isinstance(other, RebootSafetyPolicy):
            raise RingValidationError(
                f"other policy must be RebootSafetyPolicy, got {type(other).__name__}"
            )
        if self.max_failover_hops is None:
            tightest_hops = other.max_failover_hops
        elif other.max_failover_hops is None:
            tightest_hops = self.max_failover_hops
        else:
            tightest_hops = min(self.max_failover_hops, other.max_failover_hops)
        return RebootSafetyPolicy(
            require_drain_before_reboot=(
                self.require_drain_before_reboot or other.require_drain_before_reboot
            ),
            require_upstream_pause=self.require_upstream_pause or other.require_upstream_pause,
            require_target_resume_before_downstream=(
                self.require_target_resume_before_downstream
                or other.require_target_resume_before_downstream
            ),
            require_clean_restore=self.require_clean_restore or other.require_clean_restore,
            max_concurrent_reboots=min(self.max_concurrent_reboots, other.max_concurrent_reboots),
            forbid_adjacent_concurrent_reboots=(
                self.forbid_adjacent_concurrent_reboots or other.forbid_adjacent_concurrent_reboots
            ),
            min_online_nodes=max(self.min_online_nodes, other.min_online_nodes),
            min_failover_bandwidth_gbps=max(
                self.min_failover_bandwidth_gbps, other.min_failover_bandwidth_gbps
            ),
            max_failover_hops=tightest_hops,
            strict_redundant_actions=(
                self.strict_redundant_actions or other.strict_redundant_actions
            ),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RebootSafetyPolicy:
        if not isinstance(data, Mapping):
            raise RingValidationError(f"policy must be a mapping, got {type(data).__name__}")
        allowed = frozenset(cls().canonical_dict().keys())
        keys = frozenset(data.keys())
        extra = sorted(keys - allowed)
        missing = sorted(allowed - keys)
        if extra or missing:
            raise RingValidationError(f"policy key mismatch: missing={missing}, extra={extra}")
        return cls(
            require_drain_before_reboot=data["require_drain_before_reboot"],
            require_upstream_pause=data["require_upstream_pause"],
            require_target_resume_before_downstream=data["require_target_resume_before_downstream"],
            require_clean_restore=data["require_clean_restore"],
            max_concurrent_reboots=data["max_concurrent_reboots"],
            forbid_adjacent_concurrent_reboots=data["forbid_adjacent_concurrent_reboots"],
            min_online_nodes=data["min_online_nodes"],
            min_failover_bandwidth_gbps=data["min_failover_bandwidth_gbps"],
            max_failover_hops=data["max_failover_hops"],
            strict_redundant_actions=data["strict_redundant_actions"],
        )


@dataclass(frozen=True, slots=True)
class MaintenanceStep:
    """Single atomic operation inside a planned ring maintenance sequence."""

    action: StepAction
    node: str
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.action, StepAction):
            if isinstance(self.action, str):
                try:
                    action = StepAction(self.action)
                except ValueError as exc:
                    raise RingValidationError(f"unknown step action {self.action!r}") from exc
            else:
                raise RingValidationError(
                    f"action must be StepAction, got {type(self.action).__name__}"
                )
        else:
            action = self.action
        node = _validate_node_id(self.node, field="step.node")
        if not isinstance(self.note, str):
            raise RingValidationError(f"step.note must be str, got {type(self.note).__name__}")
        if len(self.note) > _MAX_NOTE_LEN:
            raise RingValidationError(f"step.note exceeds {_MAX_NOTE_LEN} characters")
        if any(ord(ch) < 32 or ord(ch) > 126 for ch in self.note):
            raise RingValidationError("step.note must contain printable ASCII characters only")
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "node", node)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "node": self.node,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MaintenanceStep:
        if not isinstance(data, Mapping):
            raise RingValidationError(f"step must be a mapping, got {type(data).__name__}")
        allowed = frozenset({"action", "node", "note"})
        keys = frozenset(data.keys())
        if keys != allowed:
            raise RingValidationError(
                f"step key mismatch: expected {sorted(allowed)}, got {sorted(keys)}"
            )
        return cls(action=data["action"], node=data["node"], note=data["note"])


@dataclass(frozen=True, slots=True)
class SafetyViolation:
    """Single safety or continuity violation detected during simulation."""

    step_index: int | None
    code: ViolationCode
    node: str
    peer: str | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "message": self.message,
            "node": self.node,
            "peer": self.peer,
            "step_index": self.step_index,
        }


@dataclass(frozen=True, slots=True)
class ReroutedPath:
    """Failover path computed for a disrupted ring edge or offline node span."""

    src: str
    dst: str
    reason: str
    path: tuple[str, ...]
    hops: int | None
    bottleneck_bandwidth_gbps: float
    total_latency_ms: float | None


@dataclass(frozen=True, slots=True)
class FlowRoutingOutcome:
    """Simulated failover routing outcome for an individual traffic demand."""

    label: str
    src: str
    dst: str
    demand_gbps: float
    path: tuple[str, ...]
    reachable: bool
    active: bool


@dataclass(frozen=True, slots=True)
class LinkLoad:
    """Aggregated directional link utilization during failover traffic routing."""

    src: str
    dst: str
    capacity_gbps: float
    load_gbps: float
    utilization: float
    overloaded: bool


@dataclass(frozen=True, slots=True)
class FailoverSnapshot:
    """Graph connectivity, failover routing, and capacity state at a point in time."""

    online_nodes: tuple[str, ...]
    offline_nodes: tuple[str, ...]
    paused_mesh_nodes: tuple[str, ...]
    drained_nodes: tuple[str, ...]
    eagain_wedged_nodes: tuple[str, ...]
    tripped_srgs: tuple[str, ...]
    active_ring_edges: tuple[tuple[str, str], ...]
    active_alternate_edges: tuple[tuple[str, str], ...]
    strongly_connected_components: tuple[tuple[str, ...], ...]
    is_partition_free: bool
    disconnected_pairs_count: int
    unreachable_pairs_sample: tuple[tuple[str, str], ...]
    max_shortest_path_hops: int | None
    min_pair_bandwidth_gbps: float | None
    rerouted_paths: tuple[ReroutedPath, ...]
    flow_outcomes: tuple[FlowRoutingOutcome, ...]
    overloaded_links: tuple[LinkLoad, ...]


@dataclass(frozen=True, slots=True)
class StepTrace:
    """Per-step simulation record combining step action, snapshot, and diagnostics."""

    step_index: int
    step: MaintenanceStep
    snapshot: FailoverSnapshot
    step_violations: tuple[SafetyViolation, ...]
    step_warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MaintenanceValidationResult:
    """Complete validation and failover-simulation report for a maintenance sequence."""

    topology_sha256: str
    is_safe: bool
    violations: tuple[SafetyViolation, ...]
    warnings: tuple[str, ...]
    traces: tuple[StepTrace, ...]
    eagain_hazard_nodes: tuple[str, ...]
    partition_step_indices: tuple[int, ...]
    worst_case_diameter_hops: int | None
    min_failover_bandwidth_gbps: float | None
    final_online_nodes: tuple[str, ...]
    final_paused_mesh_nodes: tuple[str, ...]
    final_paused_healer_nodes: tuple[str, ...]
    final_drained_nodes: tuple[str, ...]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "eagain_hazard_nodes": list(self.eagain_hazard_nodes),
            "is_safe": self.is_safe,
            "min_failover_bandwidth_gbps": self.min_failover_bandwidth_gbps,
            "partition_step_indices": list(self.partition_step_indices),
            "step_count": len(self.traces),
            "violation_count": len(self.violations),
            "warning_count": len(self.warnings),
            "worst_case_diameter_hops": self.worst_case_diameter_hops,
        }


@dataclass(frozen=True, slots=True)
class MaintenancePlan:
    """Deterministic, SHA-256-sealed maintenance plan and validation proof."""

    schema_version: str
    topology_sha256: str
    plan_sha256: str
    target_nodes: tuple[str, ...]
    policy: RebootSafetyPolicy
    steps: tuple[MaintenanceStep, ...]
    validation: MaintenanceValidationResult

    @property
    def is_safe(self) -> bool:
        return self.validation.is_safe

    def _hashable_payload(self) -> dict[str, Any]:
        return {
            "policy": self.policy.canonical_dict(),
            "schema_version": self.schema_version,
            "steps": [step.to_dict() for step in self.steps],
            "target_nodes": list(self.target_nodes),
            "topology_sha256": self.topology_sha256,
        }

    def verify_digest(self, topology: RingTopology | None = None) -> bool:
        """Verify ``plan_sha256`` (and optionally ``topology_sha256``) in constant time."""
        if self.schema_version != RING_PLAN_SCHEMA_VERSION:
            return False
        if not _SHA256_HEX_RE.match(self.plan_sha256):
            return False
        if not _SHA256_HEX_RE.match(self.topology_sha256):
            return False
        if topology is not None and not hmac.compare_digest(
            self.topology_sha256, topology.sha256()
        ):
            return False
        expected = _sha256_canonical(self._hashable_payload())
        return hmac.compare_digest(self.plan_sha256, expected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_sha256": self.plan_sha256,
            "policy": self.policy.canonical_dict(),
            "schema_version": self.schema_version,
            "steps": [step.to_dict() for step in self.steps],
            "summary": self.validation.summary_dict(),
            "target_nodes": list(self.target_nodes),
            "topology_sha256": self.topology_sha256,
        }

    def to_canonical_json(self) -> str:
        return _canonical_json(self.to_dict())


@dataclass(frozen=True, slots=True, order=True)
class _DirectedEdge:
    src: str
    dst: str
    bandwidth_gbps: float
    latency_ms: float
    transport: str
    is_ring: bool
    shared_nic: bool


@dataclass(slots=True)
class _MutableNodeState:
    online: bool = True
    rebooting: bool = False
    healer_paused: bool = False
    mesh_paused: bool = False
    drained: bool = False
    eagain_wedged: bool = False
    pending_target_mesh_resume: bool = False


def _tarjan_scc_iterative(
    nodes: Sequence[str],
    adjacency: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, ...], ...]:
    """Deterministic iterative Tarjan strongly connected components."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    components: list[tuple[str, ...]] = []

    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nbr_idx = call_stack[-1]
            neighbors = adjacency[v]
            if nbr_idx < len(neighbors):
                call_stack[-1] = (v, nbr_idx + 1)
                w = neighbors[nbr_idx]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack and indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        member = stack.pop()
                        on_stack.remove(member)
                        comp.append(member)
                        if member == v:
                            break
                    components.append(tuple(sorted(comp)))

    components.sort(key=lambda c: (-len(c), c))
    return tuple(components)


def _shortest_path(
    src: str,
    dst: str,
    edge_adj: Mapping[str, Sequence[_DirectedEdge]],
    *,
    min_bandwidth_gbps: float = 0.0,
) -> tuple[tuple[str, ...], tuple[_DirectedEdge, ...], float, float] | None:
    """Deterministic shortest-hop (tie-broken by latency, -bandwidth, node order) path."""
    if src == dst:
        return ((src,), (), float("inf"), 0.0)
    # Priority key: (hops, total_latency_ms, -bottleneck_bw, path_tuple, traversed_edges)
    heap: list[tuple[int, float, float, tuple[str, ...], tuple[_DirectedEdge, ...]]] = [
        (0, 0.0, -float("inf"), (src,), ())
    ]
    best_cost: dict[str, tuple[int, float, float]] = {src: (0, 0.0, -float("inf"))}

    while heap:
        hops, lat, neg_bw, path, edges = heapq.heappop(heap)
        cur = path[-1]
        if cur == dst:
            return (path, edges, -neg_bw, lat)
        recorded = best_cost.get(cur)
        if recorded is not None and (hops, lat, neg_bw) > recorded:
            continue
        cur_bw = -neg_bw
        for edge in edge_adj[cur]:
            if edge.bandwidth_gbps + 1e-9 < min_bandwidth_gbps:
                continue
            nxt = edge.dst
            if nxt in path:
                continue
            nxt_hops = hops + 1
            nxt_lat = lat + edge.latency_ms
            nxt_bw = min(cur_bw, edge.bandwidth_gbps)
            cand_cost = (nxt_hops, nxt_lat, -nxt_bw)
            prev_cost = best_cost.get(nxt)
            if prev_cost is None or cand_cost < prev_cost:
                best_cost[nxt] = cand_cost
                heapq.heappush(
                    heap,
                    (nxt_hops, nxt_lat, -nxt_bw, (*path, nxt), (*edges, edge)),
                )
    return None


def _all_pairs_shortest_hops(
    online_nodes: Sequence[str],
    adjacency: Mapping[str, Sequence[str]],
) -> tuple[int, tuple[tuple[str, str], ...], int | None]:
    """Compute unreachable pair count, deterministic sample, and directed diameter."""
    n = len(online_nodes)
    if n == 0:
        return (0, (), None)
    if n == 1:
        return (0, (), 0)
    unreachable_count = 0
    unreachable_sample: list[tuple[str, str]] = []
    diameter = 0

    for src in online_nodes:
        dist: dict[str, int] = {src: 0}
        q: deque[str] = deque([src])
        while q:
            u = q.popleft()
            d_next = dist[u] + 1
            for v in adjacency[u]:
                if v not in dist:
                    dist[v] = d_next
                    q.append(v)
        for dst in online_nodes:
            if dst == src:
                continue
            d = dist.get(dst)
            if d is None:
                unreachable_count += 1
                if len(unreachable_sample) < _MAX_UNREACHABLE_SAMPLE:
                    unreachable_sample.append((src, dst))
            elif d > diameter:
                diameter = d

    return (
        unreachable_count,
        tuple(unreachable_sample),
        None if unreachable_count > 0 else diameter,
    )


def _min_pair_widest_path_bandwidth(
    online_nodes: Sequence[str],
    max_edge_bw: Mapping[str, Sequence[tuple[str, float]]],
) -> float | None:
    """Compute minimum over all online (u, v) pairs of maximum bottleneck path bandwidth."""
    if len(online_nodes) <= 1:
        return None
    overall_min = float("inf")
    for src in online_nodes:
        best_bw: dict[str, float] = {src: float("inf")}
        heap: list[tuple[float, str]] = [(-float("inf"), src)]
        while heap:
            neg_cap, u = heapq.heappop(heap)
            cap = -neg_cap
            if cap < best_bw.get(u, 0.0):
                continue
            for v, edge_bw in max_edge_bw[u]:
                cand = min(cap, edge_bw)
                if cand > best_bw.get(v, 0.0):
                    best_bw[v] = cand
                    heapq.heappush(heap, (-cand, v))
        for dst in online_nodes:
            if dst == src:
                continue
            pair_bw = best_bw.get(dst, 0.0)
            if pair_bw < overall_min:
                overall_min = pair_bw
                if overall_min == 0.0:
                    return 0.0
    return overall_min


def _validate_node_collection(
    topology: RingTopology,
    items: Collection[str],
    *,
    field: str,
) -> frozenset[str]:
    if isinstance(items, (str, bytes)):
        raise RingValidationError(f"{field} must be a collection of node IDs, not str/bytes")
    node_set = frozenset(topology.nodes)
    out: set[str] = set()
    for raw in items:
        node = _validate_node_id(raw, field=field)
        if node not in node_set:
            raise RingValidationError(f"{field} references unknown ring node {node!r}")
        out.add(node)
    return frozenset(out)


def _validate_failed_links(
    topology: RingTopology,
    failed_links: Collection[tuple[str, str]],
) -> frozenset[tuple[str, str]]:
    node_set = frozenset(topology.nodes)
    out: set[tuple[str, str]] = set()
    for pair in failed_links:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise RingValidationError("failed_links entries must be (src, dst) tuples")
        src = _validate_node_id(pair[0], field="failed_links.src")
        dst = _validate_node_id(pair[1], field="failed_links.dst")
        if src not in node_set or dst not in node_set:
            raise RingValidationError(f"failed link {src!r}->{dst!r} references unknown ring node")
        out.add((src, dst))
    return frozenset(out)


def _validate_demands(
    topology: RingTopology,
    demands: Sequence[FlowDemand],
) -> tuple[FlowDemand, ...]:
    node_set = frozenset(topology.nodes)
    out: list[FlowDemand] = []
    for item in demands:
        if not isinstance(item, FlowDemand):
            raise RingValidationError(f"demands entries must be FlowDemand, got {type(item)}")
        if item.src not in node_set or item.dst not in node_set:
            raise RingValidationError(
                f"flow demand {item.src!r}->{item.dst!r} references unknown ring node"
            )
        out.append(item)
    return tuple(out)


def simulate_failover(
    topology: RingTopology,
    *,
    offline_nodes: Collection[str] = (),
    paused_mesh_nodes: Collection[str] = (),
    drained_nodes: Collection[str] = (),
    wedged_nodes: Collection[str] = (),
    failed_links: Collection[tuple[str, str]] = (),
    failed_srgs: Collection[str] = (),
    demands: Sequence[FlowDemand] = (),
    min_online_nodes: int = 1,
) -> FailoverSnapshot:
    """Evaluate ring + alternate-path continuity under a given failure/pause state."""
    if not isinstance(topology, RingTopology):
        raise RingValidationError(f"topology must be RingTopology, got {type(topology).__name__}")
    offline_set = _validate_node_collection(topology, offline_nodes, field="offline_nodes")
    paused_set = _validate_node_collection(topology, paused_mesh_nodes, field="paused_mesh_nodes")
    drained_set = _validate_node_collection(topology, drained_nodes, field="drained_nodes")
    wedged_set = _validate_node_collection(topology, wedged_nodes, field="wedged_nodes")
    failed_link_set = _validate_failed_links(topology, failed_links)
    if isinstance(failed_srgs, (str, bytes)):
        raise RingValidationError("failed_srgs must be a collection of SRG tokens, not str/bytes")
    tripped_srg_set = {_validate_token(s, field="failed_srgs") for s in failed_srgs}
    for off_node in offline_set:
        tripped_srg_set.update(topology.srg_impacts_for(off_node))
    checked_demands = _validate_demands(topology, demands)
    effective_min_online = _validate_int(
        min_online_nodes,
        field="min_online_nodes",
        minimum=1,
        maximum=MAX_RING_NODES,
    )
    if checked_demands and effective_min_online < 2:
        effective_min_online = 2

    online_nodes = tuple(n for n in topology.nodes if n not in offline_set)
    online_set = frozenset(online_nodes)
    ring_active_nodes = online_set - paused_set - wedged_set

    directed_edges: list[_DirectedEdge] = []
    active_ring_edges: list[tuple[str, str]] = []
    active_alt_edges_set: set[tuple[str, str]] = set()

    for src, dst in topology.ring_edges():
        if (
            src in ring_active_nodes
            and dst in ring_active_nodes
            and (src, dst) not in failed_link_set
        ):
            active_ring_edges.append((src, dst))
            directed_edges.append(
                _DirectedEdge(
                    src=src,
                    dst=dst,
                    bandwidth_gbps=topology.ring_link_bandwidth_gbps,
                    latency_ms=topology.ring_link_latency_ms,
                    transport="ring_p2p",
                    is_ring=True,
                    shared_nic=False,
                )
            )

    for link in topology.alternate_links:
        if not link.up:
            continue
        if link.shared_risk_group is not None and link.shared_risk_group in tripped_srg_set:
            continue
        endpoints = [(link.src, link.dst)]
        if link.bidirectional:
            endpoints.append((link.dst, link.src))
        for u, v in endpoints:
            if u in online_set and v in online_set and (u, v) not in failed_link_set:
                active_alt_edges_set.add((u, v))
                directed_edges.append(
                    _DirectedEdge(
                        src=u,
                        dst=v,
                        bandwidth_gbps=link.bandwidth_gbps,
                        latency_ms=link.latency_ms,
                        transport=link.transport,
                        is_ring=False,
                        shared_nic=link.shared_nic,
                    )
                )

    directed_edges.sort(
        key=lambda e: (e.src, e.dst, e.latency_ms, -e.bandwidth_gbps, not e.is_ring, e.transport)
    )

    edge_adj: dict[str, list[_DirectedEdge]] = {n: [] for n in online_nodes}
    pair_max_bw: dict[tuple[str, str], float] = {}
    edge_group_cap: dict[tuple[str, str, str, bool], float] = {}
    nic_egress_cap: dict[tuple[str, str], float] = {}
    nic_ingress_cap: dict[tuple[str, str], float] = {}
    for edge in directed_edges:
        edge_adj[edge.src].append(edge)
        key = (edge.src, edge.dst)
        prev_max = pair_max_bw.get(key, 0.0)
        if edge.bandwidth_gbps > prev_max:
            pair_max_bw[key] = edge.bandwidth_gbps
        eg_key = (edge.src, edge.dst, edge.transport, edge.is_ring)
        if edge.shared_nic:
            if edge.bandwidth_gbps > edge_group_cap.get(eg_key, 0.0):
                edge_group_cap[eg_key] = edge.bandwidth_gbps
            egress_key = (edge.src, edge.transport)
            if edge.bandwidth_gbps > nic_egress_cap.get(egress_key, 0.0):
                nic_egress_cap[egress_key] = edge.bandwidth_gbps
            ingress_key = (edge.dst, edge.transport)
            if edge.bandwidth_gbps > nic_ingress_cap.get(ingress_key, 0.0):
                nic_ingress_cap[ingress_key] = edge.bandwidth_gbps
        else:
            edge_group_cap[eg_key] = edge_group_cap.get(eg_key, 0.0) + edge.bandwidth_gbps

    simple_adj: dict[str, tuple[str, ...]] = {
        n: tuple(sorted({e.dst for e in edge_adj[n]})) for n in online_nodes
    }
    widest_adj: dict[str, tuple[tuple[str, float], ...]] = {
        n: tuple((dst, pair_max_bw[(n, dst)]) for dst in simple_adj[n]) for n in online_nodes
    }

    sccs = _tarjan_scc_iterative(online_nodes, simple_adj)
    # Zero online nodes is NEVER partition-free; require >= effective_min_online (strictly >= 1,
    # or >= 2 when active flow demands are present) forming a single strongly connected component.
    is_partition_free = len(online_nodes) >= effective_min_online and len(sccs) == 1
    unreachable_count, unreachable_sample, diameter = _all_pairs_shortest_hops(
        online_nodes, simple_adj
    )
    min_pair_bw = _min_pair_widest_path_bandwidth(online_nodes, widest_adj)

    # Compute rerouted failover paths for every disrupted ring edge between online endpoints
    # AND bypass spans flanking every offline node.
    active_ring_set = frozenset(active_ring_edges)
    rerouted: list[ReroutedPath] = []
    seen_reroute_keys: set[tuple[str, str, str]] = set()

    for src, dst in topology.ring_edges():
        if src in online_set and dst in online_set and (src, dst) not in active_ring_set:
            res = _shortest_path(src, dst, edge_adj)
            if res is None:
                rerouted.append(
                    ReroutedPath(
                        src=src,
                        dst=dst,
                        reason="paused_ring_edge",
                        path=(),
                        hops=None,
                        bottleneck_bandwidth_gbps=0.0,
                        total_latency_ms=None,
                    )
                )
            else:
                path, _edges, bw, lat = res
                rerouted.append(
                    ReroutedPath(
                        src=src,
                        dst=dst,
                        reason="paused_ring_edge",
                        path=path,
                        hops=len(path) - 1,
                        bottleneck_bandwidth_gbps=bw,
                        total_latency_ms=lat,
                    )
                )
            seen_reroute_keys.add((src, dst, "paused_ring_edge"))

    n_total = len(topology.nodes)
    if len(online_nodes) >= 2 and offline_set:
        for idx, node in enumerate(topology.nodes):
            if node not in offline_set:
                continue
            # Walk counter-clockwise to nearest online upstream and clockwise to downstream.
            up_node: str | None = None
            for step in range(1, n_total):
                cand = topology.nodes[(idx - step) % n_total]
                if cand in online_set:
                    up_node = cand
                    break
            down_node: str | None = None
            for step in range(1, n_total):
                cand = topology.nodes[(idx + step) % n_total]
                if cand in online_set:
                    down_node = cand
                    break
            if (
                up_node is not None
                and down_node is not None
                and up_node != down_node
                and (up_node, down_node, "offline_node_bypass") not in seen_reroute_keys
            ):
                seen_reroute_keys.add((up_node, down_node, "offline_node_bypass"))
                res = _shortest_path(up_node, down_node, edge_adj)
                if res is None:
                    rerouted.append(
                        ReroutedPath(
                            src=up_node,
                            dst=down_node,
                            reason="offline_node_bypass",
                            path=(),
                            hops=None,
                            bottleneck_bandwidth_gbps=0.0,
                            total_latency_ms=None,
                        )
                    )
                else:
                    path, _edges, bw, lat = res
                    rerouted.append(
                        ReroutedPath(
                            src=up_node,
                            dst=down_node,
                            reason="offline_node_bypass",
                            path=path,
                            hops=len(path) - 1,
                            bottleneck_bandwidth_gbps=bw,
                            total_latency_ms=lat,
                        )
                    )

    # Simulate optional directed KV/control flow demands over active edges, tracking both
    # per-link utilization and per-node shared physical NIC egress/ingress utilization.
    flow_outcomes: list[FlowRoutingOutcome] = []
    edge_group_loads: dict[tuple[str, str, str, bool], float] = {}
    nic_egress_loads: dict[tuple[str, str], float] = {}
    nic_ingress_loads: dict[tuple[str, str], float] = {}
    suspended_endpoints = offline_set | drained_set
    for flow in checked_demands:
        if flow.src in suspended_endpoints or flow.dst in suspended_endpoints:
            flow_outcomes.append(
                FlowRoutingOutcome(
                    label=flow.label,
                    src=flow.src,
                    dst=flow.dst,
                    demand_gbps=flow.demand_gbps,
                    path=(),
                    reachable=False,
                    active=False,
                )
            )
            continue
        res = _shortest_path(
            flow.src,
            flow.dst,
            edge_adj,
            min_bandwidth_gbps=flow.demand_gbps,
        )
        if res is None:
            res = _shortest_path(flow.src, flow.dst, edge_adj)
        if res is None:
            flow_outcomes.append(
                FlowRoutingOutcome(
                    label=flow.label,
                    src=flow.src,
                    dst=flow.dst,
                    demand_gbps=flow.demand_gbps,
                    path=(),
                    reachable=False,
                    active=True,
                )
            )
            continue
        path, traversed_edges, _bw, _lat = res
        flow_outcomes.append(
            FlowRoutingOutcome(
                label=flow.label,
                src=flow.src,
                dst=flow.dst,
                demand_gbps=flow.demand_gbps,
                path=path,
                reachable=True,
                active=True,
            )
        )
        for edge in traversed_edges:
            eg_key = (edge.src, edge.dst, edge.transport, edge.is_ring)
            edge_group_loads[eg_key] = edge_group_loads.get(eg_key, 0.0) + flow.demand_gbps
            if edge.shared_nic:
                egress_key = (edge.src, edge.transport)
                nic_egress_loads[egress_key] = (
                    nic_egress_loads.get(egress_key, 0.0) + flow.demand_gbps
                )
                ingress_key = (edge.dst, edge.transport)
                nic_ingress_loads[ingress_key] = (
                    nic_ingress_loads.get(ingress_key, 0.0) + flow.demand_gbps
                )

    overloaded_links: list[LinkLoad] = []
    for eg_key, load_gbps in sorted(edge_group_loads.items()):
        u, v, _transport, _is_ring = eg_key
        cap = edge_group_cap[eg_key]
        util = load_gbps / cap
        if load_gbps > cap + 1e-9:
            overloaded_links.append(
                LinkLoad(
                    src=u,
                    dst=v,
                    capacity_gbps=cap,
                    load_gbps=load_gbps,
                    utilization=util,
                    overloaded=True,
                )
            )
    for (node, transport), load_gbps in sorted(nic_egress_loads.items()):
        cap = nic_egress_cap[(node, transport)]
        util = load_gbps / cap
        if load_gbps > cap + 1e-9:
            overloaded_links.append(
                LinkLoad(
                    src=node,
                    dst=f"{transport}:egress",
                    capacity_gbps=cap,
                    load_gbps=load_gbps,
                    utilization=util,
                    overloaded=True,
                )
            )
    for (node, transport), load_gbps in sorted(nic_ingress_loads.items()):
        cap = nic_ingress_cap[(node, transport)]
        util = load_gbps / cap
        if load_gbps > cap + 1e-9:
            overloaded_links.append(
                LinkLoad(
                    src=f"{transport}:ingress",
                    dst=node,
                    capacity_gbps=cap,
                    load_gbps=load_gbps,
                    utilization=util,
                    overloaded=True,
                )
            )
    overloaded_links.sort(key=lambda item: (item.src, item.dst))

    return FailoverSnapshot(
        online_nodes=online_nodes,
        offline_nodes=tuple(n for n in topology.nodes if n in offline_set),
        paused_mesh_nodes=tuple(n for n in topology.nodes if n in paused_set),
        drained_nodes=tuple(n for n in topology.nodes if n in drained_set),
        eagain_wedged_nodes=tuple(n for n in topology.nodes if n in wedged_set),
        tripped_srgs=tuple(sorted(tripped_srg_set)),
        active_ring_edges=tuple(active_ring_edges),
        active_alternate_edges=tuple(sorted(active_alt_edges_set)),
        strongly_connected_components=sccs,
        is_partition_free=is_partition_free,
        disconnected_pairs_count=unreachable_count,
        unreachable_pairs_sample=unreachable_sample,
        max_shortest_path_hops=diameter,
        min_pair_bandwidth_gbps=min_pair_bw,
        rerouted_paths=tuple(rerouted),
        flow_outcomes=tuple(flow_outcomes),
        overloaded_links=tuple(overloaded_links),
    )


def validate_maintenance_sequence(
    topology: RingTopology,
    steps: Sequence[MaintenanceStep],
    *,
    policy: RebootSafetyPolicy | None = None,
    demands: Sequence[FlowDemand] = (),
    initial_paused_mesh: Collection[str] = (),
    initial_paused_healer: Collection[str] = (),
    initial_drained: Collection[str] = (),
) -> MaintenanceValidationResult:
    """Validate peer-pause ordering and simulate failover continuity across all steps."""
    if not isinstance(topology, RingTopology):
        raise RingValidationError(f"topology must be RingTopology, got {type(topology).__name__}")
    active_policy = RebootSafetyPolicy() if policy is None else policy
    if not isinstance(active_policy, RebootSafetyPolicy):
        raise RingValidationError(
            f"policy must be RebootSafetyPolicy, got {type(active_policy).__name__}"
        )
    if len(steps) > MAX_STEPS_PER_PLAN:
        raise RingValidationError(
            f"maintenance sequence exceeds {MAX_STEPS_PER_PLAN} steps (got {len(steps)})"
        )
    checked_demands = _validate_demands(topology, demands)
    init_mesh = _validate_node_collection(
        topology, initial_paused_mesh, field="initial_paused_mesh"
    )
    init_healer = _validate_node_collection(
        topology, initial_paused_healer, field="initial_paused_healer"
    )
    init_drained = _validate_node_collection(topology, initial_drained, field="initial_drained")

    node_set = frozenset(topology.nodes)
    states: dict[str, _MutableNodeState] = {
        node: _MutableNodeState(
            online=True,
            rebooting=False,
            healer_paused=node in init_healer,
            mesh_paused=node in init_mesh,
            drained=node in init_drained,
            eagain_wedged=False,
            pending_target_mesh_resume=False,
        )
        for node in topology.nodes
    }

    all_violations: list[SafetyViolation] = []
    all_warnings: list[str] = []
    traces: list[StepTrace] = []
    eagain_nodes_seen: set[str] = set()
    partition_steps: list[int] = []
    worst_diameter: int | None = 0
    min_bw_seen: float | None = None

    for idx, step in enumerate(steps):
        if not isinstance(step, MaintenanceStep):
            raise RingValidationError(
                f"steps[{idx}] must be MaintenanceStep, got {type(step).__name__}"
            )
        step_violations: list[SafetyViolation] = []
        step_warnings: list[str] = []

        def _add_violation(
            code: ViolationCode,
            node: str,
            message: str,
            *,
            peer: str | None = None,
            _idx: int = idx,
            _out: list[SafetyViolation] = step_violations,
        ) -> None:
            _out.append(
                SafetyViolation(
                    step_index=_idx,
                    code=code,
                    node=node,
                    peer=peer,
                    message=message,
                )
            )

        def _record_redundant(
            node: str,
            message: str,
            *,
            _idx: int = idx,
            _warns: list[str] = step_warnings,
            _add: Any = _add_violation,
        ) -> None:
            if active_policy.strict_redundant_actions:
                _add(ViolationCode.REDUNDANT_STATE_TRANSITION, node, message)
            else:
                _warns.append(f"step {_idx}: {message}")

        node = step.node
        action = step.action

        if node not in node_set:
            _add_violation(
                ViolationCode.UNKNOWN_NODE,
                node,
                f"step references unknown ring node {node!r}",
            )
        else:
            st = states[node]
            upstream = topology.upstream_of(node)
            downstream = topology.downstream_of(node)
            up_st = states[upstream]
            down_st = states[downstream]

            if action is StepAction.DRAIN_TRAFFIC:
                if not st.online:
                    _add_violation(
                        ViolationCode.ACTION_ON_OFFLINE_NODE,
                        node,
                        f"cannot drain traffic on offline/rebooting node {node!r}",
                    )
                elif st.drained:
                    _record_redundant(node, f"node {node!r} traffic is already drained")
                else:
                    st.drained = True

            elif action is StepAction.PAUSE_HEALER:
                if not st.online:
                    _add_violation(
                        ViolationCode.ACTION_ON_OFFLINE_NODE,
                        node,
                        f"cannot pause healer timer on offline/rebooting node {node!r}",
                    )
                elif st.healer_paused:
                    _record_redundant(node, f"healer timer on {node!r} is already paused")
                else:
                    st.healer_paused = True

            elif action is StepAction.PAUSE_MESH:
                if not st.online:
                    _add_violation(
                        ViolationCode.ACTION_ON_OFFLINE_NODE,
                        node,
                        f"cannot pause mesh service on offline/rebooting node {node!r}",
                    )
                else:
                    if not st.healer_paused:
                        _add_violation(
                            ViolationCode.HEALER_PAUSE_ORDER_HAZARD,
                            node,
                            (
                                f"pausing mesh on {node!r} while healer timer is active "
                                "risks timer-driven service resurrection before reboot"
                            ),
                        )
                    if st.mesh_paused:
                        _record_redundant(node, f"mesh service on {node!r} is already paused")
                    else:
                        st.mesh_paused = True

            elif action is StepAction.REBOOT_NODE:
                if st.rebooting or not st.online:
                    _add_violation(
                        ViolationCode.ALREADY_REBOOTING,
                        node,
                        f"node {node!r} is already rebooting/offline",
                    )
                else:
                    if active_policy.require_drain_before_reboot and not st.drained:
                        _add_violation(
                            ViolationCode.TARGET_NOT_DRAINED,
                            node,
                            f"rebooting {node!r} before draining traffic risks in-flight drops",
                        )
                    if not st.healer_paused:
                        _add_violation(
                            ViolationCode.TARGET_HEALER_UNPAUSED,
                            node,
                            f"rebooting {node!r} while its own healer timer is active",
                        )
                    if not st.mesh_paused:
                        _add_violation(
                            ViolationCode.TARGET_MESH_UNPAUSED,
                            node,
                            f"rebooting {node!r} while its own mesh service is active",
                        )
                    if not down_st.mesh_paused or not down_st.healer_paused:
                        missing_parts: list[str] = []
                        if not down_st.mesh_paused:
                            missing_parts.append("mesh_service")
                        if not down_st.healer_paused:
                            missing_parts.append("healer_timer")
                        down_st.eagain_wedged = True
                        eagain_nodes_seen.add(downstream)
                        _add_violation(
                            ViolationCode.DOWNSTREAM_EAGAIN_STALL_HAZARD,
                            node,
                            (
                                f"rebooting {node!r} with unpaused downstream peer "
                                f"{downstream!r} ({', '.join(missing_parts)} active) triggers "
                                f"EAGAIN stall hazard on ring link {node!r}->{downstream!r}"
                            ),
                            peer=downstream,
                        )
                    if active_policy.require_upstream_pause and (
                        not up_st.mesh_paused or not up_st.healer_paused
                    ):
                        _add_violation(
                            ViolationCode.UPSTREAM_UNPAUSED_HAZARD,
                            node,
                            (
                                f"policy requires pausing upstream peer {upstream!r} "
                                f"before rebooting {node!r}"
                            ),
                            peer=upstream,
                        )

                    currently_rebooting = [
                        other for other in topology.nodes if states[other].rebooting
                    ]
                    if len(currently_rebooting) + 1 > active_policy.max_concurrent_reboots:
                        _add_violation(
                            ViolationCode.CONCURRENT_REBOOT_LIMIT_EXCEEDED,
                            node,
                            (
                                f"rebooting {node!r} alongside {currently_rebooting} exceeds "
                                f"max_concurrent_reboots={active_policy.max_concurrent_reboots}"
                            ),
                        )
                    if active_policy.forbid_adjacent_concurrent_reboots:
                        for other in currently_rebooting:
                            if topology.are_adjacent(node, other):
                                _add_violation(
                                    ViolationCode.ADJACENT_REBOOT_HAZARD,
                                    node,
                                    (
                                        f"simultaneous reboot of adjacent ring peers "
                                        f"{node!r} and {other!r} breaks peer-pause ownership"
                                    ),
                                    peer=other,
                                )

                    st.online = False
                    st.rebooting = True
                    st.pending_target_mesh_resume = True
                    # A clean reboot clears any prior EAGAIN wedge on the rebooted node itself.
                    st.eagain_wedged = False

            elif action is StepAction.WAIT_READY:
                if not st.rebooting:
                    _add_violation(
                        ViolationCode.NOT_REBOOTING,
                        node,
                        f"wait_ready called for {node!r}, which is not rebooting",
                    )
                else:
                    st.online = True
                    st.rebooting = False

            elif action is StepAction.RESUME_MESH:
                if st.rebooting or not st.online:
                    _add_violation(
                        ViolationCode.RESUME_BEFORE_READY,
                        node,
                        f"cannot resume mesh on {node!r} before wait_ready confirms node is online",
                    )
                else:
                    if up_st.rebooting:
                        st.eagain_wedged = True
                        eagain_nodes_seen.add(node)
                        _add_violation(
                            ViolationCode.PREMATURE_DOWNSTREAM_RESUME,
                            node,
                            (
                                f"resuming mesh on downstream peer {node!r} while upstream "
                                f"{upstream!r} is still rebooting triggers EAGAIN stall hazard"
                            ),
                            peer=upstream,
                        )
                    elif (
                        active_policy.require_target_resume_before_downstream
                        and up_st.pending_target_mesh_resume
                    ):
                        _add_violation(
                            ViolationCode.DOWNSTREAM_RESUME_BEFORE_TARGET_MESH,
                            node,
                            (
                                f"resuming mesh on downstream peer {node!r} before rebooted "
                                f"upstream target {upstream!r} resumes its mesh service"
                            ),
                            peer=upstream,
                        )
                    if not st.mesh_paused:
                        _record_redundant(node, f"mesh service on {node!r} is already running")
                    else:
                        st.mesh_paused = False
                        st.pending_target_mesh_resume = False

            elif action is StepAction.RESUME_HEALER:
                if st.rebooting or not st.online:
                    _add_violation(
                        ViolationCode.RESUME_BEFORE_READY,
                        node,
                        f"cannot resume healer timer on {node!r} while node is rebooting",
                    )
                else:
                    if up_st.rebooting:
                        st.eagain_wedged = True
                        eagain_nodes_seen.add(node)
                        _add_violation(
                            ViolationCode.PREMATURE_DOWNSTREAM_RESUME,
                            node,
                            (
                                f"resuming healer timer on downstream peer {node!r} while "
                                f"upstream {upstream!r} is still rebooting risks premature "
                                "mesh restart and EAGAIN stall"
                            ),
                            peer=upstream,
                        )
                    if st.mesh_paused:
                        _add_violation(
                            ViolationCode.HEALER_RESUME_ORDER_HAZARD,
                            node,
                            (
                                f"resuming healer timer on {node!r} while mesh service is still "
                                "paused triggers spurious recovery flap"
                            ),
                        )
                    if not st.healer_paused:
                        _record_redundant(node, f"healer timer on {node!r} is already running")
                    else:
                        st.healer_paused = False

            elif action is StepAction.RESTORE_TRAFFIC:
                if st.rebooting or not st.online:
                    _add_violation(
                        ViolationCode.RESUME_BEFORE_READY,
                        node,
                        f"cannot restore traffic to {node!r} while node is still rebooting",
                    )
                else:
                    if st.mesh_paused or st.healer_paused:
                        _add_violation(
                            ViolationCode.RESTORE_BEFORE_MESH_ACTIVE,
                            node,
                            (
                                f"restoring traffic to {node!r} before its mesh service and "
                                "healer timer are resumed"
                            ),
                        )
                    if down_st.mesh_paused or down_st.healer_paused:
                        _add_violation(
                            ViolationCode.RESTORE_BEFORE_MESH_ACTIVE,
                            node,
                            (
                                f"restoring traffic to {node!r} while downstream peer "
                                f"{downstream!r} is still paused"
                            ),
                            peer=downstream,
                        )
                    if active_policy.require_upstream_pause and (
                        up_st.mesh_paused or up_st.healer_paused
                    ):
                        _add_violation(
                            ViolationCode.RESTORE_BEFORE_MESH_ACTIVE,
                            node,
                            (
                                f"restoring traffic to {node!r} while upstream peer "
                                f"{upstream!r} is still paused"
                            ),
                            peer=upstream,
                        )
                    if not st.drained:
                        _record_redundant(node, f"node {node!r} traffic is not drained")
                    else:
                        st.drained = False

        # Evaluate graph continuity & capacity after applying this step.
        snapshot = simulate_failover(
            topology,
            offline_nodes=[n for n in topology.nodes if not states[n].online],
            paused_mesh_nodes=[n for n in topology.nodes if states[n].mesh_paused],
            drained_nodes=[n for n in topology.nodes if states[n].drained],
            wedged_nodes=[n for n in topology.nodes if states[n].eagain_wedged],
            demands=checked_demands,
            min_online_nodes=active_policy.min_online_nodes,
        )

        if not snapshot.is_partition_free:
            partition_steps.append(idx)
            effective_min_online = (
                max(active_policy.min_online_nodes, 2)
                if checked_demands
                else active_policy.min_online_nodes
            )
            if len(snapshot.online_nodes) < effective_min_online:
                part_msg = (
                    f"network partitioned after step {idx} ({action.value} {node!r}): "
                    f"only {len(snapshot.online_nodes)} online nodes "
                    f"(requires >= {effective_min_online})"
                )
            else:
                part_msg = (
                    f"network partitioned after step {idx} ({action.value} {node!r}): "
                    f"{len(snapshot.strongly_connected_components)} SCCs, "
                    f"{snapshot.disconnected_pairs_count} unreachable online pairs"
                )
            _add_violation(ViolationCode.PARTITION_DETECTED, node, part_msg)
            worst_diameter = None
        elif snapshot.max_shortest_path_hops is not None:
            if worst_diameter is not None and snapshot.max_shortest_path_hops > worst_diameter:
                worst_diameter = snapshot.max_shortest_path_hops
            if (
                active_policy.max_failover_hops is not None
                and snapshot.max_shortest_path_hops > active_policy.max_failover_hops
            ):
                _add_violation(
                    ViolationCode.ALTERNATE_PATH_HOP_LIMIT_EXCEEDED,
                    node,
                    (
                        f"online failover diameter {snapshot.max_shortest_path_hops} exceeds "
                        f"max_failover_hops={active_policy.max_failover_hops}"
                    ),
                )

        if snapshot.min_pair_bandwidth_gbps is not None:
            if min_bw_seen is None or snapshot.min_pair_bandwidth_gbps < min_bw_seen:
                min_bw_seen = snapshot.min_pair_bandwidth_gbps
            if snapshot.min_pair_bandwidth_gbps + 1e-9 < active_policy.min_failover_bandwidth_gbps:
                _add_violation(
                    ViolationCode.INSUFFICIENT_FAILOVER_BANDWIDTH,
                    node,
                    (
                        f"minimum pair failover bandwidth {snapshot.min_pair_bandwidth_gbps:.3f} "
                        f"Gbps is below policy floor "
                        f"{active_policy.min_failover_bandwidth_gbps:.3f} Gbps"
                    ),
                )

        for load in snapshot.overloaded_links:
            if load.src in node_set and load.dst in node_set:
                _add_violation(
                    ViolationCode.FLOW_CAPACITY_EXCEEDED,
                    load.src,
                    (
                        f"failover link {load.src!r}->{load.dst!r} overloaded: "
                        f"{load.load_gbps:.3f}/{load.capacity_gbps:.3f} Gbps "
                        f"({load.utilization * 100.0:.1f}%)"
                    ),
                    peer=load.dst,
                )
            elif load.src in node_set:
                _add_violation(
                    ViolationCode.FLOW_CAPACITY_EXCEEDED,
                    load.src,
                    (
                        f"shared underlay NIC egress on {load.src!r} ({load.dst}) overloaded: "
                        f"{load.load_gbps:.3f}/{load.capacity_gbps:.3f} Gbps "
                        f"({load.utilization * 100.0:.1f}%)"
                    ),
                    peer=load.dst,
                )
            else:
                _add_violation(
                    ViolationCode.FLOW_CAPACITY_EXCEEDED,
                    load.dst,
                    (
                        f"shared underlay NIC ingress on {load.dst!r} ({load.src}) overloaded: "
                        f"{load.load_gbps:.3f}/{load.capacity_gbps:.3f} Gbps "
                        f"({load.utilization * 100.0:.1f}%)"
                    ),
                    peer=load.src,
                )

        all_violations.extend(step_violations)
        all_warnings.extend(step_warnings)
        traces.append(
            StepTrace(
                step_index=idx,
                step=step,
                snapshot=snapshot,
                step_violations=tuple(step_violations),
                step_warnings=tuple(step_warnings),
            )
        )

    # Post-sequence cleanliness invariants (no leaked reboots or paused peers).
    if active_policy.require_clean_restore:
        for node in topology.nodes:
            st = states[node]
            if st.rebooting or not st.online:
                all_violations.append(
                    SafetyViolation(
                        step_index=None,
                        code=ViolationCode.UNCLOSED_REBOOT,
                        node=node,
                        peer=None,
                        message=f"maintenance ended with node {node!r} still offline/rebooting",
                    )
                )
            if st.mesh_paused:
                all_violations.append(
                    SafetyViolation(
                        step_index=None,
                        code=ViolationCode.LEAKED_PAUSED_MESH,
                        node=node,
                        peer=None,
                        message=f"maintenance ended with mesh service still paused on {node!r}",
                    )
                )
            if st.healer_paused:
                all_violations.append(
                    SafetyViolation(
                        step_index=None,
                        code=ViolationCode.LEAKED_PAUSED_HEALER,
                        node=node,
                        peer=None,
                        message=f"maintenance ended with healer timer still paused on {node!r}",
                    )
                )
            if st.drained:
                all_violations.append(
                    SafetyViolation(
                        step_index=None,
                        code=ViolationCode.LEAKED_DRAINED_STATE,
                        node=node,
                        peer=None,
                        message=f"maintenance ended with traffic still drained on {node!r}",
                    )
                )

    return MaintenanceValidationResult(
        topology_sha256=topology.sha256(),
        is_safe=len(all_violations) == 0,
        violations=tuple(all_violations),
        warnings=tuple(all_warnings),
        traces=tuple(traces),
        eagain_hazard_nodes=tuple(n for n in topology.nodes if n in eagain_nodes_seen),
        partition_step_indices=tuple(partition_steps),
        worst_case_diameter_hops=worst_diameter if traces else None,
        min_failover_bandwidth_gbps=min_bw_seen,
        final_online_nodes=tuple(n for n in topology.nodes if states[n].online),
        final_paused_mesh_nodes=tuple(n for n in topology.nodes if states[n].mesh_paused),
        final_paused_healer_nodes=tuple(n for n in topology.nodes if states[n].healer_paused),
        final_drained_nodes=tuple(n for n in topology.nodes if states[n].drained),
    )


def _pause_scope(
    topology: RingTopology,
    target: str,
    *,
    require_upstream_pause: bool,
) -> frozenset[str]:
    scope = {target, topology.downstream_of(target)}
    if require_upstream_pause:
        scope.add(topology.upstream_of(target))
    return frozenset(scope)


def _group_targets_into_waves(
    topology: RingTopology,
    targets: Sequence[str],
    policy: RebootSafetyPolicy,
) -> list[list[str]]:
    """Deterministically pack targets into conflict-free concurrent maintenance waves."""
    max_wave_reboots = min(
        policy.max_concurrent_reboots,
        max(1, len(topology.nodes) - policy.min_online_nodes),
    )
    if max_wave_reboots == 1:
        return [[t] for t in targets]

    remaining = list(targets)
    waves: list[list[str]] = []
    while remaining:
        wave: list[str] = []
        wave_scopes: set[str] = set()
        next_remaining: list[str] = []
        for cand in remaining:
            if len(wave) >= max_wave_reboots:
                next_remaining.append(cand)
                continue
            cand_scope = _pause_scope(
                topology,
                cand,
                require_upstream_pause=policy.require_upstream_pause,
            )
            adjacent_conflict = policy.forbid_adjacent_concurrent_reboots and any(
                topology.are_adjacent(cand, existing) for existing in wave
            )
            if not adjacent_conflict and wave_scopes.isdisjoint(cand_scope):
                wave.append(cand)
                wave_scopes.update(cand_scope)
            else:
                next_remaining.append(cand)
        waves.append(wave)
        remaining = next_remaining
    return waves


def _build_steps_for_waves(
    topology: RingTopology,
    waves: Sequence[Sequence[str]],
    policy: RebootSafetyPolicy,
) -> tuple[MaintenanceStep, ...]:
    steps: list[MaintenanceStep] = []
    for wave_idx, wave in enumerate(waves, start=1):
        tag = f"wave-{wave_idx}"
        downstreams = [topology.downstream_of(t) for t in wave]
        upstreams = [topology.upstream_of(t) for t in wave] if policy.require_upstream_pause else []

        # 1. Drain target traffic onto alternate paths.
        if policy.require_drain_before_reboot:
            for target in wave:
                steps.append(
                    MaintenanceStep(
                        action=StepAction.DRAIN_TRAFFIC,
                        node=target,
                        note=f"{tag}:drain-target",
                    )
                )

        # 2. Pause downstream peers (healer BEFORE mesh to prevent timer resurrection).
        for target, down in zip(wave, downstreams, strict=True):
            steps.append(
                MaintenanceStep(
                    action=StepAction.PAUSE_HEALER,
                    node=down,
                    note=f"{tag}:pause-downstream-of-{target}",
                )
            )
            steps.append(
                MaintenanceStep(
                    action=StepAction.PAUSE_MESH,
                    node=down,
                    note=f"{tag}:pause-downstream-of-{target}",
                )
            )

        # 3. Optional upstream pause (if policy demands symmetric peer quiescence).
        if upstreams:
            for target, up in zip(wave, upstreams, strict=True):
                steps.append(
                    MaintenanceStep(
                        action=StepAction.PAUSE_HEALER,
                        node=up,
                        note=f"{tag}:pause-upstream-of-{target}",
                    )
                )
                steps.append(
                    MaintenanceStep(
                        action=StepAction.PAUSE_MESH,
                        node=up,
                        note=f"{tag}:pause-upstream-of-{target}",
                    )
                )

        # 4. Pause target (healer BEFORE mesh).
        for target in wave:
            steps.append(
                MaintenanceStep(
                    action=StepAction.PAUSE_HEALER,
                    node=target,
                    note=f"{tag}:pause-target",
                )
            )
            steps.append(
                MaintenanceStep(
                    action=StepAction.PAUSE_MESH,
                    node=target,
                    note=f"{tag}:pause-target",
                )
            )

        # 5. Reboot targets and wait for readiness.
        for target in wave:
            steps.append(
                MaintenanceStep(
                    action=StepAction.REBOOT_NODE,
                    node=target,
                    note=f"{tag}:reboot-target",
                )
            )
        for target in wave:
            steps.append(
                MaintenanceStep(
                    action=StepAction.WAIT_READY,
                    node=target,
                    note=f"{tag}:wait-target-ready",
                )
            )

        # 6. Resume target mesh -> healer BEFORE resuming downstream peers.
        for target in wave:
            steps.append(
                MaintenanceStep(
                    action=StepAction.RESUME_MESH,
                    node=target,
                    note=f"{tag}:resume-target",
                )
            )
            steps.append(
                MaintenanceStep(
                    action=StepAction.RESUME_HEALER,
                    node=target,
                    note=f"{tag}:resume-target",
                )
            )

        # 7. Resume downstream mesh -> healer once target endpoint is live.
        for target, down in zip(wave, downstreams, strict=True):
            steps.append(
                MaintenanceStep(
                    action=StepAction.RESUME_MESH,
                    node=down,
                    note=f"{tag}:resume-downstream-of-{target}",
                )
            )
            steps.append(
                MaintenanceStep(
                    action=StepAction.RESUME_HEALER,
                    node=down,
                    note=f"{tag}:resume-downstream-of-{target}",
                )
            )

        # 8. Optional upstream resume.
        if upstreams:
            for target, up in zip(wave, upstreams, strict=True):
                steps.append(
                    MaintenanceStep(
                        action=StepAction.RESUME_MESH,
                        node=up,
                        note=f"{tag}:resume-upstream-of-{target}",
                    )
                )
                steps.append(
                    MaintenanceStep(
                        action=StepAction.RESUME_HEALER,
                        node=up,
                        note=f"{tag}:resume-upstream-of-{target}",
                    )
                )

        # 9. Restore drained target traffic back onto the ring.
        if policy.require_drain_before_reboot:
            for target in wave:
                steps.append(
                    MaintenanceStep(
                        action=StepAction.RESTORE_TRAFFIC,
                        node=target,
                        note=f"{tag}:restore-target",
                    )
                )

    return tuple(steps)


def plan_ring_maintenance(
    topology: RingTopology,
    target_nodes: Sequence[str],
    *,
    policy: RebootSafetyPolicy | None = None,
    demands: Sequence[FlowDemand] = (),
    allow_unsafe: bool = False,
) -> MaintenancePlan:
    """Synthesize, validate, and SHA-256-seal a ring maintenance plan.

    Fails closed by raising :class:`RingMaintenanceError` if any safety or
    partition-continuity invariant fails, unless ``allow_unsafe=True`` is
    explicitly passed for offline diagnostics.
    """
    if not isinstance(topology, RingTopology):
        raise RingValidationError(f"topology must be RingTopology, got {type(topology).__name__}")
    if isinstance(target_nodes, (str, bytes)):
        raise RingValidationError("target_nodes must be a sequence of node IDs, not str/bytes")
    active_policy = RebootSafetyPolicy() if policy is None else policy
    if not isinstance(active_policy, RebootSafetyPolicy):
        raise RingValidationError(
            f"policy must be RebootSafetyPolicy, got {type(active_policy).__name__}"
        )
    allow_unsafe_checked = _validate_bool(allow_unsafe, field="allow_unsafe")

    node_set = frozenset(topology.nodes)
    targets: list[str] = []
    seen_targets: set[str] = set()
    for raw in target_nodes:
        node = _validate_node_id(raw, field="target_nodes")
        if node not in node_set:
            raise RingValidationError(f"target_nodes references unknown ring node {node!r}")
        if node in seen_targets:
            raise RingValidationError(f"duplicate node {node!r} in target_nodes")
        seen_targets.add(node)
        targets.append(node)
    if not targets:
        raise RingValidationError("target_nodes must contain at least one ring node")

    waves = _group_targets_into_waves(topology, targets, active_policy)
    steps = _build_steps_for_waves(topology, waves, active_policy)
    validation = validate_maintenance_sequence(
        topology,
        steps,
        policy=active_policy,
        demands=demands,
    )

    topo_sha = topology.sha256()
    target_tuple = tuple(targets)
    hashable = {
        "policy": active_policy.canonical_dict(),
        "schema_version": RING_PLAN_SCHEMA_VERSION,
        "steps": [step.to_dict() for step in steps],
        "target_nodes": list(target_tuple),
        "topology_sha256": topo_sha,
    }
    plan_sha = _sha256_canonical(hashable)
    plan = MaintenancePlan(
        schema_version=RING_PLAN_SCHEMA_VERSION,
        topology_sha256=topo_sha,
        plan_sha256=plan_sha,
        target_nodes=target_tuple,
        policy=active_policy,
        steps=steps,
        validation=validation,
    )

    if not validation.is_safe and not allow_unsafe_checked:
        codes = sorted({v.code.value for v in validation.violations})
        raise RingMaintenanceError(
            f"planned maintenance failed safety verification ({len(validation.violations)} "
            f"violations: {', '.join(codes)})",
            plan=plan,
            validation=validation,
        )
    return plan


def verify_maintenance_plan_dict(
    payload: Mapping[str, Any],
    topology: RingTopology,
    *,
    required_policy: RebootSafetyPolicy | None = None,
    demands: Sequence[FlowDemand] = (),
) -> MaintenancePlan:
    """Strictly verify a serialized maintenance plan against ``topology``.

    Enforces ``required_policy`` (defaulting to the strict canonical
    :class:`RebootSafetyPolicy`) and NEVER trusts a weaker policy embedded
    inside the untrusted plan payload. Rejects schema drift, tampered SHA-256
    digests, mismatched topology hashes, forged summary claims, mismatched
    target lists, weakened embedded policies, or unsafe step sequences.
    """
    if not isinstance(payload, Mapping):
        raise RingValidationError(f"plan payload must be a mapping, got {type(payload).__name__}")
    if not isinstance(topology, RingTopology):
        raise RingValidationError(f"topology must be RingTopology, got {type(topology).__name__}")
    enforced_policy = RebootSafetyPolicy() if required_policy is None else required_policy
    if not isinstance(enforced_policy, RebootSafetyPolicy):
        raise RingValidationError(
            f"required_policy must be RebootSafetyPolicy, got {type(enforced_policy).__name__}"
        )

    required_keys = frozenset(
        {
            "plan_sha256",
            "policy",
            "schema_version",
            "steps",
            "target_nodes",
            "topology_sha256",
        }
    )
    allowed_keys = required_keys | frozenset({"summary"})
    keys = frozenset(payload.keys())
    missing = sorted(required_keys - keys)
    extra = sorted(keys - allowed_keys)
    if missing or extra:
        raise RingValidationError(f"plan key mismatch: missing={missing}, extra={extra}")

    schema_version = payload["schema_version"]
    if schema_version != RING_PLAN_SCHEMA_VERSION:
        raise RingValidationError(
            f"unsupported schema_version {schema_version!r}, expected {RING_PLAN_SCHEMA_VERSION!r}"
        )

    topo_sha = payload["topology_sha256"]
    if not isinstance(topo_sha, str) or not _SHA256_HEX_RE.match(topo_sha):
        raise RingValidationError("topology_sha256 must be a 64-char lowercase hex digest")
    actual_topo_sha = topology.sha256()
    if not hmac.compare_digest(topo_sha, actual_topo_sha):
        raise RingValidationError(
            f"topology_sha256 mismatch: plan={topo_sha}, topology={actual_topo_sha}"
        )

    plan_sha = payload["plan_sha256"]
    if not isinstance(plan_sha, str) or not _SHA256_HEX_RE.match(plan_sha):
        raise RingValidationError("plan_sha256 must be a 64-char lowercase hex digest")

    raw_targets = payload["target_nodes"]
    if not isinstance(raw_targets, list) or not raw_targets:
        raise RingValidationError("target_nodes must be a non-empty list")
    node_set = frozenset(topology.nodes)
    targets: list[str] = []
    seen_targets: set[str] = set()
    for item in raw_targets:
        node = _validate_node_id(item, field="target_nodes")
        if node not in node_set:
            raise RingValidationError(f"target_nodes references unknown node {node!r}")
        if node in seen_targets:
            raise RingValidationError(f"duplicate node {node!r} in target_nodes")
        seen_targets.add(node)
        targets.append(node)

    embedded_policy = RebootSafetyPolicy.from_dict(payload["policy"])

    raw_steps = payload["steps"]
    if not isinstance(raw_steps, list):
        raise RingValidationError("steps must be a list")
    if len(raw_steps) > MAX_STEPS_PER_PLAN:
        raise RingValidationError(f"steps exceeds limit of {MAX_STEPS_PER_PLAN}")
    steps = tuple(MaintenanceStep.from_dict(item) for item in raw_steps)

    hashable = {
        "policy": embedded_policy.canonical_dict(),
        "schema_version": schema_version,
        "steps": [step.to_dict() for step in steps],
        "target_nodes": targets,
        "topology_sha256": topo_sha,
    }
    expected_sha = _sha256_canonical(hashable)
    if not hmac.compare_digest(plan_sha, expected_sha):
        raise RingValidationError(
            f"plan_sha256 tamper detected: claimed={plan_sha}, expected={expected_sha}"
        )

    rebooted_nodes = {step.node for step in steps if step.action is StepAction.REBOOT_NODE}
    if rebooted_nodes != seen_targets:
        raise RingValidationError(
            f"plan target_nodes {sorted(seen_targets)} do not match rebooted nodes "
            f"{sorted(rebooted_nodes)}"
        )

    claimed_summary_canonical: str | None = None
    claimed_summary_dict: dict[str, Any] | None = None
    if "summary" in payload:
        claimed_summary = payload["summary"]
        if not isinstance(claimed_summary, Mapping):
            raise RingValidationError("summary must be a mapping when present")
        claimed_summary_dict = dict(claimed_summary)
        try:
            claimed_summary_canonical = _canonical_json(claimed_summary_dict)
        except (TypeError, ValueError) as exc:
            raise RingValidationError(f"summary is not strictly JSON-serializable: {exc}") from exc

    weakening_reasons = embedded_policy.weakening_reasons(enforced_policy)
    policy_violations = tuple(
        SafetyViolation(
            step_index=None,
            code=ViolationCode.POLICY_WEAKER_THAN_REQUIRED,
            node=targets[0],
            peer=None,
            message=f"plan embedded policy is weaker than required policy: {reason}",
        )
        for reason in weakening_reasons
    )

    # Replay under the join of caller-required policy and plan-embedded policy so neither
    # a weakened embedded policy nor an unfulfilled stricter embedded claim can pass.
    effective_policy = enforced_policy.strictest_with(embedded_policy)
    replay = validate_maintenance_sequence(
        topology,
        steps,
        policy=effective_policy,
        demands=demands,
    )
    if policy_violations:
        validation = MaintenanceValidationResult(
            topology_sha256=replay.topology_sha256,
            is_safe=False,
            violations=policy_violations + replay.violations,
            warnings=replay.warnings,
            traces=replay.traces,
            eagain_hazard_nodes=replay.eagain_hazard_nodes,
            partition_step_indices=replay.partition_step_indices,
            worst_case_diameter_hops=replay.worst_case_diameter_hops,
            min_failover_bandwidth_gbps=replay.min_failover_bandwidth_gbps,
            final_online_nodes=replay.final_online_nodes,
            final_paused_mesh_nodes=replay.final_paused_mesh_nodes,
            final_paused_healer_nodes=replay.final_paused_healer_nodes,
            final_drained_nodes=replay.final_drained_nodes,
        )
    else:
        validation = replay

    plan = MaintenancePlan(
        schema_version=schema_version,
        topology_sha256=topo_sha,
        plan_sha256=plan_sha,
        target_nodes=tuple(targets),
        policy=embedded_policy,
        steps=steps,
        validation=validation,
    )
    if not validation.is_safe:
        codes = sorted({v.code.value for v in validation.violations})
        raise RingMaintenanceError(
            f"verified plan digest but failed safety replay ({', '.join(codes)})",
            plan=plan,
            validation=validation,
        )

    if claimed_summary_canonical is not None:
        expected_summary = validation.summary_dict()
        if not hmac.compare_digest(claimed_summary_canonical, _canonical_json(expected_summary)):
            raise RingValidationError(
                f"plan summary mismatch: claimed={claimed_summary_dict}, "
                f"recomputed={expected_summary}"
            )
    return plan


def parse_maintenance_plan_json(
    raw_json: str,
    topology: RingTopology,
    *,
    required_policy: RebootSafetyPolicy | None = None,
    demands: Sequence[FlowDemand] = (),
) -> MaintenancePlan:
    """Strictly parse RFC-8259 JSON and verify a maintenance plan against ``topology``."""
    parsed = _loads_strict_json(raw_json)
    if not isinstance(parsed, Mapping):
        raise RingValidationError("maintenance plan JSON root must be an object")
    return verify_maintenance_plan_dict(
        parsed,
        topology,
        required_policy=required_policy,
        demands=demands,
    )


__all__ = [
    "MAX_RING_NODES",
    "MAX_STEPS_PER_PLAN",
    "MIN_RING_NODES",
    "RING_PLAN_SCHEMA_VERSION",
    "AlternateLink",
    "FailoverSnapshot",
    "FlowDemand",
    "FlowRoutingOutcome",
    "LinkLoad",
    "MaintenancePlan",
    "MaintenanceStep",
    "MaintenanceValidationResult",
    "RebootSafetyPolicy",
    "ReroutedPath",
    "RingGuardError",
    "RingMaintenanceError",
    "RingTopology",
    "RingValidationError",
    "SafetyViolation",
    "StepAction",
    "StepTrace",
    "ViolationCode",
    "parse_maintenance_plan_json",
    "plan_ring_maintenance",
    "simulate_failover",
    "validate_maintenance_sequence",
    "verify_maintenance_plan_dict",
]
