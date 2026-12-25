# SPDX-License-Identifier: Apache-2.0
"""Unit and adversarial tests for ``fabric.ring_guard``."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import fabric
from fabric.ring_guard import (
    MAX_RING_NODES,
    RING_PLAN_SCHEMA_VERSION,
    AlternateLink,
    FlowDemand,
    MaintenanceStep,
    RebootSafetyPolicy,
    RingMaintenanceError,
    RingTopology,
    RingValidationError,
    StepAction,
    ViolationCode,
    parse_maintenance_plan_json,
    plan_ring_maintenance,
    simulate_failover,
    validate_maintenance_sequence,
    verify_maintenance_plan_dict,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RING_GUARD_PATH = REPO_ROOT / "fabric" / "ring_guard.py"
NODES_8 = tuple(f"node-0{i}" for i in range(1, 9))
NODES_4 = ("node-01", "node-02", "node-03", "node-04")
NODES_3 = ("node-01", "node-02", "node-03")


def _ring8_with_underlay(
    *,
    underlay_bw: float = 1.0,
    shared_risk_group: str | None = None,
    node_reboot_srg_impacts: dict[str, tuple[str, ...]] | None = None,
) -> RingTopology:
    return RingTopology.with_shared_underlay(
        NODES_8,
        ring_link_bandwidth_gbps=10.0,
        underlay_bandwidth_gbps=underlay_bw,
        shared_risk_group=shared_risk_group,
        node_reboot_srg_impacts=node_reboot_srg_impacts,
    )


def _rehash_plan_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute plan_sha256 for adversarial forged-digest test cases."""
    hashable = {
        "policy": payload["policy"],
        "schema_version": payload["schema_version"],
        "steps": payload["steps"],
        "target_nodes": payload["target_nodes"],
        "topology_sha256": payload["topology_sha256"],
    }
    raw = json.dumps(hashable, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    payload["plan_sha256"] = hashlib.sha256(raw).hexdigest()
    return payload


# ---------------------------------------------------------------------------
# 1. Topology validation, adjacency semantics, and canonical SHA-256
# ---------------------------------------------------------------------------


def test_ring_topology_neighbors_and_wraparound() -> None:
    topo = _ring8_with_underlay()
    assert topo.downstream_of("node-01") == "node-02"
    assert topo.downstream_of("node-08") == "node-01"
    assert topo.upstream_of("node-01") == "node-08"
    assert topo.upstream_of("node-05") == "node-04"
    assert topo.are_adjacent("node-08", "node-01") is True
    assert topo.are_adjacent("node-01", "node-08") is True
    assert topo.are_adjacent("node-01", "node-03") is False
    assert len(topo.ring_edges()) == 8
    assert ("node-08", "node-01") in topo.ring_edges()
    # Public package exports stay wired.
    assert fabric.RingTopology is RingTopology
    assert fabric.plan_ring_maintenance is plan_ring_maintenance


def test_ring_topology_rejects_invalid_and_unsafe_inputs() -> None:
    # Too few / too many nodes or duplicates.
    with pytest.raises(RingValidationError):
        RingTopology(nodes=("node-01", "node-02"))
    with pytest.raises(RingValidationError):
        RingTopology(nodes=tuple(f"node-{i:03d}" for i in range(MAX_RING_NODES + 1)))
    with pytest.raises(RingValidationError):
        RingTopology(nodes=("node-01", "node-02", "node-01"))
    with pytest.raises(RingValidationError):
        RingTopology(nodes="abc")  # type: ignore[arg-type]

    # Strict node IDs reject IPs, domains, paths, uppercase, control chars.
    for bad_node in (
        "",
        "Node-01",
        "192.0.2.1",
        "node.example",
        "../node-01",
        "node 01",
        "node-01\n",
        "1node",
    ):
        with pytest.raises(RingValidationError):
            RingTopology(nodes=(bad_node, "node-02", "node-03"))

    # Bad bandwidth / latency / bool-as-number.
    for bad_bw in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(RingValidationError):
            RingTopology(nodes=NODES_3, ring_link_bandwidth_gbps=bad_bw)
    for bad_lat in (-0.1, float("nan"), float("inf"), False):
        with pytest.raises(RingValidationError):
            RingTopology(nodes=NODES_3, ring_link_latency_ms=bad_lat)

    # Self-loops and unknown alternate endpoints.
    with pytest.raises(RingValidationError):
        AlternateLink(src="node-01", dst="node-01")
    with pytest.raises(RingValidationError):
        RingTopology.create(NODES_3, alternate_links=[AlternateLink("node-01", "node-09")])
    with pytest.raises(RingValidationError):
        RingTopology.with_shared_underlay(NODES_3, underlay_nodes=["node-01", "node-01"])
    with pytest.raises(RingValidationError):
        RingTopology.with_bypass_chords(NODES_3, stride=3)


def test_topology_sha256_is_order_canonical_and_change_sensitive() -> None:
    link_a = AlternateLink("node-01", "node-03", bandwidth_gbps=1, latency_ms=-0.0)
    link_b = AlternateLink("node-02", "node-04", bandwidth_gbps=1.0, latency_ms=0.0)

    t1 = RingTopology.create(
        NODES_4,
        alternate_links=[link_a, link_b],
        node_reboot_srg_impacts={"node-02": ("srg-b", "srg-a"), "node-01": ("srg-c",)},
    )
    t2 = RingTopology.create(
        NODES_4,
        alternate_links=[link_b, link_a],
        node_reboot_srg_impacts={"node-01": ("srg-c",), "node-02": ("srg-a", "srg-b")},
    )
    assert t1.sha256() == t2.sha256()

    # Positive controls: semantic changes MUST change the digest.
    t_reversed = RingTopology.create(tuple(reversed(NODES_4)), alternate_links=[link_a, link_b])
    t_link_down = RingTopology.create(
        NODES_4,
        alternate_links=[
            AlternateLink("node-01", "node-03", bandwidth_gbps=1.0, latency_ms=0.0, up=False),
            link_b,
        ],
        node_reboot_srg_impacts={"node-01": ("srg-c",), "node-02": ("srg-a", "srg-b")},
    )
    assert t_reversed.sha256() != t1.sha256()
    assert t_link_down.sha256() != t1.sha256()


# ---------------------------------------------------------------------------
# 2. Safe rolling maintenance plans & wrap-around correctness
# ---------------------------------------------------------------------------


def test_safe_single_node_and_full_8node_rolling_plan() -> None:
    topo = _ring8_with_underlay(underlay_bw=1.0)
    single = plan_ring_maintenance(topo, ["node-03"])

    assert single.is_safe is True
    assert single.verify_digest(topo) is True
    assert len(single.steps) == 12
    assert single.validation.violations == ()
    assert single.validation.warnings == ()
    assert single.validation.eagain_hazard_nodes == ()
    assert single.validation.partition_step_indices == ()
    assert single.validation.final_online_nodes == NODES_8
    assert single.validation.final_paused_mesh_nodes == ()
    assert single.validation.final_paused_healer_nodes == ()
    assert single.validation.final_drained_nodes == ()

    # Verify exact pause/reboot/resume ordering for node-03 + downstream node-04.
    pairs = [(s.action, s.node) for s in single.steps]
    assert pairs == [
        (StepAction.DRAIN_TRAFFIC, "node-03"),
        (StepAction.PAUSE_HEALER, "node-04"),
        (StepAction.PAUSE_MESH, "node-04"),
        (StepAction.PAUSE_HEALER, "node-03"),
        (StepAction.PAUSE_MESH, "node-03"),
        (StepAction.REBOOT_NODE, "node-03"),
        (StepAction.WAIT_READY, "node-03"),
        (StepAction.RESUME_MESH, "node-03"),
        (StepAction.RESUME_HEALER, "node-03"),
        (StepAction.RESUME_MESH, "node-04"),
        (StepAction.RESUME_HEALER, "node-04"),
        (StepAction.RESTORE_TRAFFIC, "node-03"),
    ]

    # Full 8-node rolling maintenance including wrap-around node-08 -> node-01.
    full = plan_ring_maintenance(topo, NODES_8)
    assert full.is_safe is True
    assert len(full.steps) == 8 * 12
    assert full.validation.partition_step_indices == ()
    assert full.validation.worst_case_diameter_hops == 1
    assert full.validation.min_failover_bandwidth_gbps == pytest.approx(1.0)

    # At the node-08 reboot step, verify node-01 (wrap-around downstream) was paused.
    reboot_n8_trace = next(
        tr
        for tr in full.validation.traces
        if tr.step.action is StepAction.REBOOT_NODE and tr.step.node == "node-08"
    )
    assert reboot_n8_trace.snapshot.offline_nodes == ("node-08",)
    assert "node-01" in reboot_n8_trace.snapshot.paused_mesh_nodes
    assert reboot_n8_trace.snapshot.is_partition_free is True
    # Confirm bypass continuity node-07 -> node-01 is reported.
    bypass = [
        r
        for r in reboot_n8_trace.snapshot.rerouted_paths
        if r.reason == "offline_node_bypass" and r.src == "node-07" and r.dst == "node-01"
    ]
    assert len(bypass) == 1
    assert bypass[0].path == ("node-07", "node-01")
    assert bypass[0].bottleneck_bandwidth_gbps == pytest.approx(1.0)


def test_require_upstream_pause_policy_enforced_and_planned() -> None:
    topo = RingTopology.with_shared_underlay(NODES_3, underlay_bandwidth_gbps=1.0)
    policy = RebootSafetyPolicy(require_upstream_pause=True)
    plan = plan_ring_maintenance(topo, ["node-01"], policy=policy)
    assert plan.is_safe is True
    assert len(plan.steps) == 16  # target + downstream + upstream pause/resume

    # Sequence without upstream pause must fail under require_upstream_pause=True.
    standard_plan = plan_ring_maintenance(topo, ["node-01"])
    res = validate_maintenance_sequence(topo, standard_plan.steps, policy=policy)
    assert res.is_safe is False
    codes = {v.code for v in res.violations}
    assert ViolationCode.UPSTREAM_UNPAUSED_HAZARD in codes


# ---------------------------------------------------------------------------
# 3. Adversarial peer-pause ordering & EAGAIN stall hazard detection
# ---------------------------------------------------------------------------


def test_adversarial_unpaused_downstream_triggers_eagain_hazard() -> None:
    topo = _ring8_with_underlay()
    # Reboot node-03 without pausing downstream node-04 at all.
    steps = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-03"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-03"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-03"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-03"),
        MaintenanceStep(StepAction.WAIT_READY, "node-03"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-03"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-03"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-03"),
    ]
    res = validate_maintenance_sequence(topo, steps)
    assert res.is_safe is False
    assert res.eagain_hazard_nodes == ("node-04",)
    eagain_vs = [
        v for v in res.violations if v.code is ViolationCode.DOWNSTREAM_EAGAIN_STALL_HAZARD
    ]
    assert len(eagain_vs) == 1
    assert eagain_vs[0].node == "node-03"
    assert eagain_vs[0].peer == "node-04"
    # Verify node-04 is marked EAGAIN-wedged in the reboot snapshot.
    assert res.traces[3].snapshot.eagain_wedged_nodes == ("node-04",)


def test_adversarial_paused_wrong_peer_upstream_instead_of_downstream() -> None:
    topo = _ring8_with_underlay()
    # Human mistake: paused upstream node-02 instead of downstream node-04!
    steps = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-03"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-03"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-03"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-03"),
        MaintenanceStep(StepAction.WAIT_READY, "node-03"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-03"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-03"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-03"),
    ]
    res = validate_maintenance_sequence(topo, steps)
    assert res.is_safe is False
    assert res.eagain_hazard_nodes == ("node-04",)
    assert any(
        v.code is ViolationCode.DOWNSTREAM_EAGAIN_STALL_HAZARD and v.peer == "node-04"
        for v in res.violations
    )


def test_adversarial_wraparound_eagain_node08_to_node01() -> None:
    topo = _ring8_with_underlay()
    steps = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-08"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-08"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-08"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-08"),
        MaintenanceStep(StepAction.WAIT_READY, "node-08"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-08"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-08"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-08"),
    ]
    res = validate_maintenance_sequence(topo, steps)
    assert res.is_safe is False
    assert res.eagain_hazard_nodes == ("node-01",)
    assert any(
        v.code is ViolationCode.DOWNSTREAM_EAGAIN_STALL_HAZARD
        and v.node == "node-08"
        and v.peer == "node-01"
        for v in res.violations
    )


def test_adversarial_healer_resurrection_and_resume_order_races() -> None:
    topo = _ring8_with_underlay()
    # Downstream mesh paused BEFORE downstream healer, and downstream healer resumed BEFORE mesh.
    steps = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-03"),  # BUG: healer still armed!
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-03"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-02"),
        MaintenanceStep(StepAction.WAIT_READY, "node-02"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-03"),  # BUG: mesh still paused!
        MaintenanceStep(StepAction.RESUME_MESH, "node-03"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-02"),
    ]
    res = validate_maintenance_sequence(topo, steps)
    assert res.is_safe is False
    codes = {v.code for v in res.violations}
    assert ViolationCode.HEALER_PAUSE_ORDER_HAZARD in codes
    assert ViolationCode.HEALER_RESUME_ORDER_HAZARD in codes


def test_adversarial_downstream_healer_left_armed_causes_eagain() -> None:
    topo = _ring8_with_underlay()
    # Downstream mesh paused, but downstream healer NEVER paused -> healer can resurrect mesh!
    steps = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-03"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-02"),
        MaintenanceStep(StepAction.WAIT_READY, "node-02"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-03"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-02"),
    ]
    res = validate_maintenance_sequence(topo, steps)
    assert res.is_safe is False
    codes = {v.code for v in res.violations}
    assert ViolationCode.HEALER_PAUSE_ORDER_HAZARD in codes
    assert ViolationCode.DOWNSTREAM_EAGAIN_STALL_HAZARD in codes
    assert res.eagain_hazard_nodes == ("node-03",)


def test_adversarial_premature_downstream_resume_during_and_after_reboot() -> None:
    topo = _ring8_with_underlay()

    # Case A: Resume downstream mesh WHILE target is still rebooting.
    steps_during = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-01"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-01"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-01"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-01"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),  # BUG: node-01 still rebooting!
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),  # BUG: node-01 still rebooting!
        MaintenanceStep(StepAction.WAIT_READY, "node-01"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-01"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-01"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-01"),
    ]
    res_during = validate_maintenance_sequence(topo, steps_during)
    assert res_during.is_safe is False
    assert res_during.eagain_hazard_nodes == ("node-02",)
    premature = [
        v for v in res_during.violations if v.code is ViolationCode.PREMATURE_DOWNSTREAM_RESUME
    ]
    assert len(premature) == 2

    # Case B: WAIT_READY ran, but downstream mesh resumed BEFORE target mesh resumed.
    steps_before_target = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-01"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-01"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-01"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-01"),
        MaintenanceStep(StepAction.WAIT_READY, "node-01"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),  # BUG: node-01 mesh still paused!
        MaintenanceStep(StepAction.RESUME_MESH, "node-01"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-01"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-01"),
    ]
    res_before_target = validate_maintenance_sequence(topo, steps_before_target)
    assert res_before_target.is_safe is False
    assert any(
        v.code is ViolationCode.DOWNSTREAM_RESUME_BEFORE_TARGET_MESH
        and v.node == "node-02"
        and v.peer == "node-01"
        for v in res_before_target.violations
    )


def test_adversarial_state_machine_and_leaked_cleanup_violations() -> None:
    topo = _ring8_with_underlay()
    steps = [
        MaintenanceStep(StepAction.REBOOT_NODE, "node-01"),  # undrained, unpaused target+peer
        MaintenanceStep(StepAction.REBOOT_NODE, "node-01"),  # already rebooting
        MaintenanceStep(StepAction.PAUSE_MESH, "node-01"),  # action on offline node
        MaintenanceStep(StepAction.RESUME_MESH, "node-01"),  # resume before ready
        MaintenanceStep(StepAction.WAIT_READY, "node-05"),  # not rebooting
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-06"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-06"),
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-07"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-09"),  # unknown node
    ]
    res = validate_maintenance_sequence(topo, steps)
    assert res.is_safe is False
    codes = {v.code for v in res.violations}
    assert {
        ViolationCode.TARGET_NOT_DRAINED,
        ViolationCode.TARGET_HEALER_UNPAUSED,
        ViolationCode.TARGET_MESH_UNPAUSED,
        ViolationCode.DOWNSTREAM_EAGAIN_STALL_HAZARD,
        ViolationCode.ALREADY_REBOOTING,
        ViolationCode.ACTION_ON_OFFLINE_NODE,
        ViolationCode.RESUME_BEFORE_READY,
        ViolationCode.NOT_REBOOTING,
        ViolationCode.UNKNOWN_NODE,
        ViolationCode.UNCLOSED_REBOOT,
        ViolationCode.LEAKED_PAUSED_MESH,
        ViolationCode.LEAKED_PAUSED_HEALER,
        ViolationCode.LEAKED_DRAINED_STATE,
    }.issubset(codes)


def test_redundant_actions_warning_vs_strict_violation() -> None:
    topo = _ring8_with_underlay()
    base_plan = plan_ring_maintenance(topo, ["node-01"])
    # Duplicate the first PAUSE_HEALER step.
    dup_steps = [base_plan.steps[0], base_plan.steps[1], base_plan.steps[1], *base_plan.steps[2:]]

    relaxed = validate_maintenance_sequence(topo, dup_steps)
    assert relaxed.is_safe is True
    assert len(relaxed.warnings) == 1

    strict = validate_maintenance_sequence(
        topo, dup_steps, policy=RebootSafetyPolicy(strict_redundant_actions=True)
    )
    assert strict.is_safe is False
    assert any(v.code is ViolationCode.REDUNDANT_STATE_TRANSITION for v in strict.violations)


# ---------------------------------------------------------------------------
# 4. Partition-free failover simulation, SRLG traps, chords, & capacity
# ---------------------------------------------------------------------------


def test_bare_ring_without_alternate_paths_fails_closed_with_partition() -> None:
    bare = RingTopology(nodes=NODES_8)
    with pytest.raises(RingMaintenanceError) as exc_info:
        plan_ring_maintenance(bare, ["node-04"])
    assert exc_info.value.plan is not None
    assert exc_info.value.validation is not None
    assert exc_info.value.plan.is_safe is False
    assert any(
        v.code is ViolationCode.PARTITION_DETECTED for v in exc_info.value.validation.violations
    )

    # Diagnostic opt-in allow_unsafe=True returns full partition trace.
    diag = plan_ring_maintenance(bare, ["node-04"], allow_unsafe=True)
    assert diag.is_safe is False
    assert len(diag.validation.partition_step_indices) > 0
    assert diag.verify_digest(bare) is True


def test_counter_ring_unidirectional_partitions_paused_downstream_vs_bidirectional() -> None:
    # Subtle topological trap: when node-02 reboots and node-03 pauses its forward
    # ring mesh, a strictly unidirectional counter-ring gives node-03 only incoming
    # node-04->node-03 (its outgoing counter-ring edge node-03->node-02 hits the
    # offline node!), partitioning node-03 outbound!
    uni_counter = RingTopology.with_counter_ring(NODES_8, bidirectional=False)
    with pytest.raises(RingMaintenanceError) as exc_info:
        plan_ring_maintenance(uni_counter, ["node-02"])
    val = exc_info.value.validation
    assert val is not None
    assert any(v.code is ViolationCode.PARTITION_DETECTED for v in val.violations)

    # Inspect the exact reboot step snapshot: node-03 is a singleton SCC!
    reboot_tr = next(
        tr
        for tr in val.traces
        if tr.step.action is StepAction.REBOOT_NODE and tr.step.node == "node-02"
    )
    assert reboot_tr.snapshot.is_partition_free is False
    assert ("node-03",) in reboot_tr.snapshot.strongly_connected_components

    # Positive control: bidirectional counter-ring stays 100% partition-free!
    bi_counter = RingTopology.with_counter_ring(NODES_8, bidirectional=True)
    safe_plan = plan_ring_maintenance(bi_counter, NODES_8)
    assert safe_plan.is_safe is True
    assert safe_plan.validation.partition_step_indices == ()
    assert safe_plan.validation.min_failover_bandwidth_gbps == pytest.approx(10.0)


def test_bidirectional_stride2_bypass_chords_survive_full_rolling_maintenance() -> None:
    topo = RingTopology.with_bypass_chords(NODES_8, stride=2, bidirectional=True)
    plan = plan_ring_maintenance(topo, NODES_8)
    assert plan.is_safe is True
    assert plan.validation.partition_step_indices == ()
    assert plan.validation.min_failover_bandwidth_gbps == pytest.approx(2.5)


def test_partial_underlay_isolates_uncovered_downstream_node() -> None:
    # node-08 is excluded from the underlay fabric.
    topo = RingTopology.with_shared_underlay(NODES_8, underlay_nodes=NODES_8[:-1])

    # Rebooting node-03 (downstream node-04 is on underlay) keeps node-08 connected via ring!
    plan_n3 = plan_ring_maintenance(topo, ["node-03"])
    assert plan_n3.is_safe is True

    # Rebooting node-07 pauses downstream node-08 (no underlay!) -> PARTITION!
    with pytest.raises(RingMaintenanceError) as exc_n7:
        plan_ring_maintenance(topo, ["node-07"])
    assert exc_n7.value.validation is not None
    assert any(
        v.code is ViolationCode.PARTITION_DETECTED for v in exc_n7.value.validation.violations
    )

    # Rebooting node-01 breaks node-08->node-01 outgoing ring edge (no underlay!) -> PARTITION!
    with pytest.raises(RingMaintenanceError) as exc_n1:
        plan_ring_maintenance(topo, ["node-01"])
    assert exc_n1.value.validation is not None
    assert any(
        v.code is ViolationCode.PARTITION_DETECTED for v in exc_n1.value.validation.violations
    )


def test_srg_fate_sharing_power_share_loss_detects_hidden_partition() -> None:
    # Simulate node-01 feeding a shared external hub (hub-bus-01) for node-02's underlay links
    # WITHOUT power-share retention across soft reset.
    links = [
        AlternateLink(
            src=NODES_8[i],
            dst=NODES_8[j],
            bandwidth_gbps=1.0,
            bidirectional=True,
            shared_risk_group="hub-bus-01" if ("node-02" in (NODES_8[i], NODES_8[j])) else None,
        )
        for i in range(len(NODES_8))
        for j in range(i + 1, len(NODES_8))
    ]
    topo_no_retention = RingTopology.create(
        NODES_8,
        alternate_links=links,
        node_reboot_srg_impacts={"node-01": ("hub-bus-01",)},
    )
    with pytest.raises(RingMaintenanceError) as exc_info:
        plan_ring_maintenance(topo_no_retention, ["node-01"])
    val = exc_info.value.validation
    assert val is not None
    reboot_tr = next(
        tr
        for tr in val.traces
        if tr.step.action is StepAction.REBOOT_NODE and tr.step.node == "node-01"
    )
    assert reboot_tr.snapshot.tripped_srgs == ("hub-bus-01",)
    assert reboot_tr.snapshot.is_partition_free is False
    assert ("node-02",) in reboot_tr.snapshot.strongly_connected_components

    # Positive control: with power-share retained (no SRG impact on soft reset), plan passes!
    topo_retained = RingTopology.create(NODES_8, alternate_links=links)
    safe = plan_ring_maintenance(topo_retained, ["node-01"])
    assert safe.is_safe is True


def test_failover_bandwidth_hop_bounds_and_flow_capacity_checks() -> None:
    # Bandwidth floor check.
    topo_1g = _ring8_with_underlay(underlay_bw=1.0)
    with pytest.raises(RingMaintenanceError) as exc_bw:
        plan_ring_maintenance(
            topo_1g,
            ["node-02"],
            policy=RebootSafetyPolicy(min_failover_bandwidth_gbps=2.5),
        )
    assert exc_bw.value.validation is not None
    assert any(
        v.code is ViolationCode.INSUFFICIENT_FAILOVER_BANDWIDTH
        for v in exc_bw.value.validation.violations
    )

    topo_2g5 = _ring8_with_underlay(underlay_bw=2.5)
    assert (
        plan_ring_maintenance(
            topo_2g5,
            ["node-02"],
            policy=RebootSafetyPolicy(min_failover_bandwidth_gbps=2.5),
        ).is_safe
        is True
    )

    # Hop-limit check: bidirectional counter-ring has diameter > 1 during reboot.
    bi_counter = RingTopology.with_counter_ring(NODES_8, bidirectional=True)
    with pytest.raises(RingMaintenanceError) as exc_hops:
        plan_ring_maintenance(
            bi_counter,
            ["node-02"],
            policy=RebootSafetyPolicy(max_failover_hops=1),
        )
    assert exc_hops.value.validation is not None
    assert any(
        v.code is ViolationCode.ALTERNATE_PATH_HOP_LIMIT_EXCEEDED
        for v in exc_hops.value.validation.violations
    )

    # KV flow demand capacity check: two flows converging on 1.0 Gbps edge node-03->node-04.
    overloaded_demands = [
        FlowDemand(src="node-03", dst="node-04", demand_gbps=0.7, label="kv_stream_a"),
        FlowDemand(src="node-03", dst="node-04", demand_gbps=0.6, label="kv_stream_b"),
        # Endpoint-terminated flow on rebooting node-02 is suspended (active=False), not overloaded.
        FlowDemand(src="node-02", dst="node-05", demand_gbps=5.0, label="drained_target_flow"),
    ]
    with pytest.raises(RingMaintenanceError) as exc_cap:
        plan_ring_maintenance(topo_1g, ["node-02"], demands=overloaded_demands)
    assert exc_cap.value.validation is not None
    assert any(
        v.code is ViolationCode.FLOW_CAPACITY_EXCEEDED
        and v.node == "node-03"
        and v.peer == "node-04"
        for v in exc_cap.value.validation.violations
    )

    # Fits within 2.5 Gbps underlay!
    safe_flows = plan_ring_maintenance(topo_2g5, ["node-02"], demands=overloaded_demands)
    assert safe_flows.is_safe is True
    reboot_tr = next(
        tr
        for tr in safe_flows.validation.traces
        if tr.step.action is StepAction.REBOOT_NODE and tr.step.node == "node-02"
    )
    by_label = {f.label: f for f in reboot_tr.snapshot.flow_outcomes}
    assert by_label["kv_stream_a"].reachable is True and by_label["kv_stream_a"].active is True
    assert by_label["drained_target_flow"].active is False


def test_concurrent_non_adjacent_wave_planning_and_adjacent_reboot_rejection() -> None:
    topo = _ring8_with_underlay()
    wave_policy = RebootSafetyPolicy(max_concurrent_reboots=2)

    # Full 8-node plan packs into non-adjacent waves safely.
    wave_plan = plan_ring_maintenance(topo, NODES_8, policy=wave_policy)
    assert wave_plan.is_safe is True
    assert wave_plan.validation.eagain_hazard_nodes == ()
    assert wave_plan.validation.partition_step_indices == ()
    # Confirm wave-1 reboots two non-adjacent targets concurrently.
    wave1_reboots = [
        s.node
        for s in wave_plan.steps
        if s.action is StepAction.REBOOT_NODE and s.note.startswith("wave-1:")
    ]
    assert len(wave1_reboots) == 2
    assert topo.are_adjacent(wave1_reboots[0], wave1_reboots[1]) is False

    # Adjacent targets requested together must automatically serialize into 2 waves!
    adj_plan = plan_ring_maintenance(topo, ["node-01", "node-02"], policy=wave_policy)
    assert adj_plan.is_safe is True
    adj_notes = [s.note for s in adj_plan.steps if s.action is StepAction.REBOOT_NODE]
    assert adj_notes[0].startswith("wave-1:") and adj_notes[1].startswith("wave-2:")

    # Adversarial hand-crafted simultaneous adjacent reboot -> ADJACENT_REBOOT_HAZARD!
    bad_adj_steps = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-01"),
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-02"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-03"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-03"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-01"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-01"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-01"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-02"),  # Adjacent simultaneous reboot!
        MaintenanceStep(StepAction.WAIT_READY, "node-01"),
        MaintenanceStep(StepAction.WAIT_READY, "node-02"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-01"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-01"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-03"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-03"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-01"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-02"),
    ]
    res = validate_maintenance_sequence(topo, bad_adj_steps, policy=wave_policy)
    assert res.is_safe is False
    assert any(v.code is ViolationCode.ADJACENT_REBOOT_HAZARD for v in res.violations)


def test_direct_simulate_failover_failed_links_and_single_survivor() -> None:
    topo = RingTopology.with_shared_underlay(NODES_3, underlay_bandwidth_gbps=1.0)
    # Two nodes offline leaves 1 online survivor -> trivially connected, diameter 0, min_bw None.
    snap1 = simulate_failover(topo, offline_nodes=("node-01", "node-02"))
    assert snap1.is_partition_free is True
    assert snap1.online_nodes == ("node-03",)
    assert snap1.max_shortest_path_hops == 0
    assert snap1.min_pair_bandwidth_gbps is None

    # Explicit directed link cuts isolating node-01 outbound.
    snap_cut = simulate_failover(
        topo,
        failed_links=[("node-01", "node-02"), ("node-01", "node-03")],
    )
    assert snap_cut.is_partition_free is False
    assert snap_cut.disconnected_pairs_count == 2
    assert ("node-01", "node-02") in snap_cut.unreachable_pairs_sample


# ---------------------------------------------------------------------------
# 5. Deterministic SHA-256 maintenance plans & tamper resistance
# ---------------------------------------------------------------------------


def test_plan_sha256_deterministic_across_hash_seeds() -> None:
    script = (
        "from fabric.ring_guard import RingTopology, plan_ring_maintenance\n"
        "nodes = tuple(f'node-0{i}' for i in range(1, 9))\n"
        "topo = RingTopology.with_shared_underlay(nodes, underlay_bandwidth_gbps=1.0)\n"
        "plan = plan_ring_maintenance(topo, nodes)\n"
        "print(plan.plan_sha256)\n"
        "print(plan.to_canonical_json())\n"
    )
    outputs: list[str] = []
    for seed in ("1", "42", "99999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout)
    assert outputs[0] == outputs[1] == outputs[2]


def test_plan_json_roundtrip_and_adversarial_tamper_rejection() -> None:
    topo = _ring8_with_underlay()
    plan = plan_ring_maintenance(topo, ["node-01", "node-05"])
    raw_json = plan.to_canonical_json()

    verified = parse_maintenance_plan_json(raw_json, topo)
    assert verified.plan_sha256 == plan.plan_sha256
    assert verified.steps == plan.steps
    assert verified.is_safe is True

    base_dict = plan.to_dict()

    # 1. Flip 1 hex char in plan_sha256.
    bad_sha = copy.deepcopy(base_dict)
    bad_sha["plan_sha256"] = ("0" if bad_sha["plan_sha256"][0] != "0" else "1") + bad_sha[
        "plan_sha256"
    ][1:]
    with pytest.raises(RingValidationError, match="tamper"):
        verify_maintenance_plan_dict(bad_sha, topo)

    # 2. Mutate step without updating digest.
    bad_step = copy.deepcopy(base_dict)
    bad_step["steps"][0]["note"] = "tampered-note"
    with pytest.raises(RingValidationError, match="tamper"):
        verify_maintenance_plan_dict(bad_step, topo)

    # 3. Swap PAUSE_HEALER and PAUSE_MESH + forge matching SHA-256 -> safety replay blocks!
    forged_unsafe = copy.deepcopy(base_dict)
    forged_unsafe["steps"][1], forged_unsafe["steps"][2] = (
        forged_unsafe["steps"][2],
        forged_unsafe["steps"][1],
    )
    forged_unsafe.pop("summary")
    _rehash_plan_dict(forged_unsafe)
    with pytest.raises(RingMaintenanceError, match="healer_pause_order_hazard"):
        verify_maintenance_plan_dict(forged_unsafe, topo)

    # 4. Verify against wrong topology -> topology_sha256 mismatch.
    other_topo = _ring8_with_underlay(underlay_bw=2.5)
    with pytest.raises(RingValidationError, match="topology_sha256 mismatch"):
        verify_maintenance_plan_dict(base_dict, other_topo)

    # 5. Summary type-spoofing (bool vs int: 1 == True in Python!) must be rejected.
    spoof_summary = copy.deepcopy(base_dict)
    spoof_summary["summary"]["is_safe"] = 1
    with pytest.raises(RingValidationError, match="summary mismatch"):
        verify_maintenance_plan_dict(spoof_summary, topo)

    # 6. Forged valid digest claiming target_nodes=['node-01'] but empty steps=[].
    empty_forged = copy.deepcopy(base_dict)
    empty_forged["steps"] = []
    empty_forged["target_nodes"] = ["node-01"]
    empty_forged.pop("summary")
    _rehash_plan_dict(empty_forged)
    with pytest.raises(RingValidationError, match="do not match rebooted nodes"):
        verify_maintenance_plan_dict(empty_forged, topo)

    # 7. Duplicate JSON keys and NaN rejected by strict RFC-8259 parser.
    dup_json = raw_json[:-1] + ',"schema_version":"' + RING_PLAN_SCHEMA_VERSION + '"}'
    with pytest.raises(RingValidationError, match="duplicate JSON object key"):
        parse_maintenance_plan_json(dup_json, topo)
    nan_json = raw_json.replace("0.0", "NaN", 1)
    with pytest.raises(RingValidationError, match="non-RFC-8259"):
        parse_maintenance_plan_json(nan_json, topo)

    # 8. Schema drift, extra keys, non-object JSON root, and trailing-newline digest rejected.
    with pytest.raises(RingValidationError, match="JSON root must be an object"):
        parse_maintenance_plan_json("[]", topo)
    extra_key = copy.deepcopy(base_dict)
    extra_key["injected"] = True
    with pytest.raises(RingValidationError, match="plan key mismatch"):
        verify_maintenance_plan_dict(extra_key, topo)
    bad_schema = copy.deepcopy(base_dict)
    bad_schema["schema_version"] = "fabric.ring_maintenance_plan.v99"
    with pytest.raises(RingValidationError, match="unsupported schema_version"):
        verify_maintenance_plan_dict(bad_schema, topo)
    newline_sha = copy.deepcopy(base_dict)
    newline_sha["plan_sha256"] = newline_sha["plan_sha256"] + "\n"
    with pytest.raises(RingValidationError, match="64-char lowercase hex"):
        verify_maintenance_plan_dict(newline_sha, topo)
    bad_policy_bool = copy.deepcopy(base_dict)
    bad_policy_bool["policy"]["require_clean_restore"] = 1
    with pytest.raises(RingValidationError, match="must be a bool"):
        verify_maintenance_plan_dict(bad_policy_bool, topo)


def test_adversarial_restore_before_mesh_concurrent_limit_and_initial_state() -> None:
    topo = _ring8_with_underlay(underlay_bw=2.5)

    # A. Restoring traffic while downstream or upstream (under policy) is still paused.
    steps_early_restore = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-02"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-03"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-03"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-01"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-01"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-02"),
        MaintenanceStep(StepAction.WAIT_READY, "node-02"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-02"),  # BUG: peer + upstream paused!
        MaintenanceStep(StepAction.RESUME_MESH, "node-03"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-03"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-01"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-01"),
    ]
    res_early = validate_maintenance_sequence(
        topo,
        steps_early_restore,
        policy=RebootSafetyPolicy(require_upstream_pause=True),
    )
    assert res_early.is_safe is False
    restore_peers = {
        v.peer for v in res_early.violations if v.code is ViolationCode.RESTORE_BEFORE_MESH_ACTIVE
    }
    assert restore_peers == {"node-01", "node-03"}

    # B. Non-adjacent concurrent reboot under max_concurrent_reboots=1 triggers limit only.
    steps_non_adj_conc = [
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-01"),
        MaintenanceStep(StepAction.DRAIN_TRAFFIC, "node-05"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-02"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-02"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-06"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-06"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-01"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-01"),
        MaintenanceStep(StepAction.PAUSE_HEALER, "node-05"),
        MaintenanceStep(StepAction.PAUSE_MESH, "node-05"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-01"),
        MaintenanceStep(StepAction.REBOOT_NODE, "node-05"),  # Exceeds max_concurrent_reboots=1
        MaintenanceStep(StepAction.WAIT_READY, "node-01"),
        MaintenanceStep(StepAction.WAIT_READY, "node-05"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-01"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-01"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-05"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-05"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-02"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
        MaintenanceStep(StepAction.RESUME_MESH, "node-06"),
        MaintenanceStep(StepAction.RESUME_HEALER, "node-06"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-01"),
        MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-05"),
    ]
    res_limit = validate_maintenance_sequence(topo, steps_non_adj_conc)
    assert res_limit.is_safe is False
    limit_codes = {v.code for v in res_limit.violations}
    assert ViolationCode.CONCURRENT_REBOOT_LIMIT_EXCEEDED in limit_codes
    assert ViolationCode.ADJACENT_REBOOT_HAZARD not in limit_codes

    # C. Resuming cleanly from pre-paused initial state.
    res_resume = validate_maintenance_sequence(
        topo,
        [
            MaintenanceStep(StepAction.REBOOT_NODE, "node-01"),
            MaintenanceStep(StepAction.WAIT_READY, "node-01"),
            MaintenanceStep(StepAction.RESUME_MESH, "node-01"),
            MaintenanceStep(StepAction.RESUME_HEALER, "node-01"),
            MaintenanceStep(StepAction.RESUME_MESH, "node-02"),
            MaintenanceStep(StepAction.RESUME_HEALER, "node-02"),
            MaintenanceStep(StepAction.RESTORE_TRAFFIC, "node-01"),
        ],
        initial_paused_healer=("node-01", "node-02"),
        initial_paused_mesh=("node-01", "node-02"),
        initial_drained=("node-01",),
    )
    assert res_resume.is_safe is True


def test_capacity_aware_flow_prefers_ring_over_narrow_underlay_and_scales_to_32_nodes() -> None:
    # A 5.0 Gbps flow on an active 10 Gbps ring with a 2.5 Gbps underlay must stay on the
    # 10 Gbps ring rather than overloading the 1-hop 2.5 Gbps underlay shortcut.
    topo8 = _ring8_with_underlay(underlay_bw=2.5)
    snap = simulate_failover(
        topo8,
        demands=[FlowDemand(src="node-02", dst="node-05", demand_gbps=5.0, label="bulk_kv")],
    )
    assert snap.overloaded_links == ()
    assert len(snap.flow_outcomes) == 1
    assert snap.flow_outcomes[0].path == ("node-02", "node-03", "node-04", "node-05")

    # 32-node ring with bidirectional stride-2 chords exercises iterative Tarjan SCC cleanly.
    nodes_32 = tuple(f"node-{i:02d}" for i in range(1, 33))
    topo32 = RingTopology.with_bypass_chords(nodes_32, stride=2, bidirectional=True)
    plan32 = plan_ring_maintenance(
        topo32,
        ["node-01", "node-16", "node-32"],
        policy=RebootSafetyPolicy(max_concurrent_reboots=2),
    )
    assert plan32.is_safe is True
    assert plan32.verify_digest(topo32) is True
    assert plan32.validation.partition_step_indices == ()


# ---------------------------------------------------------------------------
# 6. Adversarial regressions: policy-bypass, zero-online partition, shared NIC
# ---------------------------------------------------------------------------


def test_adversarial_plan_verifier_blocks_policy_bypass_8node_simultaneous_reboot() -> None:
    topo = _ring8_with_underlay(underlay_bw=1.0)
    weak_policy = RebootSafetyPolicy(
        require_drain_before_reboot=False,
        require_upstream_pause=False,
        require_target_resume_before_downstream=False,
        require_clean_restore=False,
        max_concurrent_reboots=8,
        forbid_adjacent_concurrent_reboots=False,
        min_online_nodes=1,
        min_failover_bandwidth_gbps=0.0,
        max_failover_hops=None,
        strict_redundant_actions=False,
    )

    # Forge an 8-node simultaneous reboot plan that pauses all healers/meshes, reboots all 8
    # nodes at once, never brings any node back, embeds weak_policy, and computes valid SHA-256.
    forged_steps: list[dict[str, str]] = []
    for n in NODES_8:
        forged_steps.append({"action": "pause_healer", "node": n, "note": "forged"})
        forged_steps.append({"action": "pause_mesh", "node": n, "note": "forged"})
    for n in NODES_8:
        forged_steps.append({"action": "reboot_node", "node": n, "note": "forged"})

    forged_dict: dict[str, Any] = {
        "policy": weak_policy.canonical_dict(),
        "schema_version": RING_PLAN_SCHEMA_VERSION,
        "steps": forged_steps,
        "summary": {
            "eagain_hazard_nodes": [],
            "is_safe": True,
            "min_failover_bandwidth_gbps": 1.0,
            "partition_step_indices": [],
            "step_count": len(forged_steps),
            "violation_count": 0,
            "warning_count": 0,
            "worst_case_diameter_hops": 1,
        },
        "target_nodes": list(NODES_8),
        "topology_sha256": topo.sha256(),
    }
    _rehash_plan_dict(forged_dict)

    # Default strict verification MUST reject with is_safe=False and explicit violation codes.
    with pytest.raises(RingMaintenanceError) as exc_dict:
        verify_maintenance_plan_dict(forged_dict, topo)
    assert exc_dict.value.plan is not None
    assert exc_dict.value.plan.is_safe is False
    assert exc_dict.value.validation is not None
    assert exc_dict.value.validation.is_safe is False
    codes = {v.code for v in exc_dict.value.validation.violations}
    assert ViolationCode.POLICY_WEAKER_THAN_REQUIRED in codes
    assert ViolationCode.TARGET_NOT_DRAINED in codes
    assert ViolationCode.CONCURRENT_REBOOT_LIMIT_EXCEEDED in codes
    assert ViolationCode.ADJACENT_REBOOT_HAZARD in codes
    assert ViolationCode.PARTITION_DETECTED in codes
    assert ViolationCode.UNCLOSED_REBOOT in codes
    assert ViolationCode.LEAKED_PAUSED_MESH in codes
    assert ViolationCode.LEAKED_PAUSED_HEALER in codes

    # Strict JSON parser entry point MUST enforce the exact same fail-closed rejection.
    forged_json = json.dumps(forged_dict, sort_keys=True, separators=(",", ":"))
    with pytest.raises(RingMaintenanceError) as exc_json:
        parse_maintenance_plan_json(forged_json, topo)
    assert exc_json.value.validation is not None
    assert exc_json.value.validation.is_safe is False
    assert ViolationCode.POLICY_WEAKER_THAN_REQUIRED in {
        v.code for v in exc_json.value.validation.violations
    }

    # Even if a caller explicitly passes weak_policy, 0 online nodes STILL fails closed!
    with pytest.raises(RingMaintenanceError) as exc_weak:
        verify_maintenance_plan_dict(forged_dict, topo, required_policy=weak_policy)
    assert exc_weak.value.validation is not None
    assert exc_weak.value.validation.is_safe is False
    assert ViolationCode.PARTITION_DETECTED in {
        v.code for v in exc_weak.value.validation.violations
    }

    # Weakening ONLY the embedded policy on an otherwise safe step sequence MUST still be rejected.
    safe_plan = plan_ring_maintenance(topo, ["node-01"])
    weakened_meta = safe_plan.to_dict()
    weakened_meta["policy"]["require_clean_restore"] = False
    weakened_meta.pop("summary")
    _rehash_plan_dict(weakened_meta)
    with pytest.raises(RingMaintenanceError) as exc_meta:
        verify_maintenance_plan_dict(weakened_meta, topo)
    assert exc_meta.value.validation is not None
    assert exc_meta.value.validation.is_safe is False
    assert {v.code for v in exc_meta.value.validation.violations} == {
        ViolationCode.POLICY_WEAKER_THAN_REQUIRED
    }

    # Legitimate 2-node wave plan: rejected under default strict policy, accepted when caller
    # explicitly supplies matching required_policy (positive control).
    wave_policy = RebootSafetyPolicy(max_concurrent_reboots=2)
    wave_plan = plan_ring_maintenance(topo, NODES_8, policy=wave_policy)
    wave_dict = wave_plan.to_dict()
    with pytest.raises(RingMaintenanceError) as exc_wave:
        verify_maintenance_plan_dict(wave_dict, topo)
    assert exc_wave.value.validation is not None
    wave_codes = {v.code for v in exc_wave.value.validation.violations}
    assert ViolationCode.POLICY_WEAKER_THAN_REQUIRED in wave_codes
    assert ViolationCode.CONCURRENT_REBOOT_LIMIT_EXCEEDED in wave_codes

    verified_wave = verify_maintenance_plan_dict(wave_dict, topo, required_policy=wave_policy)
    assert verified_wave.is_safe is True
    assert verified_wave.plan_sha256 == wave_plan.plan_sha256

    # Stricter caller required_policy rejects a default-policy plan; genuinely stricter plan passes
    # under default required_policy, while a plan falsely claiming stricter policy fails replay.
    strict_req = RebootSafetyPolicy(
        require_upstream_pause=True,
        min_failover_bandwidth_gbps=2.5,
        max_failover_hops=1,
    )
    with pytest.raises(RingMaintenanceError) as exc_strict:
        verify_maintenance_plan_dict(safe_plan.to_dict(), topo, required_policy=strict_req)
    assert exc_strict.value.validation is not None
    strict_codes = {v.code for v in exc_strict.value.validation.violations}
    assert ViolationCode.POLICY_WEAKER_THAN_REQUIRED in strict_codes
    assert ViolationCode.UPSTREAM_UNPAUSED_HAZARD in strict_codes
    assert ViolationCode.INSUFFICIENT_FAILOVER_BANDWIDTH in strict_codes

    strict_plan = plan_ring_maintenance(
        topo,
        ["node-01"],
        policy=RebootSafetyPolicy(require_upstream_pause=True),
    )
    assert verify_maintenance_plan_dict(strict_plan.to_dict(), topo).is_safe is True

    false_strict = safe_plan.to_dict()
    false_strict["policy"]["require_upstream_pause"] = True
    false_strict.pop("summary")
    _rehash_plan_dict(false_strict)
    with pytest.raises(RingMaintenanceError) as exc_false_strict:
        verify_maintenance_plan_dict(false_strict, topo)
    assert exc_false_strict.value.validation is not None
    assert ViolationCode.UPSTREAM_UNPAUSED_HAZARD in {
        v.code for v in exc_false_strict.value.validation.violations
    }

    with pytest.raises(RingValidationError, match="required_policy"):
        verify_maintenance_plan_dict(
            safe_plan.to_dict(),
            topo,
            required_policy={"max_concurrent_reboots": 1},  # type: ignore[arg-type]
        )


def test_adversarial_zero_online_nodes_rejected_as_partitioned() -> None:
    topo = _ring8_with_underlay(underlay_bw=1.0)

    # Zero online nodes MUST NEVER count as partition-free.
    snap_zero = simulate_failover(topo, offline_nodes=NODES_8)
    assert snap_zero.online_nodes == ()
    assert snap_zero.strongly_connected_components == ()
    assert snap_zero.is_partition_free is False
    assert snap_zero.max_shortest_path_hops is None
    assert snap_zero.min_pair_bandwidth_gbps is None

    # Single survivor fails when min_online_nodes >= 2 OR when active traffic demands are present.
    snap_one_min2 = simulate_failover(topo, offline_nodes=NODES_8[:-1], min_online_nodes=2)
    assert snap_one_min2.online_nodes == ("node-08",)
    assert snap_one_min2.is_partition_free is False

    snap_one_traffic = simulate_failover(
        topo,
        offline_nodes=NODES_8[:-1],
        demands=[FlowDemand(src="node-01", dst="node-08", demand_gbps=0.5, label="kv")],
    )
    assert snap_one_traffic.is_partition_free is False

    # Positive control: two connected online nodes satisfy min_online_nodes=2.
    snap_two = simulate_failover(topo, offline_nodes=NODES_8[:-2], min_online_nodes=2)
    assert snap_two.online_nodes == ("node-07", "node-08")
    assert snap_two.is_partition_free is True

    # Invalid min_online_nodes=0 is rejected fail-closed at both policy and simulator boundaries.
    with pytest.raises(RingValidationError):
        simulate_failover(topo, min_online_nodes=0)
    with pytest.raises(RingValidationError):
        RebootSafetyPolicy(min_online_nodes=0)

    # Full-cluster offline sequence is rejected as partitioned even under min_online_nodes=1.
    relaxed = RebootSafetyPolicy(
        require_drain_before_reboot=False,
        require_clean_restore=False,
        max_concurrent_reboots=8,
        forbid_adjacent_concurrent_reboots=False,
        min_online_nodes=1,
    )
    steps: list[MaintenanceStep] = []
    for n in NODES_8:
        steps.append(MaintenanceStep(StepAction.PAUSE_HEALER, n))
        steps.append(MaintenanceStep(StepAction.PAUSE_MESH, n))
    for n in NODES_8:
        steps.append(MaintenanceStep(StepAction.REBOOT_NODE, n))
    res = validate_maintenance_sequence(topo, steps, policy=relaxed)
    assert res.is_safe is False
    assert ViolationCode.PARTITION_DETECTED in {v.code for v in res.violations}
    assert (len(steps) - 1) in res.partition_step_indices
    assert res.traces[-1].snapshot.online_nodes == ()
    assert res.traces[-1].snapshot.is_partition_free is False


def test_adversarial_shared_underlay_nic_egress_and_ingress_overload() -> None:
    topo_1g = _ring8_with_underlay(underlay_bw=1.0)
    topo_2g5 = _ring8_with_underlay(underlay_bw=2.5)

    # 1. Shared NIC EGRESS overload: two 0.9 Gbps flows originating from node-03 to different
    # destinations share node-03's single 1.0 Gbps physical underlay NIC (1.8 / 1.0 Gbps).
    egress_demands = [
        FlowDemand(src="node-03", dst="node-04", demand_gbps=0.9, label="egress_a"),
        FlowDemand(src="node-03", dst="node-05", demand_gbps=0.9, label="egress_b"),
    ]
    snap_egress = simulate_failover(
        topo_1g,
        paused_mesh_nodes=("node-03",),
        demands=egress_demands,
    )
    egress_overloads = [
        load
        for load in snap_egress.overloaded_links
        if load.src == "node-03" and load.dst == "underlay_eth:egress"
    ]
    assert len(egress_overloads) == 1
    assert egress_overloads[0].load_gbps == pytest.approx(1.8)
    assert egress_overloads[0].capacity_gbps == pytest.approx(1.0)
    assert egress_overloads[0].utilization == pytest.approx(1.8)
    assert egress_overloads[0].overloaded is True

    # Maintenance planning MUST reject the 1 Gbps shared underlay egress overload.
    with pytest.raises(RingMaintenanceError) as exc_egress:
        plan_ring_maintenance(topo_1g, ["node-02"], demands=egress_demands)
    assert exc_egress.value.validation is not None
    assert exc_egress.value.validation.is_safe is False
    assert any(
        v.code is ViolationCode.FLOW_CAPACITY_EXCEEDED
        and v.node == "node-03"
        and v.peer == "underlay_eth:egress"
        for v in exc_egress.value.validation.violations
    )

    # Even without paused ring nodes, two 0.9 Gbps flows taking 1-hop underlay shortcuts from
    # node-03 share node-03's 1.0 Gbps underlay egress NIC and MUST flag overload.
    snap_shortcut = simulate_failover(
        topo_1g,
        demands=[
            FlowDemand(src="node-03", dst="node-05", demand_gbps=0.9, label="shortcut_a"),
            FlowDemand(src="node-03", dst="node-06", demand_gbps=0.9, label="shortcut_b"),
        ],
    )
    assert any(
        load.src == "node-03"
        and load.dst == "underlay_eth:egress"
        and load.load_gbps == pytest.approx(1.8)
        for load in snap_shortcut.overloaded_links
    )

    # 2. Shared NIC INGRESS overload: two 0.9 Gbps flows from distinct sources terminating on
    # node-06 share node-06's single 1.0 Gbps physical underlay ingress NIC (1.8 / 1.0 Gbps).
    ingress_demands = [
        FlowDemand(src="node-03", dst="node-06", demand_gbps=0.9, label="ingress_a"),
        FlowDemand(src="node-04", dst="node-06", demand_gbps=0.9, label="ingress_b"),
    ]
    snap_ingress = simulate_failover(
        topo_1g,
        paused_mesh_nodes=("node-03", "node-04"),
        demands=ingress_demands,
    )
    ingress_overloads = [
        load
        for load in snap_ingress.overloaded_links
        if load.src == "underlay_eth:ingress" and load.dst == "node-06"
    ]
    assert len(ingress_overloads) == 1
    assert ingress_overloads[0].load_gbps == pytest.approx(1.8)
    assert ingress_overloads[0].capacity_gbps == pytest.approx(1.0)

    with pytest.raises(RingMaintenanceError) as exc_ingress:
        plan_ring_maintenance(topo_1g, ["node-02"], demands=ingress_demands)
    assert exc_ingress.value.validation is not None
    assert any(
        v.code is ViolationCode.FLOW_CAPACITY_EXCEEDED
        and v.node == "node-06"
        and v.peer == "underlay_eth:ingress"
        for v in exc_ingress.value.validation.violations
    )

    # 3. Positive controls:
    # (a) 2.5 Gbps shared underlay NIC carries both 1.8 Gbps egress and 1.8 Gbps ingress safely.
    assert plan_ring_maintenance(topo_2g5, ["node-02"], demands=egress_demands).is_safe is True
    assert plan_ring_maintenance(topo_2g5, ["node-02"], demands=ingress_demands).is_safe is True

    # (b) Full-duplex 1 Gbps NIC handles 0.9 Gbps egress + 0.9 Gbps ingress on node-03 cleanly.
    snap_duplex = simulate_failover(
        topo_1g,
        paused_mesh_nodes=("node-03",),
        demands=[
            FlowDemand(src="node-03", dst="node-04", demand_gbps=0.9, label="tx"),
            FlowDemand(src="node-05", dst="node-03", demand_gbps=0.9, label="rx"),
        ],
    )
    assert snap_duplex.overloaded_links == ()

    # (c) Ring P2P flow (10 Gbps) + underlay flow (0.9 Gbps) use separate physical interfaces.
    snap_separate_nics = simulate_failover(
        topo_1g,
        demands=[
            FlowDemand(src="node-03", dst="node-04", demand_gbps=5.0, label="ring_p2p"),
            FlowDemand(src="node-03", dst="node-05", demand_gbps=0.9, label="underlay_1g"),
        ],
    )
    assert snap_separate_nics.overloaded_links == ()


# ---------------------------------------------------------------------------
# 7. Pure-stdlib AST hygiene and python3 -O invariance
# ---------------------------------------------------------------------------


def test_ring_guard_has_zero_runtime_asserts_and_pure_stdlib_imports() -> None:
    tree = ast.parse(RING_GUARD_PATH.read_text(encoding="utf-8"), filename=str(RING_GUARD_PATH))
    forbidden_roots = frozenset(
        {
            "ctypes",
            "http",
            "numpy",
            "os",
            "pathlib",
            "requests",
            "shutil",
            "socket",
            "subprocess",
            "torch",
            "urllib",
        }
    )
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == [], f"runtime assert statements found in ring_guard.py at lines {asserts}"

    bad_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in forbidden_roots or root not in sys.stdlib_module_names:
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in forbidden_roots or root not in sys.stdlib_module_names:
                bad_imports.append(node.module)
    assert bad_imports == [], f"forbidden/non-stdlib imports in ring_guard.py: {bad_imports}"


def test_ring_guard_invariants_hold_under_python_dash_O() -> None:
    script = (
        "import hashlib, json, sys\n"
        "if __debug__:\n"
        "    raise SystemExit('expected -O optimized mode')\n"
        "from fabric.ring_guard import (\n"
        "    RING_PLAN_SCHEMA_VERSION, FlowDemand, MaintenanceStep, RebootSafetyPolicy,\n"
        "    RingMaintenanceError, RingTopology, RingValidationError, StepAction,\n"
        "    ViolationCode, parse_maintenance_plan_json, plan_ring_maintenance,\n"
        "    simulate_failover, validate_maintenance_sequence, verify_maintenance_plan_dict,\n"
        ")\n"
        "nodes = tuple(f'node-0{i}' for i in range(1, 9))\n"
        "topo = RingTopology.with_shared_underlay(nodes)\n"
        "plan = plan_ring_maintenance(topo, nodes)\n"
        "verified = parse_maintenance_plan_json(plan.to_canonical_json(), topo)\n"
        "if verified.plan_sha256 != plan.plan_sha256 or not verified.is_safe:\n"
        "    raise SystemExit('roundtrip verification failed under -O')\n"
        "bare = RingTopology(nodes=nodes)\n"
        "try:\n"
        "    plan_ring_maintenance(bare, ['node-01'])\n"
        "except RingMaintenanceError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('bare ring failed to reject under -O')\n"
        "bad = [MaintenanceStep(StepAction.REBOOT_NODE, 'node-01')]\n"
        "res = validate_maintenance_sequence(topo, bad)\n"
        "codes = {v.code for v in res.violations}\n"
        "if res.is_safe or ViolationCode.DOWNSTREAM_EAGAIN_STALL_HAZARD not in codes:\n"
        "    raise SystemExit('EAGAIN guard failed under -O')\n"
        "if simulate_failover(topo, offline_nodes=nodes).is_partition_free:\n"
        "    raise SystemExit('zero-online partition guard failed under -O')\n"
        "snap_nic = simulate_failover(\n"
        "    topo,\n"
        "    paused_mesh_nodes=('node-03',),\n"
        "    demands=[\n"
        "        FlowDemand('node-03', 'node-04', 0.9, 'a'),\n"
        "        FlowDemand('node-03', 'node-05', 0.9, 'b'),\n"
        "    ],\n"
        ")\n"
        "if not snap_nic.overloaded_links:\n"
        "    raise SystemExit('shared underlay NIC guard failed under -O')\n"
        "weak = RebootSafetyPolicy(\n"
        "    require_drain_before_reboot=False, require_clean_restore=False,\n"
        "    max_concurrent_reboots=8, forbid_adjacent_concurrent_reboots=False,\n"
        "    min_online_nodes=1,\n"
        ")\n"
        "fsteps = [{'action': 'pause_healer', 'node': n, 'note': ''} for n in nodes] + [\n"
        "    {'action': 'pause_mesh', 'node': n, 'note': ''} for n in nodes\n"
        "] + [{'action': 'reboot_node', 'node': n, 'note': ''} for n in nodes]\n"
        "h = {\n"
        "    'policy': weak.canonical_dict(), 'schema_version': RING_PLAN_SCHEMA_VERSION,\n"
        "    'steps': fsteps, 'target_nodes': list(nodes), 'topology_sha256': topo.sha256(),\n"
        "}\n"
        "forged = dict(h, plan_sha256=hashlib.sha256(\n"
        "    json.dumps(h, sort_keys=True, separators=(',', ':')).encode()\n"
        ").hexdigest())\n"
        "try:\n"
        "    verify_maintenance_plan_dict(forged, topo)\n"
        "except RingMaintenanceError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('policy bypass guard failed under -O')\n"
        "try:\n"
        "    RingTopology(nodes=('node-01', 'node-02'))\n"
        "except RingValidationError:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('validation guard failed under -O')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"-O check failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
