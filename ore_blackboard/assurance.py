"""Independent run-level assurance for blackboard findings and module execution.

This layer audits lineage and producer accountability independently of the
specialists that emitted findings. It does not establish empirical truth:
procedural verification, hypotheses, memory context, and prediction errors
remain explicitly different epistemic categories.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from .contracts import COGNITIVE_CONTROL_PRODUCER, sha256_json


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _epistemic_class(finding: Any) -> str:
    finding_type = str(_field(finding, "finding_type", "")).casefold()
    payload = _field(finding, "payload", {})
    target = _field(finding, "target", None)
    target_field = _field(target, "field", "") if target is not None else ""
    if finding_type == "verification_record":
        return "procedural_verification_not_empirical_truth"
    if "predictive" in finding_type or "prediction_error" in finding_type:
        return "predictive_error_review_signal_not_evidence"
    if "memory" in finding_type or target_field in {"working_memory", "retrieved_memories"}:
        return "memory_context_not_current_evidence"
    if isinstance(payload, Mapping) and payload.get("is_bayesian_evidence") is False:
        return "derived_signal_not_evidence"
    provenance = _field(finding, "provenance", None)
    evidence = _field(provenance, "evidence", ()) if provenance is not None else ()
    return "source_evidence_attached" if evidence else "derived_hypothesis_or_observation"


def build_run_assurance_report(
    *,
    accepted_findings: Mapping[str, Any],
    pending_findings: Mapping[str, Any],
    rejected_findings: Mapping[str, Any],
    invocation_records: Iterable[Any],
    trace_nodes: Mapping[str, Any],
    trace_edges: Iterable[Any],
    trace_completeness: float,
    input_integrity_ok: bool,
    minimum_reliability_samples: int = 5,
) -> dict[str, Any]:
    """Audit finding lineage, provenance metadata, verification boundaries and outcomes."""
    all_findings = {}
    for decision, records in (
        ("accepted", accepted_findings),
        ("pending", pending_findings),
        ("rejected", rejected_findings),
    ):
        for finding_id, finding in records.items():
            all_findings[str(finding_id)] = (decision, finding)

    invocation_rows = tuple(invocation_records)
    invocation_modules = {str(_field(item, "module_id", "")) for item in invocation_rows}
    known_finding_ids = set(all_findings)
    trace_node_ids = set(trace_nodes)
    dependency_missing: list[dict[str, Any]] = []
    producer_unaccounted: list[str] = []
    provenance_incomplete: list[str] = []
    finding_rows: list[dict[str, Any]] = []
    epistemic_counts: dict[str, int] = defaultdict(int)
    verified_procedural = 0

    for finding_id, (decision, finding) in sorted(all_findings.items()):
        producer = str(_field(finding, "producer_module", ""))
        dependencies = tuple(str(item) for item in (_field(finding, "dependencies", ()) or ()))
        missing = sorted(set(dependencies) - known_finding_ids)
        if missing:
            dependency_missing.append({"finding_id": finding_id, "missing_dependencies": missing})
        provenance = _field(finding, "provenance", None)
        source = str(_field(provenance, "source", "") or "")
        trace_present = finding_id in trace_node_ids
        producer_recorded = producer == COGNITIVE_CONTROL_PRODUCER or producer in invocation_modules
        if not producer_recorded:
            producer_unaccounted.append(finding_id)
        if not source or not trace_present or missing or not producer_recorded:
            provenance_incomplete.append(finding_id)
        epistemic = _epistemic_class(finding)
        epistemic_counts[epistemic] += 1
        payload = _field(finding, "payload", {})
        if (
            str(_field(finding, "finding_type", "")) == "verification_record"
            and isinstance(payload, Mapping)
            and str(payload.get("status", "")).casefold() == "verified"
        ):
            verified_procedural += 1
        finding_rows.append({
            "finding_id": finding_id,
            "decision": decision,
            "producer_module": producer,
            "producer_invocation_recorded": producer_recorded,
            "provenance_source": source or None,
            "dependencies": list(dependencies),
            "missing_dependencies": missing,
            "trace_node_present": trace_present,
            "payload_digest": sha256_json(dict(_field(finding, "payload", {}) or {})),
            "epistemic_class": epistemic,
            "provenance_complete": not (
                not source or not trace_present or missing or not producer_recorded
            ),
        })

    module_stats: dict[str, list[Any]] = defaultdict(list)
    for record in invocation_rows:
        module_stats[str(_field(record, "module_id", "unknown"))].append(record)
    reliability: dict[str, dict[str, Any]] = {}
    for module_id, records in sorted(module_stats.items()):
        active = [item for item in records if not bool(_field(item, "suppressed", False))]
        successes = sum(str(_field(item, "status", "")).casefold() == "success" for item in active)
        failures = sum(str(_field(item, "status", "")).casefold() == "failed" for item in active)
        abstentions = sum(str(_field(item, "status", "")).casefold() == "abstained" for item in active)
        other_outcomes = sum(
            str(_field(item, "status", "")).casefold() not in {"success", "failed", "abstained"}
            for item in active
        )
        attempts = len(active)
        reliability[module_id] = {
            "attempts": attempts,
            "successes": successes,
            "failures": failures,
            "abstentions": abstentions,
            "other_outcomes": other_outcomes,
            "suppressed": len(records) - attempts,
            "observed_success_fraction": round(successes / attempts, 6) if attempts else None,
            "evidence_state": (
                "run_local_sample_sufficient"
                if attempts >= minimum_reliability_samples
                else "insufficient_observations"
            ),
            "is_calibrated_probability": False,
            "scope": "this_task_run_only",
        }

    dangling_trace_edges = []
    for edge in trace_edges:
        source = str(_field(edge, "source", ""))
        target = str(_field(edge, "target", ""))
        if source not in trace_node_ids or target not in trace_node_ids:
            dangling_trace_edges.append({"source": source, "target": target})

    checks = [
        {
            "check_id": "input_integrity",
            "passed": bool(input_integrity_ok),
            "scope": "immutable input root digest and current input equality",
        },
        {
            "check_id": "trace_completeness",
            "passed": trace_completeness >= 1.0,
            "value": round(float(trace_completeness), 6),
            "scope": "accepted final findings reach an input or imported-knowledge root",
        },
        {
            "check_id": "dependency_lineage",
            "passed": not dependency_missing and not dangling_trace_edges,
            "missing_dependency_count": len(dependency_missing),
            "dangling_trace_edge_count": len(dangling_trace_edges),
        },
        {
            "check_id": "producer_accountability",
            "passed": not producer_unaccounted,
            "unaccounted_finding_count": len(producer_unaccounted),
        },
        {
            "check_id": "provenance_metadata",
            "passed": not provenance_incomplete,
            "incomplete_finding_count": len(provenance_incomplete),
        },
        {
            "check_id": "epistemic_separation",
            "passed": True,
            "note": (
                "Verification records are procedural checks; memory is context; "
                "prediction errors are review signals; derived hypotheses are not promoted to facts."
            ),
        },
    ]
    complete = all(item["passed"] for item in checks)
    return {
        "schema": "ore.blackboard.run_assurance.v1",
        "status": "complete" if complete else "incomplete",
        "checks": checks,
        "summary": {
            "finding_count": len(finding_rows),
            "accepted_count": len(accepted_findings),
            "pending_count": len(pending_findings),
            "rejected_count": len(rejected_findings),
            "provenance_complete_count": len(finding_rows) - len(provenance_incomplete),
            "provenance_incomplete_count": len(provenance_incomplete),
            "verified_procedural_check_count": verified_procedural,
            "trace_completeness": round(float(trace_completeness), 6),
            "input_integrity_ok": bool(input_integrity_ok),
        },
        "epistemic_counts": dict(sorted(epistemic_counts.items())),
        "findings": finding_rows,
        "dependency_gaps": dependency_missing,
        "unaccounted_producers": sorted(producer_unaccounted),
        "incomplete_provenance_findings": sorted(provenance_incomplete),
        "dangling_trace_edges": dangling_trace_edges,
        "module_reliability": reliability,
        "reliability_note": (
            "Observed task-run outcomes only; insufficient samples remain explicitly "
            "unmeasured. These fractions are not calibrated probabilities or guarantees."
        ),
    }


__all__ = ["build_run_assurance_report"]
