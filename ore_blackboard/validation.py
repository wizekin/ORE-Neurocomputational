"""End-to-end architecture validation for one integrated blackboard run.

This validates execution accounting and cross-layer contracts. It is diagnostic:
it never changes findings, task outcomes, or specialist reliability. Comparative
sequential baselines and controlled ablation campaigns are reported as deferred
unless they were actually run.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .registry import BLACKBOARD_OPERATIONS


def build_architecture_validation_report(
    *,
    operation_trace: Sequence[Mapping[str, Any]],
    operation_coverage: Sequence[str],
    module_results: Mapping[str, Mapping[str, Any]],
    required_module_ids: Sequence[str],
    assurance: Mapping[str, Any],
    trace_graph: Mapping[str, Any],
    counters: Mapping[str, int],
    budgets: Mapping[str, int],
    reproducibility: Mapping[str, Any],
    integrity_ok: bool,
    trace_completeness: float,
) -> dict[str, Any]:
    """Validate one task result across algorithm, module, trace, and resource layers."""
    expected_ids = tuple(item.operation_id for item in BLACKBOARD_OPERATIONS)
    trace_ids = [str(item.get("operation_id", "")) for item in operation_trace]
    step_keys = [
        (str(item.get("operation_id", "")), item.get("cycle"))
        for item in operation_trace
    ]
    duplicates = sorted(
        {key for key in step_keys if step_keys.count(key) > 1},
        key=lambda item: (item[0], str(item[1])),
    )
    unknown = sorted(set(trace_ids) - set(expected_ids))
    deferred = sorted(
        str(item.get("operation_id", ""))
        for item in operation_trace
        if str(item.get("details", {}).get("execution_state", "")).casefold() == "deferred"
    )
    trace_set = set(trace_ids)
    missing = sorted(set(expected_ids) - trace_set)
    covered = {str(item) for item in operation_coverage}
    expected_covered = trace_set - set(deferred)
    coverage_mismatch = sorted(covered ^ expected_covered)

    missing_required = sorted(set(required_module_ids) - set(module_results))
    failed_required = sorted(
        module_id for module_id in required_module_ids
        if module_id in module_results
        and str(module_results[module_id].get("status", "")).casefold()
        not in {"success", "abstained"}
    )

    assurance_checks = {
        str(item.get("check_id")): bool(item.get("passed"))
        for item in assurance.get("checks", ())
        if isinstance(item, Mapping)
    }
    failed_assurance_checks = sorted(
        check_id for check_id, passed in assurance_checks.items() if not passed
    )
    required_assurance = {
        "input_integrity", "trace_completeness", "dependency_lineage",
        "producer_accountability", "provenance_metadata", "epistemic_separation",
    }
    missing_assurance = sorted(required_assurance - set(assurance_checks))

    graph_node_rows = {
        str(item.get("node_id")): item
        for item in trace_graph.get("nodes", ())
        if isinstance(item, Mapping)
    }
    graph_nodes = set(graph_node_rows)
    graph_edges = tuple(
        edge for edge in trace_graph.get("edges", ()) if isinstance(edge, Mapping)
    )
    dangling_edges = [
        {"source": str(edge.get("source", "")), "target": str(edge.get("target", ""))}
        for edge in graph_edges
        if (
            str(edge.get("source", "")) not in graph_nodes
            or str(edge.get("target", "")) not in graph_nodes
        )
    ]
    missing_producer_links = []
    for finding_id, node in graph_node_rows.items():
        if str(node.get("kind", "")) != "finding":
            continue
        producer = str(node.get("details", {}).get("producer_module", ""))
        if producer == "cognitive_control":
            continue
        producer_invocations = {
            invocation_id for invocation_id, invocation_node in graph_node_rows.items()
            if str(invocation_node.get("kind", "")) == "module_execution"
            and str(invocation_node.get("details", {}).get("module_id", "")) == producer
        }
        linked = any(
            str(edge.get("source", "")) in producer_invocations
            and str(edge.get("target", "")) == finding_id
            and str(edge.get("relation", "")) == "produced"
            for edge in graph_edges
        )
        if not linked:
            missing_producer_links.append(finding_id)

    budget_violations = {
        name: {"observed": int(counters.get(name, 0)), "maximum": int(maximum)}
        for name, maximum in budgets.items()
        if int(counters.get(name, 0)) > int(maximum)
    }
    reproducibility_fields = ("task_fingerprint", "workspace_id", "input_digest")
    missing_reproducibility = [
        name for name in reproducibility_fields
        if not reproducibility.get(name)
    ]

    checks = [
        {
            "check_id": "operation_accounting",
            "passed": not duplicates and not unknown and not missing and not coverage_mismatch,
            "expected_step_count": len(expected_ids),
            "unique_recorded_step_count": len(trace_set),
            "trace_record_count": len(trace_ids),
            "executed_step_count": len(covered),
            "deferred_steps": deferred,
            "missing_steps": missing,
            "duplicate_step_cycles": [list(item) for item in duplicates],
            "unknown_steps": unknown,
            "coverage_mismatch": coverage_mismatch,
        },
        {
            "check_id": "required_specialist_path",
            "passed": not missing_required and not failed_required,
            "required_module_ids": list(required_module_ids),
            "missing_module_ids": missing_required,
            "failed_module_ids": failed_required,
        },
        {
            "check_id": "provenance_assurance",
            "passed": (
                str(assurance.get("status", "")).casefold() == "complete"
                and not failed_assurance_checks
                and not missing_assurance
            ),
            "assurance_status": assurance.get("status", "missing"),
            "failed_checks": failed_assurance_checks,
            "missing_checks": missing_assurance,
        },
        {
            "check_id": "trace_graph_integrity",
            "passed": not dangling_edges and not missing_producer_links,
            "node_count": len(graph_nodes),
            "edge_count": len(graph_edges),
            "dangling_edges": dangling_edges,
            "missing_producer_links": sorted(missing_producer_links),
        },
        {
            "check_id": "input_and_trace_integrity",
            "passed": bool(integrity_ok) and float(trace_completeness) >= 1.0,
            "input_integrity_ok": bool(integrity_ok),
            "trace_completeness": round(float(trace_completeness), 6),
        },
        {
            "check_id": "resource_budget_compliance",
            "passed": not budget_violations,
            "observed": {key: int(value) for key, value in counters.items()},
            "limits": {key: int(value) for key, value in budgets.items()},
            "violations": budget_violations,
        },
        {
            "check_id": "reproducibility_metadata",
            "passed": not missing_reproducibility,
            "missing_fields": missing_reproducibility,
        },
    ]
    failed = [item["check_id"] for item in checks if not item["passed"]]
    required_set = set(required_module_ids)
    optional_modules = {
        module_id: {
            "status": str(result.get("status", "not_observed")),
            "suppressed": bool(result.get("suppressed", False)),
        }
        for module_id, result in sorted(module_results.items())
        if module_id not in required_set
    }
    return {
        "schema": "ore.blackboard.architecture_validation.v1",
        "status": "complete" if not failed else "incomplete",
        "checks": checks,
        "summary": {
            "check_count": len(checks),
            "passed_check_count": len(checks) - len(failed),
            "failed_check_count": len(failed),
            "expected_operation_count": len(expected_ids),
            "executed_operation_count": len(covered),
            "deferred_operation_count": len(deferred),
            "required_specialist_count": len(required_module_ids),
            "optional_specialists_observed": len(optional_modules),
            "trace_completeness": round(float(trace_completeness), 6),
        },
        "failed_checks": failed,
        "deferred_operations": deferred,
        "optional_specialists": optional_modules,
        "limitations": [
            ("A single task run records observed specialist work but does not constitute "
             "a separately executed sequential performance baseline."),
            ("Controlled ablation effects require paired runs with one mechanism changed "
             "at a time; they are not inferred from enabled/disabled flags alone."),
        ],
    }


__all__ = ["build_architecture_validation_report"]
