"""Area 6 tests for independent run assurance and epistemic boundaries."""
from types import SimpleNamespace

from ore_blackboard.assurance import build_run_assurance_report


def _finding(
    finding_id,
    *,
    producer="ore.blackboard.semantic_specialist",
    finding_type="semantic_hypothesis",
    dependencies=(),
    source="current_input",
    payload=None,
    target_field="semantic_hypotheses",
):
    return SimpleNamespace(
        finding_id=finding_id,
        producer_module=producer,
        finding_type=finding_type,
        dependencies=tuple(dependencies),
        provenance=SimpleNamespace(source=source, evidence=()),
        payload=dict(payload or {}),
        target=SimpleNamespace(field=target_field),
    )


def _invocation(module_id, status="success", *, suppressed=False):
    return SimpleNamespace(module_id=module_id, status=status, suppressed=suppressed)


def test_assurance_checks_finding_lineage_and_producer_accountability():
    root = _finding("root", producer="cognitive_control", finding_type="input_root_observation")
    semantic = _finding("semantic-1", dependencies=("root",))
    report = build_run_assurance_report(
        accepted_findings={"root": root, "semantic-1": semantic},
        pending_findings={},
        rejected_findings={},
        invocation_records=(_invocation("ore.blackboard.semantic_specialist"),),
        trace_nodes={"root": object(), "semantic-1": object()},
        trace_edges=(),
        trace_completeness=1.0,
        input_integrity_ok=True,
    )

    assert report["status"] == "complete"
    assert report["summary"]["provenance_complete_count"] == 2
    assert all(check["passed"] for check in report["checks"])


def test_assurance_reports_missing_dependencies_and_missing_producer_records():
    finding = _finding("orphan", dependencies=("missing-parent",))
    report = build_run_assurance_report(
        accepted_findings={"orphan": finding},
        pending_findings={},
        rejected_findings={},
        invocation_records=(),
        trace_nodes={"orphan": object()},
        trace_edges=(),
        trace_completeness=0.0,
        input_integrity_ok=True,
    )

    assert report["status"] == "incomplete"
    assert report["dependency_gaps"] == [{
        "finding_id": "orphan",
        "missing_dependencies": ["missing-parent"],
    }]
    assert report["unaccounted_producers"] == ["orphan"]
    assert report["incomplete_provenance_findings"] == ["orphan"]


def test_assurance_keeps_memory_and_predictive_signals_out_of_evidence_categories():
    memory = _finding(
        "memory-1", finding_type="memory_reference", target_field="working_memory",
    )
    prediction = _finding(
        "prediction-1",
        finding_type="predictive_processing_error",
        payload={"is_bayesian_evidence": False},
    )
    report = build_run_assurance_report(
        accepted_findings={"memory-1": memory, "prediction-1": prediction},
        pending_findings={},
        rejected_findings={},
        invocation_records=(
            _invocation("ore.blackboard.memory_specialist"),
            _invocation("ore.blackboard.corrective_learning_specialist"),
        ),
        trace_nodes={"memory-1": object(), "prediction-1": object()},
        trace_edges=(),
        trace_completeness=1.0,
        input_integrity_ok=True,
    )

    assert report["epistemic_counts"]["memory_context_not_current_evidence"] == 1
    assert report["epistemic_counts"]["predictive_error_review_signal_not_evidence"] == 1


def test_reliability_is_run_local_and_never_labelled_calibrated_probability():
    report = build_run_assurance_report(
        accepted_findings={},
        pending_findings={},
        rejected_findings={},
        invocation_records=(
            _invocation("module.a", "success"),
            _invocation("module.a", "failed"),
            _invocation("module.a", "success", suppressed=True),
        ),
        trace_nodes={},
        trace_edges=(),
        trace_completeness=1.0,
        input_integrity_ok=True,
    )

    row = report["module_reliability"]["module.a"]
    assert row["attempts"] == 2
    assert row["successes"] == 1
    assert row["failures"] == 1
    assert row["suppressed"] == 1
    assert row["observed_success_fraction"] == 0.5
    assert row["evidence_state"] == "insufficient_observations"
    assert row["is_calibrated_probability"] is False


def test_procedural_verification_is_not_counted_as_empirical_truth():
    finding = _finding(
        "verification-1",
        producer="ore.blackboard.verification_specialist",
        finding_type="verification_record",
        payload={"status": "verified"},
        target_field="unresolved_questions",
    )
    report = build_run_assurance_report(
        accepted_findings={"verification-1": finding},
        pending_findings={},
        rejected_findings={},
        invocation_records=(_invocation("ore.blackboard.verification_specialist"),),
        trace_nodes={"verification-1": object()},
        trace_edges=(),
        trace_completeness=1.0,
        input_integrity_ok=True,
    )

    assert report["summary"]["verified_procedural_check_count"] == 1
    assert report["findings"][0]["epistemic_class"] == "procedural_verification_not_empirical_truth"
