"""Area 7 end-to-end architecture validation tests."""
from ore_blackboard.registry import BLACKBOARD_OPERATIONS
from ore_blackboard.validation import build_architecture_validation_report


def _report(*, failed=False):
    trace = []
    coverage = []
    for operation in BLACKBOARD_OPERATIONS:
        details = {}
        if operation.step == 30:
            details["execution_state"] = "deferred"
        else:
            coverage.append(operation.operation_id)
        trace.append({"operation_id": operation.operation_id, "details": details})

    assurance = {
        "status": "complete",
        "checks": [
            {"check_id": name, "passed": True}
            for name in (
                "input_integrity", "trace_completeness", "dependency_lineage",
                "producer_accountability", "provenance_metadata", "epistemic_separation",
            )
        ],
    }
    module_results = {
        "ore.blackboard.lexical_specialist": {"status": "success"},
        "ore.blackboard.native_syntax_specialist": {"status": "success"},
        "ore.blackboard.semantic_specialist": {"status": "success"},
        "ore.blackboard.memory_specialist": {"status": "abstained"},
    }
    if failed:
        module_results["ore.blackboard.semantic_specialist"]["status"] = "failed"

    return build_architecture_validation_report(
        operation_trace=trace,
        operation_coverage=coverage,
        module_results=module_results,
        required_module_ids=(
            "ore.blackboard.lexical_specialist",
            "ore.blackboard.native_syntax_specialist",
            "ore.blackboard.semantic_specialist",
        ),
        assurance=assurance,
        trace_graph={
            "nodes": [
                {"node_id": "input", "kind": "input_root", "details": {}},
                {"node_id": "invoke", "kind": "module_execution",
                 "details": {"module_id": "ore.blackboard.semantic_specialist"}},
                {"node_id": "finding", "kind": "finding",
                 "details": {"producer_module": "ore.blackboard.semantic_specialist"}},
            ],
            "edges": [
                {"source": "input", "target": "finding"},
                {"source": "invoke", "target": "finding", "relation": "produced"},
            ],
        },
        counters={"rounds": 2, "activations": 6, "module_calls": 5, "retries": 0},
        budgets={"rounds": 8, "activations": 64, "module_calls": 64, "retries": 3},
        reproducibility={
            "task_fingerprint": "a" * 64,
            "workspace_id": "workspace-test",
            "input_digest": "b" * 64,
        },
        integrity_ok=True,
        trace_completeness=1.0,
    )


def test_architecture_validation_accounts_for_all_steps_and_explicitly_defers_ablations():
    report = _report()
    assert report["status"] == "complete"
    assert report["summary"]["expected_operation_count"] == 32
    assert report["summary"]["executed_operation_count"] == 31
    assert report["deferred_operations"] == ["BBA-030"]
    assert report["failed_checks"] == []
    assert (
        report["optional_specialists"]["ore.blackboard.memory_specialist"]["status"]
        == "abstained"
    )


def test_architecture_validation_fails_closed_when_required_pathway_fails():
    report = _report(failed=True)
    assert report["status"] == "incomplete"
    assert "required_specialist_path" in report["failed_checks"]


def test_architecture_validation_detects_missing_steps_and_dangling_trace_edges():
    report = build_architecture_validation_report(
        operation_trace=[{"operation_id": "BBA-001", "details": {}}],
        operation_coverage=["BBA-001"],
        module_results={},
        required_module_ids=(),
        assurance={"status": "incomplete", "checks": []},
        trace_graph={
            "nodes": [{"node_id": "root", "kind": "input_root", "details": {}}],
            "edges": [{"source": "root", "target": "missing"}],
        },
        counters={"rounds": 1},
        budgets={"rounds": 1},
        reproducibility={},
        integrity_ok=False,
        trace_completeness=0.5,
    )
    assert report["status"] == "incomplete"
    assert "operation_accounting" in report["failed_checks"]
    assert "trace_graph_integrity" in report["failed_checks"]
    assert "input_and_trace_integrity" in report["failed_checks"]
    assert "reproducibility_metadata" in report["failed_checks"]


def test_architecture_validation_detects_missing_producer_invocation_edge():
    report = build_architecture_validation_report(
        operation_trace=[{"operation_id": "BBA-001", "details": {}}],
        operation_coverage=["BBA-001"],
        module_results={},
        required_module_ids=(),
        assurance={"status": "complete", "checks": [
            {"check_id": name, "passed": True}
            for name in (
                "input_integrity", "trace_completeness", "dependency_lineage",
                "producer_accountability", "provenance_metadata", "epistemic_separation",
            )
        ]},
        trace_graph={
            "nodes": [
                {"node_id": "invoke", "kind": "module_execution",
                 "details": {"module_id": "module.a"}},
                {"node_id": "finding", "kind": "finding",
                 "details": {"producer_module": "module.a"}},
            ],
            "edges": [],
        },
        counters={"rounds": 1},
        budgets={"rounds": 1},
        reproducibility={
            "task_fingerprint": "a",
            "workspace_id": "w",
            "input_digest": "b",
        },
        integrity_ok=True,
        trace_completeness=1.0,
    )
    check = next(item for item in report["checks"] if item["check_id"] == "trace_graph_integrity")
    assert check["passed"] is False
    assert check["missing_producer_links"] == ["finding"]


def test_default_coordinator_exposes_integrated_architecture_validation(tmp_path):
    from ore_blackboard import BlackboardCoordinator, BlackboardTaskRequest
    from ore_blackboard.config import BlackboardPolicy, CycleBudgets

    coordinator = BlackboardCoordinator(
        repository_root=tmp_path,
        policy=BlackboardPolicy(
            budgets=CycleBudgets(
                max_rounds=5,
                max_workers=2,
                max_activations=32,
                max_module_calls=32,
                max_replans=1,
                max_retries=1,
                max_time_seconds=20.0,
            ),
        ),
    )
    result = coordinator.run(BlackboardTaskRequest(
        input="The boy opened the door.",
        goal="understand_sentence",
        task_id="area7-integrated-validation-smoke",
    ))

    report = result.architecture_validation
    assert report["schema"] == "ore.blackboard.architecture_validation.v1"
    assert report["summary"]["expected_operation_count"] == 32
    assert "BBA-030" in report["deferred_operations"]
    assert "BBA-030" not in result.operation_coverage
    checks = {item["check_id"]: item for item in report["checks"]}
    assert checks["operation_accounting"]["passed"] is True
    assert checks["required_specialist_path"]["passed"] is True
    assert checks["resource_budget_compliance"]["passed"] is True
    assert result.to_dict()["architecture_validation"]["schema"] == report["schema"]
