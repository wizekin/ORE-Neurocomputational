"""Integration tests for the native Point 24 recurrent-learning blackboard specialist."""
from types import SimpleNamespace

from ore_blackboard.contracts import BlackboardLayer, BlackboardTaskRequest, layer_for_field
from ore_blackboard.specialists import CorrectiveLearningSpecialist
from ore_contracts.module_protocol import ModuleStatus
from ore_corrective_learning import (
    CorrectionRequest,
    KnowledgeHypothesis,
    RecurrentFeedbackController,
    RecurrentFeedbackRequest,
)
from ore_workspace.models import WorkspaceState


def make_recurrent_request() -> RecurrentFeedbackRequest:
    """Create one explicit candidate without inventing observations or evidence."""
    correction = CorrectionRequest(
        request_id="blackboard-correction-001",
        hypotheses=(
            KnowledgeHypothesis(
                hypothesis_id="candidate-a",
                statement="The supplied interpretation remains the current candidate.",
                prior=1.0,
                source="reported",
            ),
        ),
        current_hypothesis_id="candidate-a",
        context="typed blackboard integration test",
    )
    return RecurrentFeedbackRequest(
        request_id="blackboard-feedback-001",
        correction_request=correction,
        input_snapshot={"text": "The supplied interpretation."},
        initial_interpretation={
            "interpretation_id": "candidate-a",
            "hypothesis_id": "candidate-a",
            "statement": "The supplied interpretation remains the current candidate.",
        },
        context={"domain": "test"},
    )


def test_task_request_requires_point24_capability_for_typed_recurrent_request():
    """The Point 24 specialist becomes mandatory only for an explicit typed request."""
    request = BlackboardTaskRequest(
        input="A caller supplied one candidate.",
        goal="retain a corrective-learning report",
        recurrent_feedback_request=make_recurrent_request(),
    )

    assert "cognition.corrective_learning" in request.required_capabilities
    assert "cognition.corrective_learning" not in request.optional_capabilities
    assert request.request_fingerprint()


def test_corrective_specialist_runs_native_controller_and_publishes_separate_report():
    """The real controller runs its 14 operations without rewriting semantic hypotheses."""
    controller = RecurrentFeedbackController(
        register_logger_annotations=False,
        auto_log=False,
    )
    specialist = CorrectiveLearningSpecialist(controller=controller)
    result = specialist.execute(
        {
            "corrective_request": SimpleNamespace(payload={"request": make_recurrent_request()}),
            "workspace_snapshot": SimpleNamespace(payload={
                "state": {"semantic_hypotheses": []},
                "revision": 1,
            }),
        },
        SimpleNamespace(run_id="blackboard-point24-run"),
    )

    assert result.status is ModuleStatus.SUCCESS
    assert result.diagnostics["processor"] == "ore_corrective_learning.RecurrentFeedbackController"
    assert result.diagnostics["operation_count"] == 14
    finding = result.artifacts[0].payload["findings"][0]
    assert finding["field"] == "corrective_learning"
    assert finding["payload"]["model_updated"] is False
    assert finding["payload"]["knowledge_promoted"] is False
    assert finding["payload"]["semantic_hypotheses_rewritten"] is False
    assert finding["payload"]["operation_trace"][0]["operation_id"] == "RF-001"
    assert finding["payload"]["operation_trace"][-1]["operation_id"] == "RF-014"


def test_corrective_history_has_a_separate_append_only_workspace_layer():
    """Correction history is not mixed into semantic hypotheses or ordinary questions."""
    workspace = WorkspaceState(
        workspace_id="workspace-point24-test",
        current_input="A sentence.",
        current_goal="understand",
    )

    assert "corrective_learning" in workspace.to_dict()
    assert layer_for_field("corrective_learning") == BlackboardLayer.VERIFICATION
