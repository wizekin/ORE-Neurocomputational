"""Integration tests for the native Point 24 recurrent-learning blackboard specialist."""
from types import SimpleNamespace

from ore_blackboard.contracts import BlackboardLayer, BlackboardTaskRequest, layer_for_field
from ore_blackboard.coordinator import BlackboardCoordinator
from ore_blackboard.specialists import CorrectiveLearningSpecialist
from ore_confirmation_bias import EvidenceItem as Point21EvidenceItem
from ore_confirmation_bias import EvidenceSource as Point21EvidenceSource
from ore_confirmation_bias import Hypothesis as Point21Hypothesis
from ore_confirmation_bias import Point21Request
from ore_contracts.module_protocol import ModuleStatus
from ore_corrective_learning import (
    ConflictDimension,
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
                "state": {
                    "semantic_hypotheses": [{
                        "finding_id": "semantic-conflict-001",
                        "evidence_conflict": True,
                        "evidence_assertion_status": "CONFLICTED",
                        "usg_feedback_requests": [{
                            "target_module": "ore.blackboard.lexical_specialist",
                            "feedback_kind": "MISSING_DISAMBIGUATING_CONTEXT",
                            "query": "bank",
                            "record_id": "meaning:bank-finance",
                            "reason": "Two lexical meanings remain without disambiguating context.",
                        }],
                    }],
                    "unresolved_questions": [{
                        "question_id": "question:bank-context",
                        "question": "Which sense of bank is intended?",
                        "resolved": False,
                        "status": "unresolved",
                    }],
                },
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
    assert finding["payload"]["result_status"] == "UNCERTAIN"
    assert finding["payload"]["latest_corrective_result"]["evidence_assessment"]["items"] == []
    assert finding["payload"]["blackboard_workspace_signals"]["measured_conflict_signal_count"] == 1
    assert finding["payload"]["blackboard_workspace_signals"]["persisted_feedback_request_count"] == 1
    assert finding["payload"]["blackboard_workspace_signals"]["unresolved_workspace_question_count"] == 1
    initial_conflict = finding["payload"]["episode"]["conflict_history"][0]
    assert initial_conflict["conflict_score"] == 1.0
    assert "MISSING_DISAMBIGUATING_CONTEXT: bank" in initial_conflict["missing_information"]
    assert "Which sense of bank is intended?" in initial_conflict["missing_information"]
    assert initial_conflict["status"] == "requires_investigation"


def test_corrective_history_has_a_separate_append_only_workspace_layer():
    """Correction history is not mixed into semantic hypotheses or ordinary questions."""
    workspace = WorkspaceState(
        workspace_id="workspace-point24-test",
        current_input="A sentence.",
        current_goal="understand",
    )

    assert "corrective_learning" in workspace.to_dict()
    assert layer_for_field("corrective_learning") == BlackboardLayer.VERIFICATION


def test_blackboard_point24_uses_explicit_point21_evidence_likelihoods():
    """A typed Point 21 observation flows through the existing adapter into Point 24, without promotion."""
    point21_request = Point21Request(
        claim_id="point21-semantic-disambiguation",
        claim="Which candidate meaning is better supported by the supplied context?",
        hypotheses=(
            Point21Hypothesis("old", "The familiar meaning.", 0.5),
            Point21Hypothesis("revised", "The contextually supported meaning.", 0.5),
        ),
        sources=(
            Point21EvidenceSource(
                source_id="independent-context-review",
                source_type="expert",
                reliability=0.95,
                diagnostic_value=0.90,
                independence_group="reviewer-group-1",
            ),
        ),
        evidence=(
            Point21EvidenceItem(
                evidence_id="point21-context-evidence-001",
                source_id="independent-context-review",
                content="The supplied context supports the revised meaning.",
                feature="semantic_context",
                likelihoods={"old": 0.10, "revised": 0.90},
                relevance=0.95,
                measurement_quality=0.90,
                direct_observation=True,
            ),
        ),
    )
    correction = CorrectionRequest(
        request_id="point24-context-correction",
        hypotheses=(
            KnowledgeHypothesis(
                hypothesis_id="old",
                statement="The familiar meaning.",
                prior=0.5,
                predictions={"reading-a": 0.8, "reading-b": 0.2},
                source="inferred",
            ),
            KnowledgeHypothesis(
                hypothesis_id="revised",
                statement="The contextually supported meaning.",
                prior=0.5,
                predictions={"reading-a": 0.2, "reading-b": 0.8},
                source="inferred",
            ),
        ),
        current_hypothesis_id="old",
        context="A supplied sentence and a separately supplied contextual review.",
    )
    request = RecurrentFeedbackRequest(
        request_id="blackboard-point21-to-point24",
        correction_request=correction,
        input_snapshot={"text": "The sentence containing an ambiguous word."},
        initial_interpretation={
            "interpretation_id": "old",
            "hypothesis_id": "old",
            "statement": "The familiar meaning.",
        },
        context={"domain": "language"},
        compatibility_dimensions=(
            ConflictDimension(
                dimension="semantic_selection",
                compatibility_score=0.0,
                source="explicit_integration_test_signal",
                affected_modules=("semantic_processor",),
                missing_information=("independent contextual evidence",),
            ),
        ),
        module_inputs={"point21_request": point21_request},
    )
    baseline_fingerprint = BlackboardTaskRequest(
        input="The sentence containing an ambiguous word.",
        goal="disambiguate the meaning",
        recurrent_feedback_request=request,
    ).request_fingerprint()
    changed_point21_request = Point21Request(
        claim_id="point21-semantic-disambiguation",
        claim="Which candidate meaning is better supported by the supplied context?",
        hypotheses=point21_request.hypotheses,
        sources=point21_request.sources,
        evidence=(
            Point21EvidenceItem(
                evidence_id="point21-context-evidence-001",
                source_id="independent-context-review",
                content="The supplied context supports the revised meaning.",
                feature="semantic_context",
                likelihoods={"old": 0.20, "revised": 0.80},
                relevance=0.95,
                measurement_quality=0.90,
                direct_observation=True,
            ),
        ),
    )
    changed_request = RecurrentFeedbackRequest(
        request_id=request.request_id,
        correction_request=request.correction_request,
        input_snapshot=request.input_snapshot,
        initial_interpretation=request.initial_interpretation,
        context=request.context,
        compatibility_dimensions=request.compatibility_dimensions,
        module_inputs={"point21_request": changed_point21_request},
    )
    changed_fingerprint = BlackboardTaskRequest(
        input="The sentence containing an ambiguous word.",
        goal="disambiguate the meaning",
        recurrent_feedback_request=changed_request,
    ).request_fingerprint()
    assert baseline_fingerprint != changed_fingerprint

    specialist = CorrectiveLearningSpecialist(
        controller=RecurrentFeedbackController(
            register_logger_annotations=False,
            auto_log=False,
        ),
    )

    result = specialist.execute(
        {
            "corrective_request": SimpleNamespace(payload={"request": request}),
            "workspace_snapshot": SimpleNamespace(payload={
                "state": {"semantic_hypotheses": []},
                "revision": 1,
            }),
        },
        SimpleNamespace(run_id="blackboard-point21-to-point24"),
    )

    assert result.status is ModuleStatus.SUCCESS
    payload = result.artifacts[0].payload["findings"][0]["payload"]
    corrective = payload["latest_corrective_result"]
    assert corrective["evidence_assessment"]["items"][0]["evidence_id"] == "point21-context-evidence-001"
    assert corrective["evidence_assessment"]["items"][0]["source_type"] == "expert"
    assert corrective["posterior_probabilities"]["revised"] > corrective["posterior_probabilities"]["old"]
    assert payload["diagnostics"]["evidence_count"] == 1
    assert any(
        item["module_id"] == "confirmation_bias" and item["status"] == "completed"
        for item in payload["diagnostics"]["module_invocations"]
    )
    assert payload["model_updated"] is False
    assert payload["knowledge_promoted"] is False
    assert payload["semantic_hypotheses_rewritten"] is False
    assert payload["result_status"] == "UNCERTAIN"
    assert payload["episode"]["correction_record"]["verification_status"] == "not_independently_verified"


def test_blackboard_coordinator_returns_point24_correction_episodes_to_caller():
    """Expose the persisted Point 24 episode through BlackboardTaskResult and its public dictionary."""
    request = BlackboardTaskRequest(
        input="A boy opened a door.",
        goal="understand the sentence",
        recurrent_feedback_request=make_recurrent_request(),
    )
    result = BlackboardCoordinator().run(request)

    module_id = "ore.blackboard.corrective_learning_specialist"
    assert module_id in result.module_results
    assert result.corrective_learning
    episode = result.corrective_learning[0]
    assert episode["result_status"] in {
        "NO_CORRECTION_NEEDED",
        "UNCERTAIN",
        "MAXIMUM_ITERATIONS_REACHED",
        "SUPPORTED_CORRECTION",
        "INDEPENDENTLY_VERIFIED",
    }
    assert episode["model_updated"] is False
    assert episode["knowledge_promoted"] is False
    assert episode["semantic_hypotheses_rewritten"] is False

    serialized = result.to_dict()
    assert serialized["corrective_learning"][0]["request_id"] == "blackboard-feedback-001"
    assert serialized["corrective_learning"][0]["operation_trace"][0]["operation_id"] == "RF-001"
    assert serialized["corrective_learning"][0]["operation_trace"][-1]["operation_id"] == "RF-014"


def test_point24_uses_injected_point7_memory_for_context_gaps_without_promoting_recall_to_evidence():
    """Contextual requests invoke Point 7 read-only recall; similar memories are not Bayesian evidence."""
    from ore_language_comprehension.point07 import Point7MemoryStore

    store = Point7MemoryStore(":memory:")
    store.add_episode("older-bank-task", {
        "event_core": {
            "text": "A bank account transfer was recorded by the financial institution.",
            "predicate": "transfer",
            "participants_and_roles": {"agent": "bank", "patient": "account"},
        },
        "relations": [{"subject": "bank", "predicate": "holds", "object": "account"}],
        "context": {"domain": "finance"},
        "trace_strength": 0.85,
        "confidence_by_component": [0.9],
        "source_provenance": ["reported"],
    })
    before = len(store.episodes())
    request = RecurrentFeedbackRequest(
        request_id="point24-bank-memory-recall",
        correction_request=CorrectionRequest(
            request_id="bank-memory-correction",
            hypotheses=(
                KnowledgeHypothesis("finance", "Bank refers to a financial institution.", 0.5),
                KnowledgeHypothesis("river", "Bank refers to a river edge.", 0.5),
            ),
            current_hypothesis_id="finance",
            context="A context-dependent lexical ambiguity.",
        ),
        input_snapshot={
            "task_id": "current-bank-task",
            "text": "The bank account transfer was recorded.",
        },
        initial_interpretation={
            "interpretation_id": "finance",
            "hypothesis_id": "finance",
            "statement": "Bank refers to a financial institution.",
        },
        context={"domain": "language", "goal": "disambiguate bank"},
    )
    specialist = CorrectiveLearningSpecialist(
        controller=RecurrentFeedbackController(
            register_logger_annotations=False,
            auto_log=False,
        ),
        memory_store=store,
    )
    result = specialist.execute(
        {
            "corrective_request": SimpleNamespace(payload={"request": request}),
            "workspace_snapshot": SimpleNamespace(payload={
                "state": {
                    "semantic_hypotheses": [{
                        "finding_id": "bank-semantic-gap",
                        "evidence_conflict": True,
                        "evidence_assertion_status": "CONFLICTED",
                        "usg_feedback_requests": [{
                            "target_module": "ore.blackboard.lexical_specialist",
                            "feedback_kind": "MISSING_DISAMBIGUATING_CONTEXT",
                            "query": "bank",
                            "record_id": "meaning:bank",
                            "reason": "The sentence lacks sufficient context to disambiguate bank.",
                        }],
                    }],
                    "unresolved_questions": [{
                        "question_id": "bank-context-question",
                        "question": "Which meaning of bank is intended?",
                        "resolved": False,
                    }],
                },
                "revision": 1,
            }),
        },
        SimpleNamespace(run_id="point24-bank-memory-run"),
    )

    assert result.status is ModuleStatus.SUCCESS
    payload = result.artifacts[0].payload["findings"][0]["payload"]
    assert payload["blackboard_workspace_signals"]["point7_store_available"] is True
    assert payload["blackboard_workspace_signals"]["point7_memory_query_generated"] is True
    assert payload["blackboard_workspace_signals"]["measured_conflict_signal_count"] == 1
    initial_conflict = payload["episode"]["conflict_history"][0]
    assert initial_conflict["conflict_type"] == "semantic_evidence_conflict"
    assert initial_conflict["missing_information"]
    retrieval = next(
        item for item in payload["diagnostics"]["module_invocations"]
        if item["module_id"] == "memory_retrieval"
    )
    assert retrieval["status"] == "completed"
    assert retrieval["diagnostics"]["recall_is_read_only"] is True
    assert retrieval["diagnostics"]["candidate_count"] >= 1
    assert retrieval["feedback_evidence"] == []
    assert payload["latest_corrective_result"]["evidence_assessment"]["items"] == []
    assert payload["result_status"] == "UNCERTAIN"
    assert len(store.episodes()) == before
    store.close()
