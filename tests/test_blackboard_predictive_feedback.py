from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ore_blackboard import (
    PredictiveCorrectiveLearningSpecialist,
    build_predictive_error_signals,
    default_specialists,
)
from ore_corrective_learning import (
    CorrectionRequest,
    KnowledgeHypothesis,
    RecurrentFeedbackRequest,
)


def make_n3(*, converged=True):
    return SimpleNamespace(
        sequence_id="visual-sequence-01",
        class_names=("a", "o", "<UNK>"),
        classwise_prediction_error=np.asarray(
            [[0.30, 0.0, -0.30], [0.01, -0.01, 0.0]],
            dtype=np.float32,
        ),
        feature_residuals=np.asarray(
            [[0.1, 0.0, 0.0, 0.0], [0.01, 0.0, 0.0, 0.0]],
            dtype=np.float32,
        ),
        candidates=[
            {"patch_id": "glyph-0", "top_candidate": "a"},
            {"patch_id": "glyph-1", "top_candidate": "o"},
        ],
        diagnostics={"valid": True, "converged": converged},
    )


def make_n4():
    return SimpleNamespace(
        sequence_id="visual-sequence-01",
        classwise_prediction_error=np.asarray(
            [[0.2, -0.1, 0.0], [0.01, 0.0, -0.01]],
            dtype=np.float32,
        ),
        attention_allocation=np.asarray([0.7, 0.3], dtype=np.float32),
        candidates=[
            {"patch_id": "glyph-0", "decision": "AMBIGUOUS"},
            {"patch_id": "glyph-1", "decision": "SELECT"},
        ],
        diagnostics={"valid": True, "converged": True},
    )


def make_request(signals):
    correction = CorrectionRequest(
        request_id="point24-predictive-bridge",
        hypotheses=(
            KnowledgeHypothesis("a", "The glyph is a.", 0.5),
            KnowledgeHypothesis("o", "The glyph is o.", 0.5),
        ),
        current_hypothesis_id="a",
        context="A visual recognition review.",
    )
    return RecurrentFeedbackRequest(
        request_id="point24-predictive-bridge",
        correction_request=correction,
        input_snapshot={"task_id": "visual-sequence-01", "text": "glyph sequence"},
        initial_interpretation={
            "interpretation_id": "a",
            "hypothesis_id": "a",
            "statement": "The glyph is a.",
        },
        context={"goal": "review visual recognition"},
        module_inputs={"predictive_error_signals": signals},
    )


def test_n3_n4_bridge_preserves_patch_level_prediction_errors_and_provenance():
    signals = build_predictive_error_signals(make_n3(), make_n4())

    assert len(signals) == 2
    first, second = signals
    assert first["patch_id"] == "glyph-0"
    assert first["source_schema"] == "ore.n3.recurrent_orthographic_prediction.v1"
    assert first["n4"]["source_schema"] == "ore.n4.attention_precision_gating.v1"
    assert first["n4"]["attention_allocation"] == pytest.approx(0.7)
    assert first["review_required"] is True
    assert second["review_required"] is False
    assert first["is_bayesian_evidence"] is False
    assert first["independent_observation_supplied"] is False
    assert first["requires_external_validation"] is True


def test_predictive_bridge_rejects_misaligned_or_nonfinite_upstream_results():
    n3 = make_n3()
    n4 = make_n4()
    n4.sequence_id = "different-sequence"
    with pytest.raises(ValueError, match="sequence_id"):
        build_predictive_error_signals(n3, n4)

    n3.classwise_prediction_error[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_predictive_error_signals(n3)


def test_point24_routes_high_predictive_error_as_review_gap_not_bayesian_evidence():
    signals = build_predictive_error_signals(make_n3(), make_n4())
    request = make_request(signals)
    specialist = PredictiveCorrectiveLearningSpecialist()

    enriched, diagnostics = specialist._enrich_request_from_workspace(
        request,
        {"state": {"semantic_hypotheses": [], "unresolved_questions": []}},
    )

    predictive = [
        item for item in enriched.compatibility_dimensions
        if item.dimension == "predictive_processing_error"
    ]
    assert len(predictive) == 1
    assert enriched.force_review is True
    assert diagnostics["predictive_error_signal_count"] == 2
    assert diagnostics["predictive_error_review_count"] == 1
    assert diagnostics["predictive_error_is_bayesian_evidence"] is False
    assert predictive[0].compatibility_score is None
    assert predictive[0].missing_information
    assert predictive[0].details["is_bayesian_evidence"] is False
    assert predictive[0].details["requires_external_validation"] is True
    assert enriched.correction_request.evidence == ()


def test_point24_ignores_untrusted_predictive_signal_shapes():
    request = make_request([{
        "schema": "ore.blackboard.predictive_error.v1",
        "signal_id": "bad-signal",
        "sequence_id": "visual-sequence-01",
        "source_module": "untrusted.module",
        "source_schema": "unknown.schema",
        "error_metrics": {"error": 0.9},
        "review_required": True,
    }])
    _, diagnostics = PredictiveCorrectiveLearningSpecialist()._enrich_request_from_workspace(
        request,
        {"state": {"semantic_hypotheses": [], "unresolved_questions": []}},
    )

    assert diagnostics["predictive_error_signal_count"] == 0
    assert diagnostics["predictive_error_review_count"] == 0
    assert diagnostics["predictive_error_ignored"] == [
        "signal:0:invalid_schema_or_provenance"
    ]


def test_default_blackboard_uses_predictive_corrective_learning_adapter():
    modules = default_specialists()
    corrective = next(
        item for item in modules
        if item.module_id == "ore.blackboard.corrective_learning_specialist"
    )
    assert isinstance(corrective, PredictiveCorrectiveLearningSpecialist)
