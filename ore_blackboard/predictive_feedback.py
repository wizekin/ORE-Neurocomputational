"""Bridge N3/N4 predictive mismatch signals into bounded Point 24 review.

The bridge preserves model-internal prediction errors as diagnostics. They can
trigger investigation, but they are never treated as independent observations,
Bayesian likelihoods, or verified evidence.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .contracts import sha256_json
from .specialists import CorrectiveLearningSpecialist


def build_predictive_error_signals(
    n3_result: Any,
    n4_result: Any | None = None,
    *,
    review_threshold: float = 0.15,
) -> tuple[dict[str, Any], ...]:
    """Convert native N3/N4 result arrays into compact, source-linked signals.

    One signal is emitted per already-segmented patch. N3 classwise divergence
    and feature residuals are summarized without inventing a ground-truth label.
    Optional N4 attention-conditioned errors are kept as a separate metric.
    """
    if not math.isfinite(float(review_threshold)) or review_threshold < 0:
        raise ValueError("review_threshold must be finite and non-negative")
    sequence_id = str(getattr(n3_result, "sequence_id", "") or "")
    if not sequence_id:
        raise ValueError("N3 result must expose a non-empty sequence_id")

    class_error = np.asarray(getattr(n3_result, "classwise_prediction_error", None), dtype=float)
    feature_residuals = np.asarray(getattr(n3_result, "feature_residuals", None), dtype=float)
    if class_error.ndim != 2 or feature_residuals.ndim != 2:
        raise ValueError("N3 classwise_prediction_error and feature_residuals must be 2-D arrays")
    if class_error.shape[0] != feature_residuals.shape[0]:
        raise ValueError("N3 prediction-error and feature-residual rows must align")
    if not np.isfinite(class_error).all() or not np.isfinite(feature_residuals).all():
        raise ValueError("N3 prediction-error arrays must contain only finite values")

    class_names = tuple(str(item) for item in getattr(n3_result, "class_names", ()))
    if class_names and len(class_names) != class_error.shape[1]:
        raise ValueError("N3 class_names must align with prediction-error columns")
    candidates = tuple(getattr(n3_result, "candidates", ()) or ())
    n3_diagnostics = dict(getattr(n3_result, "diagnostics", {}) or {})
    n3_valid = bool(n3_diagnostics.get("valid", False))
    n3_converged = bool(n3_diagnostics.get("converged", False))

    n4_error = None
    n4_diagnostics: dict[str, Any] = {}
    n4_candidates: tuple[Any, ...] = ()
    if n4_result is not None:
        n4_sequence = str(getattr(n4_result, "sequence_id", "") or "")
        if n4_sequence != sequence_id:
            raise ValueError("N4 result sequence_id must match the N3 result")
        n4_error = np.asarray(getattr(n4_result, "classwise_prediction_error", None), dtype=float)
        if n4_error.shape != class_error.shape:
            raise ValueError("N4 classwise prediction-error shape must match N3")
        if not np.isfinite(n4_error).all():
            raise ValueError("N4 prediction-error array must contain only finite values")
        n4_diagnostics = dict(getattr(n4_result, "diagnostics", {}) or {})
        n4_candidates = tuple(getattr(n4_result, "candidates", ()) or ())

    signals: list[dict[str, Any]] = []
    for index in range(class_error.shape[0]):
        n3_row = class_error[index]
        residual_row = feature_residuals[index]
        metrics: dict[str, float] = {
            "n3_mean_absolute_classwise_error": float(np.mean(np.abs(n3_row))),
            "n3_max_absolute_classwise_error": float(np.max(np.abs(n3_row))),
            "n3_feature_residual_l2": float(np.linalg.norm(residual_row)),
        }
        if n4_error is not None:
            n4_row = n4_error[index]
            metrics["n4_mean_absolute_classwise_error"] = float(np.mean(np.abs(n4_row)))
            metrics["n4_max_absolute_classwise_error"] = float(np.max(np.abs(n4_row)))

        n3_candidate = candidates[index] if index < len(candidates) and isinstance(candidates[index], Mapping) else {}
        n4_candidate = n4_candidates[index] if index < len(n4_candidates) and isinstance(n4_candidates[index], Mapping) else {}
        patch_id = str(n3_candidate.get("patch_id") or f"position:{index}")
        magnitude = max(
            metrics["n3_mean_absolute_classwise_error"],
            metrics["n3_feature_residual_l2"],
            metrics.get("n4_mean_absolute_classwise_error", 0.0),
        )
        n4_valid = bool(n4_diagnostics.get("valid", True)) if n4_result is not None else True
        n4_converged = bool(n4_diagnostics.get("converged", True)) if n4_result is not None else True
        review_required = (
            not n3_valid or not n3_converged or not n4_valid or not n4_converged
            or magnitude >= float(review_threshold)
        )
        signal = {
            "schema": "ore.blackboard.predictive_error.v1",
            "sequence_id": sequence_id,
            "patch_id": patch_id,
            "position": index,
            "source_module": "ore_n3.N3Processor",
            "source_pipeline": "ORE N3 recurrent orthographic prediction and error",
            "source_schema": "ore.n3.recurrent_orthographic_prediction.v1",
            "class_names": list(class_names),
            "n3_classwise_prediction_error": [float(item) for item in n3_row],
            "n3_feature_residual_l2": metrics["n3_feature_residual_l2"],
            "n3_candidate": dict(n3_candidate),
            "n3_valid": n3_valid,
            "n3_converged": n3_converged,
            "error_metrics": metrics,
            "review_threshold": float(review_threshold),
            "review_required": review_required,
            "n4": None,
            "evidence_kind": "model_internal_prediction_error",
            "is_bayesian_evidence": False,
            "independent_observation_supplied": False,
            "requires_external_validation": True,
        }
        if n4_result is not None:
            signal["n4"] = {
                "source_module": "ore_n4.N4Processor",
                "source_schema": "ore.n4.attention_precision_gating.v1",
                "classwise_prediction_error": [float(item) for item in n4_error[index]],
                "candidate": dict(n4_candidate),
                "valid": n4_valid,
                "converged": n4_converged,
                "attention_allocation": (
                    float(np.asarray(getattr(n4_result, "attention_allocation"))[index])
                    if getattr(n4_result, "attention_allocation", None) is not None else None
                ),
            }
        signal["signal_id"] = "prediction-error:" + sha256_json({
            "sequence_id": sequence_id,
            "patch_id": patch_id,
            "source_schema": signal["source_schema"],
            "error_metrics": metrics,
        })[:24]
        signals.append(signal)
    return tuple(signals)


class PredictiveCorrectiveLearningSpecialist(CorrectiveLearningSpecialist):
    """Extend Point 24 with source-validated N3/N4 error-to-review routing."""

    def _enrich_request_from_workspace(self, request: Any, snapshot: Mapping[str, Any]):
        """Add model-error review dimensions without treating residuals as evidence."""
        from dataclasses import replace

        from ore_corrective_learning import ConflictDimension

        enriched, diagnostics = super()._enrich_request_from_workspace(request, snapshot)
        raw_signals = request.module_inputs.get("predictive_error_signals", ())
        if isinstance(raw_signals, Mapping):
            raw_signals = (raw_signals,)
        if not isinstance(raw_signals, (list, tuple)):
            raw_signals = ()

        dimensions = list(enriched.compatibility_dimensions)
        accepted: list[str] = []
        ignored: list[str] = []
        review_count = 0
        for index, signal in enumerate(raw_signals):
            if not isinstance(signal, Mapping):
                ignored.append(f"signal:{index}:not_a_mapping")
                continue
            signal_id = str(signal.get("signal_id", "")).strip()
            sequence_id = str(signal.get("sequence_id", "")).strip()
            source_schema = str(signal.get("source_schema", "")).strip()
            source_module = str(signal.get("source_module", "")).strip()
            metrics = signal.get("error_metrics")
            if (
                signal.get("schema") != "ore.blackboard.predictive_error.v1"
                or not signal_id or not sequence_id
                or source_schema not in {
                    "ore.n3.recurrent_orthographic_prediction.v1",
                    "ore.n4.attention_precision_gating.v1",
                }
                or source_module not in {"ore_n3.N3Processor", "ore_n4.N4Processor"}
                or not isinstance(metrics, Mapping)
            ):
                ignored.append(f"signal:{index}:invalid_schema_or_provenance")
                continue
            numeric_metrics: dict[str, float] = {}
            valid_metrics = True
            for key, value in metrics.items():
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    valid_metrics = False
                    break
                if not math.isfinite(number) or number < 0:
                    valid_metrics = False
                    break
                numeric_metrics[str(key)] = number
            if not valid_metrics or not numeric_metrics:
                ignored.append(f"{signal_id}:invalid_error_metrics")
                continue
            accepted.append(signal_id)
            if not bool(signal.get("review_required", False)):
                continue
            review_count += 1
            dimensions.append(ConflictDimension(
                dimension="predictive_processing_error",
                compatibility_score=None,
                weight=1.0,
                source=f"{source_module}:{signal_id}",
                affected_nodes=(str(signal.get("patch_id") or signal_id),),
                affected_modules=("ore_n3", "ore_n4", "ore_n6", "ore.blackboard.semantic_specialist"),
                missing_information=(
                    "independent visual label or externally observed outcome needed to assess this model-internal prediction error",
                ),
                details={
                    "signal_id": signal_id,
                    "sequence_id": sequence_id,
                    "patch_id": signal.get("patch_id"),
                    "position": signal.get("position"),
                    "source_module": source_module,
                    "source_schema": source_schema,
                    "error_metrics": numeric_metrics,
                    "n3_valid": signal.get("n3_valid"),
                    "n3_converged": signal.get("n3_converged"),
                    "n4": dict(signal["n4"]) if isinstance(signal.get("n4"), Mapping) else None,
                    "evidence_kind": "model_internal_prediction_error",
                    "is_bayesian_evidence": False,
                    "independent_observation_supplied": False,
                    "requires_external_validation": True,
                },
            ))

        updated = replace(
            enriched,
            compatibility_dimensions=tuple(dimensions),
            force_review=bool(enriched.force_review or review_count),
        )
        return updated, {
            **diagnostics,
            "predictive_error_signal_count": len(accepted),
            "predictive_error_review_count": review_count,
            "predictive_error_ignored": ignored,
            "predictive_error_is_bayesian_evidence": False,
            "predictive_error_forces_review": bool(review_count),
        }


__all__ = [
    "PredictiveCorrectiveLearningSpecialist",
    "build_predictive_error_signals",
]
