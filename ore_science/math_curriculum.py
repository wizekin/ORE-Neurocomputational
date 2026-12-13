"""Traceability registry from ORE mathematics curriculum M0-M7 to repository code.

Statuses describe implementation evidence, not learner mastery or scientific validity.
SPECIALIZED means the mathematical operation exists inside a domain algorithm but is
not presented as a general-purpose teaching primitive. NOT_VERIFIED means this
registry does not claim an implementation; it is not proof that no equivalent code
exists elsewhere in the repository.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "IMPLEMENTATION_STATUSES",
    "LEARNING_STATUSES",
    "MathTopic",
    "MathModule",
    "MATH_MODULES",
    "get_module",
    "validate_registry",
    "audit_repository",
]

IMPLEMENTATION_STATUSES: Final[frozenset[str]] = frozenset({
    "IMPLEMENTED", "SPECIALIZED", "PARTIAL", "NOT_VERIFIED",
})
LEARNING_STATUSES: Final[frozenset[str]] = frozenset({
    "INTRODUCTORY_COVERAGE", "PARTIALLY_STUDIED", "IN_PROGRESS_THROUGH_LESSON_1_16",
    "NOT_ESTABLISHED_IN_ATTACHED_LOG",
})


@dataclass(frozen=True, slots=True)
class MathTopic:
    """One mathematical concept and its code-evidence mapping."""

    topic_id: str
    title: str
    implementation_status: str
    evidence_paths: tuple[str, ...]
    note: str


@dataclass(frozen=True, slots=True)
class MathModule:
    """One M0-M7 module from the curriculum."""

    module_id: str
    title: str
    learning_status: str
    topics: tuple[MathTopic, ...]
    learning_note: str


MATH_MODULES: Final[tuple[MathModule, ...]] = (
    MathModule("M0", "Quantities", "INTRODUCTORY_COVERAGE", (
        MathTopic("M0-01", "Fractions, decimals, negative numbers, ratios, percentages, and averages",
                  "PARTIAL", ("ore_science/units.py", "ore_temporal/functional.py"),
                  "These operations occur across packages; a complete reusable arithmetic foundation is not established."),
        MathTopic("M0-02", "Units, dimensions, conversions, and dimensional consistency",
                  "IMPLEMENTED", ("ore_science/units.py", "ore_science/contracts.py"),
                  "Typed quantities, unit conversion, dimension vectors, and dimensional-homogeneity checks exist."),
    ), "The attached learning record documents introductory M0 material."),
    MathModule("M1", "Algebra and functions", "INTRODUCTORY_COVERAGE", (
        MathTopic("M1-01", "Variables, expressions, equations, and typed formulas",
                  "SPECIALIZED", ("ore_formal_reasoning/ir.py", "ore_science/contracts.py"),
                  "Typed variables and formula representations exist; a general symbolic algebra simplifier is not established."),
        MathTopic("M1-02", "Functions, graphs, logarithms, exponentials, and sequences",
                  "SPECIALIZED", ("ore_learning/nn.py", "ore_temporal/functional.py", "ore_bayesian_causal/math_ops.py"),
                  "Functions and these operations are used in domain-specific algorithms; a unified algebra/function layer is not established."),
    ), "The attached learning record documents introductory M1 material."),
    MathModule("M2", "Logic and relations", "PARTIALLY_STUDIED", (
        MathTopic("M2-01", "Sets, predicates, logical connectives, quantifiers, and rules",
                  "SPECIALIZED", ("ore_formal_reasoning/ir.py", "ore_formal_reasoning/datalog.py"),
                  "The formal IR represents predicates, connectives, quantified formulas, and rules; Datalog executes facts and rules. A complete reusable set-algebra layer is not established."),
        MathTopic("M2-02", "Relations, typed graphs, trees, and directed structures",
                  "IMPLEMENTED", ("ore_graph_intelligence/projection/typed_graph.py", "ore_graph_intelligence/gnn/gcn.py"),
                  "Typed directed relations and graph computation exist; this does not by itself establish a complete set-algebra curriculum."),
    ), "Set concepts were introduced in the attached lessons; wider M2 study remains."),
    MathModule("M3", "Vectors and matrices", "NOT_ESTABLISHED_IN_ATTACHED_LOG", (
        MathTopic("M3-01", "Vectors, matrix multiplication, and linear transformations",
                  "SPECIALIZED", ("ore_learning/nn.py", "ore_graph_intelligence/gnn/gcn.py"),
                  "Vector and matrix operations are used in neural and graph algorithms."),
        MathTopic("M3-02", "Dot products, norms, distances, projections, and matrix decompositions",
                  "SPECIALIZED", ("ore_hacol/randomized_linalg.py", "ore_varied_contexts/functional.py", "ore_science/adapters/geometric.py"),
                  "Norms, feature distances, geometric transforms, randomized projections, and SVD exist in specialist code."),
    ), "The attached learning record does not establish systematic M3 study."),
    MathModule("M4", "Probability and statistics", "IN_PROGRESS_THROUGH_LESSON_1_16", (
        MathTopic("M4-01", "Events, distributions, conditional probability, and Bayes' rule",
                  "IMPLEMENTED", ("ore_bayesian_causal/math_ops.py", "ore_bayesian_causal/functional.py"),
                  "Distribution validation, Bayesian updating, and probabilistic inference are implemented."),
        MathTopic("M4-02", "Expected value, variance, standard deviation, sampling, and z-scores",
                  "IMPLEMENTED", ("ore_temporal/functional.py", "ore_bayesian_causal/math_ops.py", "ore_corrective_learning/functional.py", "ore_science/statistics.py"),
                  "Expected-value operations already existed in specialist learning code; reusable expectation, variance, standard-deviation, and z-score helpers are added in this change."),
        MathTopic("M4-03", "Normal cumulative probability and empirical-rule intervals",
                  "IMPLEMENTED", ("ore_science/statistics.py",),
                  "A reusable normal CDF, normal interval probability, and 68-95-99.7 reference interval API is added in this change."),
        MathTopic("M4-04", "Chebyshev bounds, including asymmetric intervals",
                  "IMPLEMENTED", ("ore_science/statistics.py",),
                  "A reusable Chebyshev lower-bound operation uses the narrower side of an asymmetric interval."),
        MathTopic("M4-05", "Correlation, calibration, and distinction from causation",
                  "SPECIALIZED", ("ore_temporal/functional.py", "ore_bayesian_causal/math_ops.py", "ore_learning/monitoring/calibration.py"),
                  "Lagged correlation, calibration metrics, and causal analysis exist in separate specialist modules."),
    ), "The attached learning record documents progress through Lesson 1.16, Chebyshev's inequality."),
    MathModule("M5", "Change over time", "NOT_ESTABLISHED_IN_ATTACHED_LOG", (
        MathTopic("M5-01", "Rates of change, derivatives, and differential equations",
                  "SPECIALIZED", ("ore_temporal/functional.py", "ore_temporal/solvers/solver.py"),
                  "Numerical vector fields and membrane derivatives are implemented; a general symbolic calculus engine is not established."),
        MathTopic("M5-02", "Numerical integration and differential-equation solvers",
                  "IMPLEMENTED", ("ore_temporal/functional.py", "ore_temporal/solvers/solver.py", "ore_science/adapters/numerical.py"),
                  "Euler, Runge-Kutta, and Crank-Nicolson numerical methods are implemented."),
    ), "The attached learning record does not establish systematic M5 study."),
    MathModule("M6", "Information and optimization", "NOT_ESTABLISHED_IN_ATTACHED_LOG", (
        MathTopic("M6-01", "Entropy, information gain, and divergence",
                  "IMPLEMENTED", ("ore_bayesian_causal/math_ops.py", "ore_bayesian_causal/functional.py"),
                  "Shannon entropy, KL/JS divergence, and expected information gain are implemented."),
        MathTopic("M6-02", "Loss functions and gradient-based learning",
                  "IMPLEMENTED", ("ore_learning/functional.py", "ore_learning/nn.py"),
                  "Loss metrics and gradient-based updates/backpropagation exist in learning components."),
        MathTopic("M6-03", "Constrained and combinatorial optimization",
                  "SPECIALIZED", ("ore_learning/optimization/solvers.py", "ore_hacol/optimization.py", "ore_rl/constrained.py"),
                  "QUBO, assignment, simulated-annealing, and Lagrangian constraint methods exist in specialist packages."),
    ), "The attached learning record does not establish systematic M6 study."),
    MathModule("M7", "Advanced structures", "NOT_ESTABLISHED_IN_ATTACHED_LOG", (
        MathTopic("M7-01", "Markov models and causal graphs",
                  "IMPLEMENTED", ("ore_bayesian_causal/math_ops.py", "ore_bayesian_causal/functional.py"),
                  "HMM filtering/smoothing/Viterbi and causal-DAG/intervention operations are implemented."),
        MathTopic("M7-02", "Numerical stability and randomized numerical methods",
                  "IMPLEMENTED", ("ore_hacol/precision.py", "ore_hacol/randomized_linalg.py"),
                  "Condition-aware precision, iterative refinement, randomized SVD, and sketched least squares exist."),
        MathTopic("M7-03", "Cryptographic ideas and verifiable operations",
                  "IMPLEMENTED", ("ore_security/crypto.py", "ore_security/fhe/paillier.py"),
                  "Cryptographic primitives and additive homomorphic encryption are represented."),
        MathTopic("M7-04", "Algorithmic complexity and computational scaling",
                  "NOT_VERIFIED", (),
                  "This registry does not claim a dedicated reusable complexity-analysis layer."),
    ), "The attached learning record does not establish systematic M7 study."),
)


def validate_registry() -> None:
    """Raise ValueError if module/topic IDs or declared statuses are invalid."""
    module_ids = tuple(module.module_id for module in MATH_MODULES)
    if module_ids != tuple(f"M{index}" for index in range(8)):
        raise ValueError("mathematics modules must be ordered exactly M0 through M7")
    topic_ids: set[str] = set()
    for module in MATH_MODULES:
        if module.learning_status not in LEARNING_STATUSES:
            raise ValueError(f"invalid learning status in {module.module_id}: {module.learning_status}")
        for topic in module.topics:
            if topic.topic_id in topic_ids:
                raise ValueError(f"duplicate topic ID: {topic.topic_id}")
            topic_ids.add(topic.topic_id)
            if topic.implementation_status not in IMPLEMENTATION_STATUSES:
                raise ValueError(f"invalid implementation status for {topic.topic_id}")
            if topic.implementation_status != "NOT_VERIFIED" and not topic.evidence_paths:
                raise ValueError(f"{topic.topic_id} needs at least one evidence path")


def get_module(module_id: str) -> MathModule:
    """Return one M0-M7 module by its stable identifier."""
    normalized = module_id.strip().upper()
    for module in MATH_MODULES:
        if module.module_id == normalized:
            return module
    raise KeyError(f"unknown mathematics module: {module_id!r}")


def audit_repository(root: str | Path | None = None) -> dict[str, object]:
    """Check all declared implementation paths against a repository checkout.

    By default, the root is inferred from this file's location. Missing evidence paths
    are reported explicitly; they do not silently change a topic's declared status.
    """
    validate_registry()
    repository_root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    module_reports: list[dict[str, object]] = []
    missing: list[str] = []
    topic_count = 0
    status_counts = {status: 0 for status in sorted(IMPLEMENTATION_STATUSES)}
    for module in MATH_MODULES:
        topics: list[dict[str, object]] = []
        for topic in module.topics:
            topic_count += 1
            status_counts[topic.implementation_status] += 1
            absent = [path for path in topic.evidence_paths if not (repository_root / path).is_file()]
            missing.extend(absent)
            topics.append({
                "topic_id": topic.topic_id,
                "title": topic.title,
                "implementation_status": topic.implementation_status,
                "evidence_paths": list(topic.evidence_paths),
                "missing_evidence_paths": absent,
                "note": topic.note,
            })
        module_reports.append({
            "module_id": module.module_id,
            "title": module.title,
            "learning_status": module.learning_status,
            "learning_note": module.learning_note,
            "topics": topics,
        })
    return {
        "registry_version": "1.0.0",
        "module_count": len(MATH_MODULES),
        "topic_count": topic_count,
        "implementation_status_counts": status_counts,
        "missing_evidence_paths": sorted(set(missing)),
        "valid": not missing,
        "modules": module_reports,
    }


validate_registry()
