from __future__ import annotations

from pathlib import Path

from ore_science.math_curriculum import (
    IMPLEMENTATION_STATUSES,
    MATH_MODULES,
    audit_repository,
    get_module,
    validate_registry,
)


def test_registry_has_ordered_m0_through_m7_modules():
    validate_registry()
    assert [module.module_id for module in MATH_MODULES] == [f"M{i}" for i in range(8)]


def test_topic_ids_are_unique_and_statuses_are_explicit():
    topic_ids = [topic.topic_id for module in MATH_MODULES for topic in module.topics]
    assert len(topic_ids) == len(set(topic_ids))
    assert all(topic.implementation_status in IMPLEMENTATION_STATUSES
               for module in MATH_MODULES for topic in module.topics)


def test_m4_records_progress_and_recently_closed_statistical_gaps():
    module = get_module("M4")
    assert module.learning_status == "IN_PROGRESS_THROUGH_LESSON_1_16"
    titles = " ".join(topic.title.lower() for topic in module.topics)
    assert "normal cumulative probability" in titles
    assert "chebyshev" in titles


def test_audit_reports_existing_and_missing_evidence_paths(tmp_path: Path):
    paths = {
        path
        for module in MATH_MODULES
        for topic in module.topics
        for path in topic.evidence_paths
    }
    for relative in paths:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("test fixture", encoding="utf-8")

    complete = audit_repository(tmp_path)
    assert complete["valid"] is True
    assert complete["module_count"] == 8
    assert complete["topic_count"] >= 15

    missing_path = next(iter(paths))
    (tmp_path / missing_path).unlink()
    incomplete = audit_repository(tmp_path)
    assert incomplete["valid"] is False
    assert missing_path in incomplete["missing_evidence_paths"]
