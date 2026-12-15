"""Area 3 tests: memory activation, working-memory lifecycle and cognitive context."""
from types import SimpleNamespace

from ore_blackboard.specialists import MemorySpecialist, SemanticSpecialist
from ore_language_comprehension.point07 import Point7MemoryStore
from ore_memory_integration import MemoryIntegrationConfig


def _store():
    store = Point7MemoryStore(":memory:")
    store.add_episode("prior-sequence", {
        "event_core": {
            "predicate": "adopted",
            "participants_and_roles": {"agent": "Lina", "patient": "puppy"},
            "outcome": "puppy joined household",
        },
        "context": {"place": "animal shelter", "recency_score": 0.8},
        "time": 100.0,
        "trace_strength": 0.9,
        "confidence_by_component": [0.9, 0.95],
        "source_provenance": ["witnessed"],
        "source_reference": "prior observation",
        "relations": [{"subject": "Lina", "predicate": "adopted", "object": "puppy"}],
    })
    store.add_semantic_candidate({
        "claim": "Dogs are mammals",
        "claim_key": "dogs_mammals",
        "confidence": 0.96,
        "source": "verified biology source",
        "provenance": {"source": "verified_reference"},
    }, verified=True)
    store.add_semantic_candidate({
        "claim": "All puppies are adopted in shelters",
        "claim_key": "puppies_adopted_in_shelters",
        "confidence": 0.65,
        "source": "unverified suggestion",
        "provenance": {"source": "unverified"},
    }, verified=False)
    return store


def _inputs(state, text="Lina adopted a puppy at an animal shelter"):
    root = {
        "text": text,
        "task_id": "current-sequence",
        "goal": "recall adoption event",
        "tokens": [{"token": item} for item in text.split()],
    }
    return {
        "input_root": SimpleNamespace(payload=root),
        "workspace_snapshot": SimpleNamespace(payload={
            "workspace_id": "workspace-area3",
            "revision": 1,
            "state": state,
        }),
    }


def test_memory_specialist_publishes_bounded_working_memory_references():
    store = _store()
    specialist = MemorySpecialist(
        memory_store=store,
        config=MemoryIntegrationConfig(max_retrieval_items=8, max_active_memories=1),
    )
    try:
        result = specialist.execute(
            _inputs({
                "semantic_hypotheses": [],
                "unresolved_questions": [],
                "working_memory": {},
                "retrieved_memories": [],
            }),
            SimpleNamespace(run_id="run-area3", task_id="current-sequence"),
        )
        assert result.status.value == "success"
        findings = result.artifacts[0].payload["findings"]
        retrieved = [item for item in findings if item["field"] == "retrieved_memories"]
        active = [item for item in findings if item["field"] == "working_memory"]
        assert retrieved
        assert active
        assert sum(bool(item["payload"]["is_active"]) for item in active) <= 1
        assert all(item["payload"]["memory_id"] for item in active)
        assert result.diagnostics["working_memory_capacity"] == 1
    finally:
        store.close()


def test_memory_specialist_deactivates_stale_point7_references_without_deleting_memory():
    store = _store()
    specialist = MemorySpecialist(
        memory_store=store,
        config=MemoryIntegrationConfig(max_retrieval_items=1, max_active_memories=1),
    )
    stale_id = "old-memory-id"
    try:
        result = specialist.execute(
            _inputs({
                "semantic_hypotheses": [],
                "unresolved_questions": [],
                "retrieved_memories": [],
                "working_memory": {
                    f"point7:{stale_id}": {
                        "memory_id": stale_id,
                        "memory_type": "episodic",
                        "is_active": True,
                    },
                },
            }, text="unrelated words with no stored match"),
            SimpleNamespace(run_id="run-area3-2", task_id="current-sequence"),
        )
        changes = [
            item for item in result.artifacts[0].payload["findings"]
            if item["field"] == "working_memory"
        ]
        assert any(
            item["payload"].get("memory_id") == stale_id
            and item["payload"].get("is_active") is False
            for item in changes
        )
        assert store.episodes()
    finally:
        store.close()


def test_semantic_memory_context_keeps_episodic_verified_and_pending_separate():
    context = SemanticSpecialist._memory_context({
        "working_memory": {
            "point7:episode-1": {"memory_id": "episode-1", "is_active": True},
            "point7:semantic-1": {"memory_id": "semantic-1", "is_active": True},
            "point7:semantic-2": {"memory_id": "semantic-2", "is_active": True},
        },
        "retrieved_memories": [
            {
                "memory_id": "episode-1",
                "memory_type": "episodic",
                "content": {"event": "Lina adopted a puppy"},
                "verification_status": "stored_episode",
                "source_reference": "observation-1",
            },
            {
                "memory_id": "semantic-1",
                "memory_type": "semantic",
                "content": {"claim": "Dogs are mammals"},
                "verification_status": "verified",
                "source_reference": "biology-reference",
            },
            {
                "memory_id": "semantic-2",
                "memory_type": "semantic",
                "content": {"claim": "All puppies are adopted in shelters"},
                "verification_status": "pending_verification",
                "source_reference": "unverified",
            },
        ],
    })
    assert [item["memory_id"] for item in context["episodic_context"]] == ["episode-1"]
    assert [item["memory_id"] for item in context["verified_semantic_context"]] == ["semantic-1"]
    assert [item["memory_id"] for item in context["pending_semantic_candidates"]] == ["semantic-2"]
    assert context["context_is_evidence"] is False
