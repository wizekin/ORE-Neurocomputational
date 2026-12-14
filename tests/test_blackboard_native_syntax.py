"""Integration tests for native ORE processors registered in the blackboard."""
from types import SimpleNamespace

from ore_blackboard.native_specialists import NativeSyntaxSpecialist
from ore_blackboard.specialists import MemorySpecialist, SemanticSpecialist
from ore_contracts.module_protocol import ModuleStatus
from ore_semantic.contracts import SemanticConcept
from ore_semantic_composition import PredicateFrame


def test_native_syntax_specialist_runs_ore_parser_and_publishes_trace():
    root = {
        "task_id": "syntax-integration-001",
        "input_digest": "a" * 64,
        "tokens": [
            {"token": "boy", "start": 0, "end": 3},
            {"token": "opened", "start": 4, "end": 10},
            {"token": "door", "start": 11, "end": 15},
        ],
    }
    snapshot = {
        "state": {
            "lexical_hypotheses": {
                "boy": [{
                    "finding_id": "lex-boy",
                    "part_of_speech": "noun",
                    "confidence": 0.95,
                }],
                "opened": [{
                    "finding_id": "lex-opened",
                    "part_of_speech": "verb",
                    "confidence": 0.95,
                }],
                "door": [{
                    "finding_id": "lex-door",
                    "part_of_speech": "noun",
                    "confidence": 0.95,
                }],
            }
        }
    }
    inputs = {
        "input_root": SimpleNamespace(payload=root),
        "workspace_snapshot": SimpleNamespace(payload=snapshot),
    }
    context = SimpleNamespace(run_id="run-native-syntax-001")

    result = NativeSyntaxSpecialist().execute(inputs, context)

    assert result.status is ModuleStatus.SUCCESS
    assert result.diagnostics["processor"] == "ore_syntax.SyntaxProcessor"
    assert result.diagnostics["functional_parser_executed"] is True
    finding = result.artifacts[0].payload["findings"][0]
    assert finding["finding_type"] == "native_ore_syntax_result"
    payload = finding["payload"]
    assert payload["schema"] == "ore.syntax.9stage.v1"
    assert payload["operation_trace"]
    assert payload["dependency_arcs"]
    assert payload["native_result"]["diagnostics"]["token_count"] == 3
    assert set(finding["dependencies"]) == {"lex-boy", "lex-opened", "lex-door"}


def test_native_syntax_specialist_abstains_without_tokens():
    inputs = {
        "input_root": SimpleNamespace(payload={"task_id": "empty", "tokens": []}),
        "workspace_snapshot": SimpleNamespace(payload={"state": {}}),
    }
    result = NativeSyntaxSpecialist().execute(
        inputs, SimpleNamespace(run_id="run-empty")
    )
    assert result.status is ModuleStatus.ABSTAINED
    assert result.diagnostics["reason"] == "input_root_contains_no_tokens"


def test_semantic_specialist_runs_native_composition_with_usg_concepts_and_executable_frame():
    """Run the production semantic processor while retaining USG evidence provenance."""
    concepts = (
        SemanticConcept(
            concept_id="concept:boy", label="male child", aliases=("boy",),
            semantic_features={}, lexical_category="noun", frequency=1.0,
            verified_by="test", source_reference="test://concepts/boy",
        ),
        SemanticConcept(
            concept_id="concept:open", label="open", aliases=("opened",),
            semantic_features={}, lexical_category="verb", frequency=1.0,
            verified_by="test", source_reference="test://concepts/open",
        ),
        SemanticConcept(
            concept_id="concept:door", label="door", aliases=(),
            semantic_features={}, lexical_category="noun", frequency=1.0,
            verified_by="test", source_reference="test://concepts/door",
        ),
    )
    native_frame = PredicateFrame(
        predicate="opened",
        roles=("Agent", "Patient"),
        required_roles=("Agent", "Patient"),
        source_reference="usg-knowledge://test/predicate-frames/opened",
    )
    frame_record = SimpleNamespace(
        frame_id="usg-frame-opened",
        frame_key="opened",
        status="EXECUTABLE",
        active=True,
        ore_frame=native_frame,
        source_reference=native_frame.source_reference,
    )
    evidence = SimpleNamespace(
        evidence_id="usg-evidence-opened",
        source_id="usg-source-1",
        evidence_type="source_assertion",
        support_status="SUPPORTS",
        source_rights_status="KNOWN_PERMITTED",
        source_redistribution="ALLOWED",
        source_license_id="test-license",
        usable_for_local_reasoning=True,
        verified_fact=False,
        interpretation="TEST_EVIDENCE_SUMMARY_NOT_VERIFIED_FACT",
    )
    routed = SimpleNamespace(
        module_id="ore.blackboard.semantic_specialist",
        domains=("SEMANTIC", "PREDICATE", "EVIDENCE", "SOURCE_PROVENANCE"),
        bundle_id="test-bundle",
        bundle_digest="b" * 64,
        resource_reference="usg://test/resource",
        semantic_concepts=concepts,
        predicate_frames=(frame_record,),
        relations=(),
        memberships=(),
        evidence=(evidence,),
        contexts=(),
        source_provenance=(),
        feedback=(),
        evidence_by_record={"usg-frame-opened": ("usg-evidence-opened",)},
        context_by_record={},
        cache_hits=0,
        cache_misses=0,
        record_count=4,
    )
    lexical = {
        "boy": [{
            "finding_id": "lex-boy",
            "gloss": "male child",
            "semantic_concept_ids": ("concept:boy",),
            "semantic_link_status": "LINKED",
            "evidence": (),
            "context_ids": (),
            "usg_references": (),
        }],
        "opened": [{
            "finding_id": "lex-opened",
            "gloss": "past tense of open",
            "semantic_concept_ids": ("concept:open",),
            "semantic_link_status": "LINKED",
            "evidence": (),
            "context_ids": (),
            "usg_references": (),
        }],
        "door": [{
            "finding_id": "lex-door",
            "gloss": "door",
            "semantic_concept_ids": ("concept:door",),
            "semantic_link_status": "LINKED",
            "evidence": (),
            "context_ids": (),
            "usg_references": (),
        }],
    }
    syntax = {
        "tokens": ["boy", "opened", "door"],
        "selected_pos": [
            {"token_index": 0, "tag": "NOUN"},
            {"token_index": 1, "tag": "VERB"},
            {"token_index": 2, "tag": "NOUN"},
        ],
        "dependency_arcs": [
            {"dependent_index": 0, "head_index": 1, "relation": "nsubj"},
            {"dependent_index": 1, "head_index": None, "relation": "root"},
            {"dependent_index": 2, "head_index": 1, "relation": "obj"},
        ],
    }
    inputs = {
        "workspace_snapshot": SimpleNamespace(payload={
            "state": {
                "lexical_hypotheses": lexical,
                "syntactic_hypotheses": [{
                    "finding_id": "syntax-finding",
                    "subject": "boy",
                    "verb": "opened",
                    "object": "door",
                    "native_result": syntax,
                }],
            },
        }),
        "usg_knowledge": SimpleNamespace(payload=routed),
    }

    result = SemanticSpecialist().execute(
        inputs, SimpleNamespace(run_id="run-native-semantic-001")
    )

    assert result.status is ModuleStatus.SUCCESS
    assert result.diagnostics["native_semantic_composition"]["status"] == "completed"
    finding = result.artifacts[0].payload["findings"][0]
    payload = finding["payload"]
    native = payload["native_semantic_composition"]
    assert payload["native_semantic_composition_owner"] is True
    assert native["schema"] == "ore.semantic_composition.9stage.v1"
    assert len(native["operation_trace"]) == 54
    assert native["diagnostics"]["concept_inventory_size"] == 3
    assert native["diagnostics"]["predicate_frame_inventory_size"] == 1
    assert native["sentence_representation"]["representation_type"] == "typed_sentence_semantic_graph"
    assert native["blackboard_integration"]["predicate_frames"][0]["frame_id"] == "usg-frame-opened"
    assert native["blackboard_integration"]["predicate_frames"][0]["passed_to_native_compositor"] is True
    frame_operation = next(item for item in native["operation_trace"] if item["operation_id"] == "SMC-014")
    assert frame_operation["output"]["caller_supplied_frames"] == 1
    assert native["metadata"]["evidence_records"][0]["verified_fact"] is False
    assert payload["usg_evidence"][0]["evidence_id"] == "usg-evidence-opened"
    assert payload["usg_evidence"][0]["verified_fact"] is False


def test_native_semantic_composition_excludes_unresolved_usg_concepts_without_dropping_them():
    """Unresolved USG concept records stay inspectable but cannot constrain native selection."""
    from ore_blackboard.specialists import _run_native_semantic_composition

    unresolved = SemanticConcept(
        concept_id="concept:unresolved", label="bank", aliases=("bank",),
        semantic_features={}, lexical_category="noun", frequency=1.0,
        verified_by="USG_KNOWLEDGE_STATE:UNRESOLVED;not_an_ORE_truth_verification",
        source_reference="usg-knowledge://test/concepts/bank",
    )
    routed = SimpleNamespace(
        semantic_concepts=(unresolved,),
        predicate_frames=(),
        contexts=(),
        evidence=(),
        source_provenance=(),
        bundle_id="test-bundle",
        bundle_digest="b" * 64,
        resource_reference="usg://test/resource",
    )
    native, diagnostics = _run_native_semantic_composition(
        {"native_result": {"tokens": ["bank"], "selected_pos": [], "dependency_arcs": []}},
        {"bank": [{"semantic_concept_ids": ("concept:unresolved",)}]},
        routed,
        "run-unresolved-semantic",
    )
    assert native is not None
    assert diagnostics["concept_inventory_count"] == 0
    assert native["blackboard_integration"]["unresolved_concepts_preserved_outside_native_inventory"] == [
        {"concept_id": "concept:unresolved", "source_state": "UNRESOLVED"}
    ]
    assert native["blackboard_integration"]["unmatched_lexical_links_preserved_outside_native_inventory"] == [
        {
            "token_index": 0,
            "token": "bank",
            "concept_ids_not_in_active_inventory": ["concept:unresolved"],
        }
    ]


def test_memory_specialist_uses_point7_retrieval_without_writing_by_default():
    """Read prior episodic memories through the Point 7 adapters without encoding this task."""
    from ore_language_comprehension.point07 import Point7MemoryStore

    store = Point7MemoryStore(":memory:")
    store.add_episode("older-task", {
        "event_core": {
            "text": "Lina adopted a puppy at the animal shelter",
            "predicate": "adopted",
            "participants_and_roles": {"agent": "Lina", "patient": "puppy"},
        },
        "relations": [{"subject": "Lina", "predicate": "adopted", "object": "puppy"}],
        "context": {"place": "animal shelter"},
        "trace_strength": 0.85,
        "confidence_by_component": [0.9],
        "source_provenance": ["witnessed"],
    })
    specialist = MemorySpecialist(memory_store=store)
    inputs = {
        "input_root": SimpleNamespace(payload={
            "task_id": "current-task",
            "goal": "understand an adoption event",
            "text": "Lina adopted a puppy at the animal shelter",
            "tokens": [{"token": item} for item in ("Lina", "adopted", "puppy", "shelter")],
        }),
        "workspace_snapshot": SimpleNamespace(payload={
            "state": {
                "semantic_hypotheses": [{
                    "finding_id": "semantic-finding",
                    "predicate": "adopted",
                    "agent": "Lina",
                    "patient": "puppy",
                    "semantic_concept_ids": ["concept:adopt"],
                    "semantic_roles": {},
                }],
            },
        }),
    }
    before = len(store.episodes())
    result = specialist.execute(inputs, SimpleNamespace(run_id="memory-read-only"))

    assert result.status is ModuleStatus.SUCCESS
    assert result.diagnostics["processor"] == "ore_memory_integration.MemoryRetrievalCoordinator"
    assert result.diagnostics["retrieval"]["same_sequence_excluded"] is True
    assert result.diagnostics["retrieved_count"] == 1
    memory = result.artifacts[0].payload["findings"][0]["payload"]
    assert memory["memory_type"] == "episodic"
    assert memory["verification_status"] == "stored_episode"
    assert memory["active_for_working_memory"] is True
    assert len(store.episodes()) == before
    store.close()


def test_memory_specialist_encodes_only_with_explicit_request_and_policy_approval():
    """Persist a source-labelled episode only when the task explicitly authorizes encoding."""
    from ore_language_comprehension.point07 import Point7MemoryStore

    store = Point7MemoryStore(":memory:")
    specialist = MemorySpecialist(memory_store=store)
    inputs = {
        "input_root": SimpleNamespace(payload={
            "task_id": "encode-task",
            "goal": "understand a sentence",
            "text": "Lina adopted a puppy",
            "tokens": [{"token": item} for item in ("Lina", "adopted", "puppy")],
        }),
        "workspace_snapshot": SimpleNamespace(payload={
            "state": {
                "semantic_hypotheses": [{
                    "finding_id": "semantic-finding",
                    "predicate": "adopted",
                    "agent": "Lina",
                    "patient": "puppy",
                    "semantic_concept_ids": ["concept:adopt"],
                    "semantic_roles": {
                        "Agent": {"word": "Lina", "link_status": "LINKED"},
                        "Patient": {"word": "puppy", "link_status": "LINKED"},
                    },
                    "native_semantic_composition": {
                        "propositions": [{"predicate": "adopted", "agent": "Lina", "patient": "puppy"}],
                        "sentence_representation": {"nodes": [{"id": "Lina"}, {"id": "puppy"}], "edges": []},
                    },
                }],
                "unresolved_questions": [],
            },
        }),
        "memory_store": SimpleNamespace(payload={
            "episodes": [],
            "encoding_request": {
                "requested": True,
                "payload": {
                    "source_provenance": ["explicit"],
                    "confidence": 0.9,
                    "event_core": {"predicate": "adopted"},
                },
            },
        }),
    }

    result = specialist.execute(inputs, SimpleNamespace(run_id="memory-encode"))
    records = store.episodes()

    assert result.status is ModuleStatus.SUCCESS
    assert result.diagnostics["encoding"]["requested"] is True
    assert result.diagnostics["encoding"]["allowed"] is True
    assert result.diagnostics["encoding"]["write_performed"] is True
    assert len(records) == 1
    assert records[0]["sequence_id"] == "encode-task"
    assert records[0]["event_core"]["text"] == "Lina adopted a puppy"
    assert records[0]["event_core"]["ore_semantic_interpretations"][0]["predicate"] == "adopted"
    assert result.diagnostics["current_interpretation_persisted_as_semantic_fact"] is False
    store.close()


def test_memory_specialist_rejects_encoding_when_semantic_interpretation_is_unresolved():
    """An explicit save request cannot override the blackboard's unresolved interpretation state."""
    from ore_language_comprehension.point07 import Point7MemoryStore

    store = Point7MemoryStore(":memory:")
    specialist = MemorySpecialist(memory_store=store)
    inputs = {
        "input_root": SimpleNamespace(payload={
            "task_id": "unresolved-encode-task",
            "goal": "understand a sentence",
            "text": "They saw a bat",
            "tokens": [{"token": item} for item in ("They", "saw", "a", "bat")],
        }),
        "workspace_snapshot": SimpleNamespace(payload={
            "state": {
                "semantic_hypotheses": [
                    {"finding_id": "reading-1", "predicate": "saw", "agent": "they", "patient": "bat"},
                    {"finding_id": "reading-2", "predicate": "saw", "agent": "they", "patient": "bat"},
                ],
                "unresolved_questions": [{"status": "unresolved", "resolved": False}],
            },
        }),
        "memory_store": SimpleNamespace(payload={
            "episodes": [],
            "encoding_request": {
                "requested": True,
                "payload": {"source_provenance": ["explicit"], "confidence": 0.95},
            },
        }),
    }

    result = specialist.execute(inputs, SimpleNamespace(run_id="memory-encode-unresolved"))

    assert result.status is ModuleStatus.ABSTAINED
    assert result.diagnostics["encoding"]["requested"] is True
    assert result.diagnostics["encoding"]["allowed"] is False
    assert result.diagnostics["encoding"]["reason"] == "unresolved_or_hypothetical_content"
    assert store.episodes() == []
    store.close()


def test_memory_specialist_persists_semantic_feedback_requests_idempotently():
    """Persist missing-context requests as open feedback events, not as supporting evidence."""
    from ore_language_comprehension.point07 import Point7MemoryStore

    store = Point7MemoryStore(":memory:")
    specialist = MemorySpecialist(memory_store=store)
    inputs = {
        "input_root": SimpleNamespace(payload={
            "task_id": "feedback-task",
            "goal": "disambiguate a word",
            "text": "They saw a bat",
            "tokens": [{"token": item} for item in ("They", "saw", "a", "bat")],
        }),
        "workspace_snapshot": SimpleNamespace(payload={
            "state": {
                "semantic_hypotheses": [{
                    "finding_id": "semantic-ambiguous-1",
                    "predicate": "saw",
                    "agent": "they",
                    "patient": "bat",
                    "semantic_concept_ids": [],
                    "semantic_roles": {},
                    "usg_feedback_requests": [{
                        "target_module": "ore.blackboard.lexical_specialist",
                        "feedback_kind": "MISSING_DISAMBIGUATING_CONTEXT",
                        "query": "bat",
                        "record_id": "meaning:bat",
                        "reason": "multiple meanings remain without context",
                    }],
                }],
                "unresolved_questions": [{
                    "status": "unresolved",
                    "resolved": False,
                }],
            },
        }),
    }

    first = specialist.execute(inputs, SimpleNamespace(run_id="feedback-run-1"))
    first_events = store.feedback_events()
    second = specialist.execute(inputs, SimpleNamespace(run_id="feedback-run-2"))
    second_events = store.feedback_events()

    assert first.status is ModuleStatus.SUCCESS
    assert first.diagnostics["feedback"]["persisted_count"] == 1
    assert len(first_events) == 1
    assert first_events[0]["event_type"] == "corrective_feedback_request"
    assert first_events[0]["status"] == "open"
    assert first_events[0]["is_evidence_for_a_hypothesis"] is False
    assert first_events[0]["is_resolution"] is False
    assert second.diagnostics["feedback"]["persisted_count"] == 0
    assert second.diagnostics["feedback"]["duplicate_open_requests_skipped"] == 1
    assert len(second_events) == 1
    store.close()


def test_memory_specialist_surfaces_matching_prior_open_feedback_without_claiming_resolution():
    """A later task can inspect a related open feedback event without treating it as new evidence."""
    from ore_language_comprehension.point07 import Point7MemoryStore

    store = Point7MemoryStore(":memory:")
    store.add_feedback("earlier-task", {
        "feedback_key": "prior-bat-context",
        "event_type": "corrective_feedback_request",
        "target_module": "ore.blackboard.lexical_specialist",
        "feedback_kind": "MISSING_DISAMBIGUATING_CONTEXT",
        "query": "bat",
        "record_id": "meaning:bat",
        "reason": "the prior task did not provide disambiguating context",
        "status": "open",
        "is_evidence_for_a_hypothesis": False,
        "is_resolution": False,
    })
    specialist = MemorySpecialist(memory_store=store)
    inputs = {
        "input_root": SimpleNamespace(payload={
            "task_id": "later-bat-task",
            "goal": "understand a word",
            "text": "A bat flew outside",
            "tokens": [{"token": item} for item in ("A", "bat", "flew", "outside")],
        }),
        "workspace_snapshot": SimpleNamespace(payload={"state": {
            "semantic_hypotheses": [{
                "finding_id": "semantic-later-bat",
                "predicate": "flew",
                "agent": "bat",
                "patient": None,
                "semantic_roles": {},
            }],
            "unresolved_questions": [],
        }}),
    }

    result = specialist.execute(inputs, SimpleNamespace(run_id="feedback-read-run"))

    assert result.status is ModuleStatus.SUCCESS
    feedback = result.diagnostics["feedback"]
    assert feedback["prior_matching_open_request_count"] == 1
    assert feedback["prior_matching_open_requests"][0]["feedback_kind"] == "MISSING_DISAMBIGUATING_CONTEXT"
    assert feedback["requests_are_evidence"] is False
    assert feedback["unobserved_requests_are_not_marked_resolved"] is True
    assert len(store.feedback_events()) == 1
    store.close()
