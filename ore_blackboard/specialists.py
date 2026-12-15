"""Reference specialist modules for blackboard coordination (demonstration workload).

These specialists are deliberately simple, deterministic, rule-based processors.
They exist to exercise and validate the blackboard coordination algorithm over a
realistic sentence-understanding workload, including USG-sourced lexical
polysemy, competing hypotheses, conflicts, deferral, and abstention. They are
reference demonstrators, not validated language models: their lexical knowledge
comes from a USG bundle when supplied, plus a small built-in fallback lexicon
that is always disclosed as built-in rather than imported knowledge.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ore_contracts import ContractEnvelope, EvidenceKind
from ore_contracts.module_artifacts import ContractArtifact
from ore_contracts.module_manifest import (
    InputPort,
    ModuleDependency,
    ModuleIdentity,
    ModuleManifest,
    OutputPort,
)
from ore_contracts.module_protocol import ModuleResult, ModuleStatus
from ore_usg.contracts import ORE_USG_LEXICON_CONTRACT

from .bridge import (
    BLACKBOARD_CONTRACT_VERSION,
    BLACKBOARD_FINDING_BATCH_CONTRACT,
    BLACKBOARD_INPUT_CONTRACT,
    BLACKBOARD_MEMORY_STORE_CONTRACT,
    BLACKBOARD_SNAPSHOT_CONTRACT,
    BLACKBOARD_USG_MODULE_KNOWLEDGE_CONTRACT,
    BLACKBOARD_VERIFICATION_RULES_CONTRACT,
)
from .contracts import sha256_json

_BLACKBOARD_PACKAGE_VERSION = "1.0.0"

FALLBACK_LEXICON: Mapping[str, tuple[tuple[str, str], ...]] = {
    "the": (("determiner", "definite article"),),
    "a": (("determiner", "indefinite article"),),
    "boy": (("noun", "a male child"),),
    "door": (("noun", "a movable barrier"),),
    "opened": (("verb", "to make something open"),),
    "captain": (("noun", "a person who commands"),),
    "saw": (("verb", "to perceive with the eyes"),),
    "river": (("noun", "a large flowing watercourse"),),
    "by": (("adposition", "near or beside"),),
    "near": (("adposition", "close to"),),
    "fisherman": (("noun", "a person who catches fish"),),
    "boat": (("noun", "a small watercraft"),),
}


class _ReferenceSpecialist:
    """Shared helpers and declaration attributes for the reference specialists."""

    package_path = "ore_blackboard.specialists"
    subscription_fields: tuple[str, ...] = ()
    sensitivity_weights: Mapping[str, float] = {}
    activation_threshold: float = 0.5

    def describe(self) -> ModuleManifest:  # pragma: no cover - abstract
        """Return the specialist manifest; concrete specialists override this."""
        raise NotImplementedError

    def execute(self, inputs, context):  # pragma: no cover - abstract
        """Execute the specialist; concrete specialists override this."""
        raise NotImplementedError

    @staticmethod
    def _batch(
        findings: list[Mapping[str, Any]],
        run_id: str,
        producer_id: str,
        diagnostics: Mapping[str, Any],
    ) -> ContractArtifact:
        """Wrap finding envelopes into the typed finding-batch artifact (Step 17)."""
        from ore_workspace.models import utc_now
        return ContractArtifact(
            envelope=ContractEnvelope(
                contract_id=BLACKBOARD_FINDING_BATCH_CONTRACT,
                schema_version=BLACKBOARD_CONTRACT_VERSION,
                run_id=run_id,
                producer_id=producer_id,
                config_hash=sha256_json({"module": producer_id}),
                created_at=utc_now(),
                evidence_kind=EvidenceKind.DERIVED,
            ),
            payload={"findings": findings, "diagnostics": dict(diagnostics)},
        )

    @staticmethod
    def _input_root_finding_id(snapshot_payload: Mapping[str, Any]) -> str | None:
        """Locate the accepted input-root observation finding in the snapshot state."""
        for record in snapshot_payload.get("state", {}).get("artifact_references", []):
            if record.get("finding_type") == "input_root_observation":
                return record.get("finding_id")
        return None


class LexicalSpecialist(_ReferenceSpecialist):
    """Produce per-token lexical hypotheses with USG-sourced polysemy (Step 16 demo)."""

    module_id = "ore.blackboard.lexical_specialist"
    write_fields = {"lexical_out": "lexical_hypotheses"}
    subscription_fields = ("current_input", "artifact_references", "unresolved_questions")
    sensitivity_weights = {
        "current_input": 1.0, "artifact_references": 1.0, "unresolved_questions": 0.8,
    }
    activation_threshold = 0.5
    usg_knowledge_domains = ("LEXICAL", "MORPHOLOGY", "CONTEXT", "EVIDENCE")
    usg_knowledge_priority = 1.0

    def describe(self) -> ModuleManifest:
        """Return this specialist's validated manifest (Step 6)."""
        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="Reference lexical specialist",
                package_path=self.package_path,
            ),
            responsibilities=(
                "Produce per-token lexical candidates with source spans and provenance.",
            ),
            input_ports=(
                InputPort("input_root", BLACKBOARD_INPUT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
                InputPort("workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
                InputPort("usg_lexicon", ORE_USG_LEXICON_CONTRACT, ("1.0.0",),
                          required=False, expected_data_type="ore_usg.contracts.USGLexiconResource"),
                InputPort("usg_knowledge", BLACKBOARD_USG_MODULE_KNOWLEDGE_CONTRACT, ("1.0.0",),
                          required=False, expected_data_type="ore_blackboard.usg_integration.USGModuleKnowledge"),
            ),
            output_ports=(
                OutputPort("lexical_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                           "builtins.dict", "Per-token lexical candidate findings."),
            ),
            capabilities=("language.lexical_access",),
            limitations=(
                "Reference rule-based toy processor; not a validated lexical model.",
                "Built-in fallback lexicon is disclosed as built-in, not imported knowledge.",
            ),
        )

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        """Emit one lexical candidate per token sense with span and USG provenance."""
        root_payload = inputs["input_root"].payload
        usg_lexicon = None
        usg_meta = None
        routed_knowledge = None
        if "usg_lexicon" in inputs:
            usg_lexicon = inputs["usg_lexicon"].payload
            usg_meta = inputs["usg_lexicon"].metadata
        if "usg_knowledge" in inputs:
            routed_knowledge = inputs["usg_knowledge"].payload
            usg_meta = {
                "usg_bundle_id": routed_knowledge.bundle_id,
                "usg_bundle_digest": routed_knowledge.bundle_digest,
            }
        received_feedback = (
            tuple(item.to_dict() for item in routed_knowledge.feedback)
            if routed_knowledge is not None else ()
        )
        snapshot_payload = inputs["workspace_snapshot"].payload
        input_root_finding_id = self._input_root_finding_id(snapshot_payload)
        tokens = root_payload["tokens"]
        findings: list[dict[str, Any]] = []
        used_usg_records: list[str] = []
        unknown_tokens: list[str] = []
        for index, token_record in enumerate(tokens):
            token = token_record["token"]
            candidates = (
                self._routed_candidates(token, routed_knowledge)
                if routed_knowledge is not None else ()
            )
            if not candidates:
                candidates = tuple(
                    (*item, {}) for item in self._candidates(token, usg_lexicon)
                )
            if not candidates:
                unknown_tokens.append(token)
                findings.append({
                    "field": "lexical_hypotheses",
                    "key": token.casefold(),
                    "finding_type": "lexical_unknown",
                    "payload": {
                        "word": token,
                        "candidate": "unknown",
                        "part_of_speech": "unknown",
                        "unknown": True,
                        "token_index": index,
                        "usg_feedback_received": [
                            item for item in received_feedback
                            if not item.get("query") or str(item.get("query")).casefold() == token.casefold()
                        ],
                    },
                    "source": "current_input",
                    "source_span": [token_record["start"], token_record["end"]],
                    "rules_applied": ("token_lookup_miss", "preserve_unknown_token"),
                    "confidence": 0.1,
                    "dependencies": (
                        [input_root_finding_id] if input_root_finding_id else []
                    ),
                    "notes": "Downstream feedback received; the unknown token remains unknown until explicit evidence is available.",
                })
                continue
            for source_label, gloss, part_of_speech, prior, usg_reference, extra in candidates:
                payload = {
                    "word": token,
                    "candidate": gloss,
                    "gloss": gloss,
                    "part_of_speech": part_of_speech,
                    "source_label": source_label,
                    "token_index": index,
                    "usg_feedback_received": [
                        item for item in received_feedback
                        if not item.get("query") or str(item.get("query")).casefold() == token.casefold()
                    ],
                    **dict(extra),
                }
                envelope: dict[str, Any] = {
                    "field": "lexical_hypotheses",
                    "key": token.casefold(),
                    "finding_type": "lexical_hypothesis",
                    "payload": payload,
                    "source": "current_input",
                    "source_span": [token_record["start"], token_record["end"]],
                    "rules_applied": (
                        "exact_surface_lookup", "preserve_competing_senses",
                        "preserve_semantic_link_status",
                    ),
                    "confidence": prior,
                    "dependencies": (
                        [input_root_finding_id] if input_root_finding_id else []
                    ),
                }
                if usg_reference is not None:
                    envelope["usg_references"] = [usg_reference]
                    envelope["source"] = f"usg_knowledge_bundle:{usg_reference['bundle_id']}"
                    envelope["evidence"] = [{
                        "bundle_id": usg_reference["bundle_id"],
                        "bundle_digest": usg_reference["bundle_digest"],
                        "record_id": usg_reference["record_id"],
                        "source_reference": usg_reference["source_reference"],
                        "evidence_statuses": usg_reference.get("evidence_statuses", []),
                    }]
                    used_usg_records.append(usg_reference["record_id"])
                    if extra.get("semantic_link_status") in {
                        "MISSING", "AMBIGUOUS", "CONFLICTED", "CONTRADICTED",
                        "UNRESOLVED", "CANDIDATE", "NEUTRAL", "UNASSESSED",
                    }:
                        envelope["payload"]["usg_feedback_requests"] = [{
                            "target_module": "ore.blackboard.semantic_specialist",
                            "feedback_kind": "LEXICAL_SEMANTIC_LINK_" + extra["semantic_link_status"],
                            "query": token,
                            "record_id": usg_reference["record_id"],
                            "reason": (
                                "lexical meaning has a non-final semantic-link state; "
                                "keep competing meanings separate"
                            ),
                        }]
                findings.append(envelope)
        route_stats = {
            "cache_hits": routed_knowledge.cache_hits if routed_knowledge is not None else 0,
            "cache_misses": routed_knowledge.cache_misses if routed_knowledge is not None else 0,
            "domains": list(routed_knowledge.domains) if routed_knowledge is not None else [],
        }
        diagnostics = {
            "token_count": len(tokens),
            "unknown_tokens": unknown_tokens,
            "usg_sourced": bool(used_usg_records),
            "usg_bundle_id": (usg_meta or {}).get("usg_bundle_id"),
            "usg_routing": route_stats,
            "usg_feedback_received": [dict(item) for item in received_feedback],
            "usg_feedback_consumed_count": len(received_feedback),
            "confidence_semantics": "rule-based lexical prior; not a calibrated probability",
        }
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.SUCCESS,
            artifacts=(self._batch(findings, context.run_id, self.module_id, diagnostics),),
            diagnostics=diagnostics,
            provenance={"lexicon": "usg" if routed_knowledge is not None or usg_lexicon else "builtin_fallback"},
        )

    def _routed_candidates(self, token: str, knowledge: Any):
        """Project exact routed USG meanings without scanning the complete lexicon."""
        results: list[tuple[str, str, str, float, Any, Mapping[str, Any]]] = []
        for entry in knowledge.lexical_entries:
            if entry.orthography.casefold() != token.casefold():
                continue
            for meaning in entry.meanings:
                evidence_ids = tuple(knowledge.evidence_by_record.get(meaning.meaning_id, ()))
                evidence_by_id = {item.evidence_id: item for item in knowledge.evidence}
                evidence_rows = [
                    {
                        "evidence_id": evidence_id,
                        "source_id": evidence_by_id[evidence_id].source_id,
                        "support_status": evidence_by_id[evidence_id].support_status,
                        "source_rights_status": evidence_by_id[evidence_id].source_rights_status,
                        "source_redistribution": evidence_by_id[evidence_id].source_redistribution,
                        "verified_fact": False,
                    }
                    for evidence_id in evidence_ids if evidence_id in evidence_by_id
                ]
                context_ids = tuple(knowledge.context_by_record.get(meaning.meaning_id, ()))
                context_by_id = {item.context_id: item for item in knowledge.contexts}
                context_rows = [
                    {
                        "context_id": context_id,
                        "context_type": context_by_id[context_id].context_type,
                        "value": context_by_id[context_id].value,
                        "scope": context_by_id[context_id].scope,
                    }
                    for context_id in context_ids if context_id in context_by_id
                ]
                links = tuple(
                    item for item in knowledge.lexical_concept_links
                    if item.lexical_entry_id == entry.entry_id
                    and item.lexical_meaning_id == meaning.meaning_id
                )
                concept_ids = tuple(sorted(set(meaning.semantic_concept_ids) | {
                    item.semantic_concept_id for item in links
                    if item.semantic_concept_id is not None
                }))
                statuses = {item.status for item in links}
                link_status = meaning.semantic_link_status
                if "CONFLICTED" in statuses:
                    link_status = "CONFLICTED"
                elif "CONTRADICTED" in statuses:
                    link_status = "CONTRADICTED"
                elif len(concept_ids) > 1:
                    link_status = "AMBIGUOUS"
                elif statuses and link_status == "UNLINKED":
                    link_status = next(iter(statuses))
                reference = {
                    "bundle_id": knowledge.bundle_id,
                    "bundle_digest": knowledge.bundle_digest,
                    "record_id": meaning.meaning_id,
                    "lexical_entry_id": entry.entry_id,
                    "source_reference": meaning.source_reference,
                    "semantic_concept_ids": list(concept_ids),
                    "semantic_link_status": link_status,
                    "evidence_ids": list(evidence_ids),
                    "evidence_statuses": [item["support_status"] for item in evidence_rows],
                    "context_ids": list(context_ids),
                }
                extra = {
                    "meaning_id": meaning.meaning_id,
                    "semantic_concept_ids": list(concept_ids),
                    "semantic_link_status": link_status,
                    "evidence": evidence_rows,
                    "context_ids": list(context_ids),
                    "contexts": context_rows,
                    "lemma_entry_id": entry.lemma_entry_id,
                    "morphology_link_status": entry.morphology_link_status,
                    "script": entry.script,
                    "grammatical_information_json": entry.grammatical_information_json,
                }
                results.append((
                    "usg", meaning.gloss, entry.lexical_category, meaning.prior,
                    reference, extra,
                ))
        return tuple(results)

    def _candidates(self, token, usg_lexicon):
        """Yield ``(source_label, gloss, pos, prior, usg_reference)`` per token sense."""
        results: list[tuple[str, str, str, float, Any]] = []
        if usg_lexicon is not None:
            for entry in usg_lexicon.entries:
                if entry.orthography.casefold() != token.casefold():
                    continue
                for meaning in entry.meanings:
                    results.append((
                        "usg", meaning.gloss, entry.lexical_category, meaning.prior,
                        {
                            "bundle_id": usg_lexicon.bundle_id,
                            "bundle_digest": usg_lexicon.bundle_digest,
                            "record_id": meaning.meaning_id,
                            "source_reference": meaning.source_reference,
                        },
                    ))
        for part_of_speech, gloss in FALLBACK_LEXICON.get(token.casefold(), ()):
            if not any(existing[1] == gloss for existing in results):
                results.append(("builtin_fallback", gloss, part_of_speech, 0.5, None))
        return tuple(results)


class SyntaxSpecialist(_ReferenceSpecialist):
    """Build a deterministic structural hypothesis from lexical candidates."""

    module_id = "ore.blackboard.syntax_specialist"
    write_fields = {"syntax_out": "syntactic_hypotheses"}
    subscription_fields = ("lexical_hypotheses",)
    sensitivity_weights = {"lexical_hypotheses": 1.0}
    activation_threshold = 0.5

    def describe(self) -> ModuleManifest:
        """Return this specialist's validated manifest (Step 6)."""
        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="Reference syntax specialist",
                package_path=self.package_path,
            ),
            responsibilities=(
                "Compose one deterministic subject-verb-object structural hypothesis.",
            ),
            input_ports=(
                InputPort("input_root", BLACKBOARD_INPUT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
                InputPort("workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
            ),
            output_ports=(
                OutputPort("syntax_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                           "builtins.dict", "One structural hypothesis finding."),
            ),
            capabilities=("language.syntax_parsing",),
            dependencies=(ModuleDependency("ore.blackboard.lexical_specialist", required=True),),
            limitations=("Reference toy parser; no treebank training and no learned grammar.",),
        )

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        """Compose a structural hypothesis or abstain when no verb is present."""
        state = inputs["workspace_snapshot"].payload["state"]
        lexical = state.get("lexical_hypotheses", {})
        if not lexical:
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={"reason": "no lexical hypotheses are available yet"},
            )
        tokens: list[dict[str, Any]] = []
        for word, records in lexical.items():
            chosen = records[0] if records else None
            if chosen is None:
                continue
            tokens.append({
                "word": word,
                "part_of_speech": chosen.get("part_of_speech", "unknown"),
                "finding_id": chosen.get("finding_id"),
                "unknown": bool(chosen.get("unknown")),
                "token_index": int(chosen.get("token_index", 0)),
            })
        tokens.sort(key=lambda item: (item["token_index"], item["word"]))
        verbs = [item for item in tokens if item["part_of_speech"] == "verb"]
        nouns = [item for item in tokens if item["part_of_speech"] == "noun"]
        if not verbs:
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={"reason": "no verb candidate; structural parse deferred"},
            )
        verb = verbs[0]
        subject = nouns[0]["word"] if nouns else "unknown"
        object_word = nouns[-1]["word"] if len(nouns) > 1 else None
        parse = "subject-verb-object" if object_word else "subject-verb"
        dependencies = tuple(
            item["finding_id"] for item in tokens
            if item["finding_id"] and item is not verb
        )
        finding = {
            "field": "syntactic_hypotheses",
            "finding_type": "structural_hypothesis",
            "payload": {
                "parse": parse,
                "candidate": parse,
                "subject": subject,
                "verb": verb["word"],
                "object": object_word,
                "token_count": len(tokens),
            },
            "source": "module_inference",
            "rules_applied": ("first_noun_subject", "first_verb_predicate", "last_noun_object"),
            "dependencies": list(dependencies),
            "confidence": 0.6,
        }
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.SUCCESS,
            artifacts=(self._batch([finding], context.run_id, self.module_id, {"parse": parse}),),
            diagnostics={"parse": parse, "verb_found": verb["word"]},
            provenance={"upstream": "lexical_hypotheses"},
        )



def _run_native_semantic_composition(
    structure: Mapping[str, Any],
    lexical: Mapping[str, Any],
    routed: Any | None,
    sequence_id: str,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run ORE's native sentence compositor over current syntax and routed USG knowledge.

    Only active concepts and executable, source-compiled predicate frames are
    supplied to the compositor. Unresolved concepts and incomplete frames remain
    available to the parallel USG evidence path; numeric features are never
    inferred from labels, definitions, relations, or context text.
    """
    from ore_semantic_composition import (
        SemanticCompositionConfig,
        SemanticCompositionProcessor,
        SemanticCompositionRequest,
    )

    syntax = structure.get("native_result")
    if not isinstance(syntax, Mapping):
        return None, {
            "status": "skipped",
            "reason": "native_syntax_result_unavailable",
            "processor": "ore_semantic_composition.SemanticCompositionProcessor",
        }
    tokens = tuple(str(item) for item in syntax.get("tokens", ()) or ())
    if not tokens:
        return None, {
            "status": "skipped",
            "reason": "native_syntax_result_contains_no_tokens",
            "processor": "ore_semantic_composition.SemanticCompositionProcessor",
        }

    raw_concepts = tuple(getattr(routed, "semantic_concepts", ()) or ()) if routed is not None else ()
    concepts: list[Any] = []
    excluded_unresolved: list[dict[str, str]] = []
    seen_concept_ids: set[str] = set()
    for concept in raw_concepts:
        concept_id = str(getattr(concept, "concept_id", "") or "")
        if not concept_id or concept_id in seen_concept_ids:
            continue
        verification = str(getattr(concept, "verified_by", "") or "")
        if "USG_KNOWLEDGE_STATE:" in verification:
            source_state = verification.split("USG_KNOWLEDGE_STATE:", 1)[1].split(";", 1)[0].strip()
            if source_state == "UNRESOLVED":
                excluded_unresolved.append({
                    "concept_id": concept_id,
                    "source_state": source_state,
                })
                continue
        concepts.append(concept)
        seen_concept_ids.add(concept_id)

    concept_hypotheses: dict[int, tuple[str, ...]] = {}
    unmatched_lexical_links: list[dict[str, Any]] = []
    for index, token in enumerate(tokens):
        token_records = lexical.get(token.casefold(), ()) if isinstance(lexical, Mapping) else ()
        linked_ids = {
            str(concept_id)
            for record in token_records
            if isinstance(record, Mapping)
            for concept_id in (record.get("semantic_concept_ids", ()) or ())
            if concept_id
        }
        available_ids = tuple(sorted(linked_ids.intersection(seen_concept_ids)))
        if available_ids:
            concept_hypotheses[index] = available_ids
        missing_ids = tuple(sorted(linked_ids.difference(seen_concept_ids)))
        if missing_ids:
            unmatched_lexical_links.append({
                "token_index": index,
                "token": token,
                "concept_ids_not_in_active_inventory": list(missing_ids),
            })

    from ore_semantic_composition import PredicateFrame

    frame_records = tuple(getattr(routed, "predicate_frames", ()) or ()) if routed is not None else ()
    executable_records = [
        record for record in frame_records
        if bool(getattr(record, "active", False))
        and str(getattr(record, "status", "PRESERVED_ONLY")) == "EXECUTABLE"
        and getattr(record, "ore_frame", None) is not None
    ]
    executable_counts: dict[str, int] = {}
    for record in executable_records:
        key = str(getattr(record, "frame_key", "")).casefold()
        executable_counts[key] = executable_counts.get(key, 0) + 1

    executable_frames: list[Any] = []
    frame_sources: list[dict[str, Any]] = []
    for record in frame_records:
        native_frame = getattr(record, "ore_frame", None)
        active = bool(getattr(record, "active", False))
        status = str(getattr(record, "status", "PRESERVED_ONLY"))
        frame_key = str(getattr(record, "frame_key", ""))
        key = frame_key.casefold()
        source_reference = str(
            getattr(native_frame, "source_reference", "")
            if native_frame is not None
            else getattr(record, "source_reference", "")
        )
        matching_indexes = [
            index for index, token in enumerate(tokens)
            if token.casefold() == key
        ]
        linked_predicate_concepts = tuple(sorted({
            concept_id
            for index in matching_indexes
            for concept_id in concept_hypotheses.get(index, ())
        }))
        passed = False
        binding = "not_executable"
        reason = None
        if active and status == "EXECUTABLE" and native_frame is not None:
            if executable_counts.get(key, 0) > 1:
                reason = "multiple_executable_source_frames_share_predicate_key"
                binding = "ambiguous_source_frame_versions_preserved"
            elif linked_predicate_concepts:
                # The source frame is keyed to this exact surface form. Bind a
                # copy to each explicit lexical-link candidate so the native
                # processor can retrieve it by concept ID without guessing a lemma.
                for concept_id in linked_predicate_concepts:
                    executable_frames.append(PredicateFrame(
                        predicate=native_frame.predicate,
                        roles=tuple(native_frame.roles),
                        required_roles=tuple(native_frame.required_roles),
                        selectional_preferences=dict(native_frame.selectional_preferences),
                        predicate_concept_id=concept_id,
                        source_reference=native_frame.source_reference,
                    ))
                passed = True
                binding = "explicit_lexical_concept_links"
            else:
                executable_frames.append(native_frame)
                passed = True
                binding = "native_predicate_label_match"
        elif status == "INCOMPLETE":
            reason = "source_frame_is_incomplete"
        elif status == "UNRESOLVED":
            reason = "source_frame_is_unresolved"
        elif not active:
            reason = "source_frame_is_not_active"
        elif native_frame is None:
            reason = "source_frame_has_no_compilable_native_representation"
        frame_sources.append({
            "frame_id": str(getattr(record, "frame_id", "")),
            "frame_key": frame_key,
            "status": status,
            "active": active,
            "passed_to_native_compositor": passed,
            "binding": binding,
            "bound_concept_ids": list(linked_predicate_concepts) if passed else [],
            "reason_not_passed": reason,
            "source_reference": source_reference,
        })

    contexts = tuple(
        item for item in (getattr(routed, "contexts", ()) or ())
        if isinstance(getattr(item, "context_id", None), str)
    ) if routed is not None else ()
    evidence = tuple(
        item for item in (getattr(routed, "evidence", ()) or ())
        if isinstance(getattr(item, "evidence_id", None), str)
    ) if routed is not None else ()
    sources = tuple(
        item for item in (getattr(routed, "source_provenance", ()) or ())
        if isinstance(getattr(item, "source_id", None), str)
    ) if routed is not None else ()

    request = SemanticCompositionRequest(
        sequence_id=sequence_id,
        tokens=tokens,
        language="en",
        concept_hypotheses=concept_hypotheses,
        syntax_result=dict(syntax),
        # USG context labels and scopes remain typed records; they are not
        # converted into invented numeric semantic-feature vectors.
        context_features={},
        source_reference=f"blackboard:{sequence_id}",
        contextual_records=contexts,
        evidence_records=evidence,
        source_provenance=sources,
    )
    processor = SemanticCompositionProcessor(
        concepts=tuple(concepts),
        predicate_frames=tuple(executable_frames),
        config=SemanticCompositionConfig(simulate_biology=False),
    )
    result = processor.process(request).to_dict()
    result["blackboard_integration"] = {
        "processor": "ore_semantic_composition.SemanticCompositionProcessor",
        "usg_snapshot": {
            "bundle_id": getattr(routed, "bundle_id", None) if routed is not None else None,
            "bundle_digest": getattr(routed, "bundle_digest", None) if routed is not None else None,
            "resource_reference": getattr(routed, "resource_reference", None) if routed is not None else None,
            "source_mutation_performed": False,
        },
        "semantic_concept_ids_used": sorted(seen_concept_ids),
        "unresolved_concepts_preserved_outside_native_inventory": excluded_unresolved,
        "unmatched_lexical_links_preserved_outside_native_inventory": unmatched_lexical_links,
        "predicate_frames": frame_sources,
        "numeric_feature_vectors_available": sum(
            bool(getattr(item, "semantic_features", {}) or {}) for item in concepts
        ),
        "numeric_context_features_supplied": False,
        "context_records_carried": len(contexts),
        "evidence_records_carried": len(evidence),
        "source_provenance_records_carried": len(sources),
        "source_evidence_is_verified_fact": False,
    }
    diagnostics = {
        "status": "completed",
        "processor": "ore_semantic_composition.SemanticCompositionProcessor",
        "schema": result.get("schema"),
        "operation_count": len(result.get("operation_trace", ())),
        "concept_inventory_count": len(concepts),
        "concepts_with_numeric_features": result["blackboard_integration"]["numeric_feature_vectors_available"],
        "executable_predicate_frame_count": len(executable_frames),
        "preserved_non_executable_frame_count": len(frame_sources) - len(executable_frames),
        "concept_hypothesis_token_count": len(concept_hypotheses),
        "proposition_count": len(result.get("propositions", ())),
        "usg_grounded": bool(concepts or executable_frames),
        "biological_simulation_enabled": False,
    }
    return result, diagnostics


class SemanticSpecialist(_ReferenceSpecialist):
    """Run native ORE semantic composition and retain source-backed USG alternatives."""

    module_id = "ore.blackboard.semantic_specialist"
    write_fields = {"semantic_out": "semantic_hypotheses"}
    subscription_fields = (
        "lexical_hypotheses", "syntactic_hypotheses", "unresolved_questions",
        "retrieved_memories", "working_memory",
    )
    sensitivity_weights = {
        "lexical_hypotheses": 0.5, "syntactic_hypotheses": 0.8,
        "unresolved_questions": 0.7, "retrieved_memories": 0.5,
        "working_memory": 0.4,
    }
    # Dependency-driven stage: any non-zero lexical or syntactic update is relevant.
    activation_threshold = 0.0
    usg_knowledge_domains = (
        "SEMANTIC", "RELATIONAL", "PREDICATE", "CONTEXT", "EVIDENCE",
        "SOURCE_PROVENANCE",
    )
    usg_knowledge_priority = 0.95
    MAX_PROPOSITIONS = 64

    @staticmethod
    def _memory_context(state: Mapping[str, Any]) -> dict[str, Any]:
        """Expose active memories as context while keeping episodic and semantic status distinct."""
        working = state.get("working_memory", {})
        active_ids = {
            str(item.get("memory_id"))
            for item in working.values()
            if isinstance(item, Mapping) and item.get("is_active") and item.get("memory_id")
        } if isinstance(working, Mapping) else set()
        episodic: list[dict[str, Any]] = []
        verified_semantic: list[dict[str, Any]] = []
        pending_semantic: list[dict[str, Any]] = []
        references: list[str] = []
        for item in state.get("retrieved_memories", ()):
            if not isinstance(item, Mapping):
                continue
            memory_id = str(item.get("memory_id", ""))
            if not memory_id:
                continue
            active = memory_id in active_ids or bool(item.get("active_for_working_memory"))
            if not active:
                continue
            references.append(memory_id)
            record = {
                "memory_id": memory_id,
                "content": item.get("content"),
                "entities": item.get("entities", {}),
                "relations": item.get("relations", ()),
                "context": item.get("context", {}),
                "source_reference": item.get("source_reference"),
                "verification_status": item.get("verification_status", "unknown"),
                "confidence": item.get("confidence"),
                "relevance_score": item.get("relevance_score"),
                "independence_group": item.get("independence_group"),
                "provenance": item.get("provenance", {}),
            }
            memory_type = str(item.get("memory_type", "")).casefold()
            if memory_type == "episodic":
                episodic.append(record)
            elif memory_type == "semantic":
                if str(record["verification_status"]).casefold() in {"accepted", "verified"}:
                    verified_semantic.append(record)
                else:
                    pending_semantic.append(record)
        return {
            "episodic_context": episodic,
            "verified_semantic_context": verified_semantic,
            "pending_semantic_candidates": pending_semantic,
            "active_memory_ids": sorted(set(references)),
            "context_is_evidence": False,
            "policy": "memory_context_is_not_usg_evidence_or_verification",
        }

    def describe(self) -> ModuleManifest:
        """Return the typed specialist declaration, including its optional routed knowledge."""
        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="Native semantic composition and USG evidence specialist",
                package_path=self.package_path,
            ),
            responsibilities=(
                "Run the nine-stage, 54-operation ORE semantic-composition processor over native syntax.",
                "Constrain concept retrieval with explicit lexical-to-concept links from the routed USG snapshot.",
                "Use active concepts and executable predicate frames in native composition.",
                "Preserve unresolved concepts, incomplete frames, evidence and contradictions as alternatives.",
            ),
            input_ports=(
                InputPort("workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
                InputPort("usg_knowledge", BLACKBOARD_USG_MODULE_KNOWLEDGE_CONTRACT, ("1.0.0",),
                          required=False, expected_data_type="ore_blackboard.usg_integration.USGModuleKnowledge"),
            ),
            output_ports=(
                OutputPort("semantic_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                           "builtins.dict", "Proposition-level semantic findings with evidence."),
            ),
            capabilities=("language.semantic_composition",),
            dependencies=(ModuleDependency("ore.blackboard.syntax_specialist", required=True),),
            limitations=(
                "USG imports may have no numeric semantic feature vectors; none are inferred from labels, definitions or relations.",
                "Native composition scores are engineering outputs, not calibrated probabilities or verified truth.",
                "Incomplete predicate frames and unresolved concepts remain outside executable native composition and are preserved in the USG evidence track.",
                "USG evidence status is preserved as source evidence, not treated as independently verified fact.",
            ),
        )

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        """Compare each bounded meaning combination against explicit USG evidence and links."""
        state = inputs["workspace_snapshot"].payload["state"]
        structures = state.get("syntactic_hypotheses", [])
        if not structures:
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={"reason": "no structural hypothesis is available yet"},
            )
        structure = structures[0]
        memory_context = self._memory_context(state)
        lexical = state.get("lexical_hypotheses", {})
        subject_word = structure.get("subject")
        object_word = structure.get("object")
        verb_word = structure.get("verb")
        routed = inputs["usg_knowledge"].payload if "usg_knowledge" in inputs else None
        received_feedback = (
            tuple(item.to_dict() for item in routed.feedback)
            if routed is not None else ()
        )

        def senses(word: Any) -> list[dict[str, Any]]:
            records = lexical.get(str(word).casefold(), []) if word else []
            output = []
            for record in records:
                output.append({
                    "gloss": record.get("gloss", record.get("candidate", "unknown")),
                    "finding_id": record.get("finding_id"),
                    "unknown": bool(record.get("unknown")),
                    "meaning_id": record.get("meaning_id"),
                    "semantic_concept_ids": tuple(record.get("semantic_concept_ids", ())),
                    "semantic_link_status": str(record.get("semantic_link_status", "UNLINKED")),
                    "evidence": tuple(record.get("evidence", ())),
                    "context_ids": tuple(record.get("context_ids", ())),
                    "usg_references": tuple(record.get("usg_references", ())),
                })
            return output or [{
                "gloss": "unknown", "finding_id": None, "unknown": True,
                "meaning_id": None, "semantic_concept_ids": (),
                "semantic_link_status": "MISSING", "evidence": (),
                "context_ids": (), "usg_references": (),
            }]

        subject_senses = senses(subject_word)
        object_senses = senses(object_word) if object_word else [{
            "gloss": None, "finding_id": None, "unknown": False,
            "meaning_id": None, "semantic_concept_ids": (),
            "semantic_link_status": "UNLINKED", "evidence": (),
            "context_ids": (), "usg_references": (),
        }]
        verb_senses = senses(verb_word)

        evidence_by_id = {
            item.evidence_id: item for item in (routed.evidence if routed is not None else ())
        }
        relations = tuple(routed.relations) if routed is not None else ()
        memberships = tuple(routed.memberships) if routed is not None else ()
        frames = tuple(routed.predicate_frames) if routed is not None else ()
        frame_matches = tuple(
            item for item in frames
            if str(getattr(item, "frame_key", "")).casefold() == str(verb_word or "").casefold()
        )
        native_composition, native_composition_diagnostics = _run_native_semantic_composition(
            structure,
            lexical,
            routed,
            str(getattr(context, "run_id", "blackboard-semantic-run")),
        )
        findings: list[dict[str, Any]] = []
        all_feedback_requests: list[dict[str, Any]] = []
        if structure.get("finding_id"):
            structural_dependency = str(structure["finding_id"])
        else:
            structural_dependency = None

        combinations = (
            (subject_sense, verb_sense, object_sense)
            for subject_sense in subject_senses
            for verb_sense in verb_senses
            for object_sense in object_senses
        )
        for combination_index, (subject_sense, verb_sense, object_sense) in enumerate(combinations):
            if combination_index >= self.MAX_PROPOSITIONS:
                break
            proposition = (
                f"{subject_word}({subject_sense['gloss']}) "
                f"{verb_word}({verb_sense['gloss']}) "
                f"{object_word}({object_sense['gloss']})".strip()
            )
            role_senses = (
                ("agent", subject_word, subject_sense),
                ("predicate", verb_word, verb_sense),
                ("patient", object_word, object_sense),
            )
            concept_ids = {
                concept_id
                for _role, _word, sense in role_senses
                for concept_id in sense.get("semantic_concept_ids", ())
            }
            evidence_rows: dict[str, dict[str, Any]] = {}
            contexts: set[str] = set()
            link_statuses: list[str] = []
            dependencies: set[str] = set()
            if structural_dependency:
                dependencies.add(structural_dependency)
            for role, word, sense in role_senses:
                if sense.get("finding_id"):
                    dependencies.add(str(sense["finding_id"]))
                contexts.update(str(item) for item in sense.get("context_ids", ()))
                status = str(sense.get("semantic_link_status", "UNLINKED"))
                if status not in {"UNLINKED", "LINKED"}:
                    link_statuses.append(status)
                for raw_evidence in sense.get("evidence", ()):
                    if not isinstance(raw_evidence, Mapping):
                        continue
                    evidence_id = str(raw_evidence.get("evidence_id", ""))
                    if not evidence_id:
                        continue
                    evidence_rows[evidence_id] = {
                        **dict(raw_evidence),
                        "role": role,
                        "word": str(word or ""),
                        "verified_fact": False,
                    }

            # Include evidence only from explicit relations/memberships incident to
            # the candidate concepts. The source assertion and its direction survive.
            for relation in relations:
                if relation.subject_id not in concept_ids and relation.object_id not in concept_ids:
                    continue
                for evidence_id in relation.evidence_ids:
                    item = evidence_by_id.get(evidence_id)
                    if item is not None:
                        evidence_rows[evidence_id] = {
                            "evidence_id": item.evidence_id,
                            "source_id": item.source_id,
                            "support_status": item.support_status,
                            "evidence_type": item.evidence_type,
                            "verified_fact": False,
                            "relationship_id": relation.relation_id,
                            "relationship_predicate": relation.predicate,
                            "relationship_direction": relation.direction,
                        }
            for membership in memberships:
                if membership.member_id not in concept_ids and membership.category_id not in concept_ids:
                    continue
                for evidence_id in membership.evidence_ids:
                    item = evidence_by_id.get(evidence_id)
                    if item is not None:
                        evidence_rows[evidence_id] = {
                            "evidence_id": item.evidence_id,
                            "source_id": item.source_id,
                            "support_status": item.support_status,
                            "evidence_type": item.evidence_type,
                            "verified_fact": False,
                            "relationship_id": membership.membership_id,
                            "relationship_predicate": membership.predicate,
                            "relationship_direction": membership.direction,
                        }

            # Frame-level evidence and context are attached independently of
            # whether a frame is executable. An incomplete frame is still useful
            # evidence about the current interpretation, but it is not executable.
            for frame in frame_matches:
                frame_id = str(getattr(frame, "frame_id", ""))
                frame_status = str(getattr(frame, "status", "PRESERVED_ONLY"))
                contexts.update(str(item) for item in routed.context_by_record.get(frame_id, ()))
                for evidence_id in routed.evidence_by_record.get(frame_id, ()):
                    item = evidence_by_id.get(evidence_id)
                    if item is not None:
                        evidence_rows[evidence_id] = {
                            "evidence_id": item.evidence_id,
                            "source_id": item.source_id,
                            "support_status": item.support_status,
                            "evidence_type": item.evidence_type,
                            "verified_fact": False,
                            "predicate_frame_id": frame_id,
                            "predicate_frame_status": frame_status,
                        }

            evidence_values = tuple(evidence_rows[key] for key in sorted(evidence_rows))
            evidence_statuses = {str(item.get("support_status", "UNASSESSED")) for item in evidence_values}
            supporting = sum(item == "SUPPORTS" for item in evidence_statuses)
            contradicting = sum(item == "CONTRADICTS" for item in evidence_statuses)
            evidence_conflict = supporting > 0 and contradicting > 0
            evidence_score = sum(
                1.0 if item.get("support_status") == "SUPPORTS"
                else -1.0 if item.get("support_status") == "CONTRADICTS"
                else 0.0
                for item in evidence_values
            )
            if evidence_conflict:
                assertion_status = "CONFLICTED"
            elif contradicting:
                assertion_status = "CONTRADICTED"
            elif link_statuses:
                assertion_status = min(link_statuses)
            elif evidence_statuses and evidence_statuses.issubset({"SUPPORTS"}):
                assertion_status = "SUPPORTED"
            elif evidence_statuses:
                assertion_status = "UNASSESSED"
            else:
                assertion_status = "UNASSESSED"

            semantic_roles = {
                role: {
                    "word": str(word) if word is not None else None,
                    "gloss": sense.get("gloss"),
                    "meaning_id": sense.get("meaning_id"),
                    "semantic_concept_ids": list(sense.get("semantic_concept_ids", ())),
                    "link_status": sense.get("semantic_link_status", "UNLINKED"),
                }
                for role, word, sense in role_senses
            }
            feedback_requests: list[dict[str, Any]] = []
            for role, word, sense in role_senses:
                status = str(sense.get("semantic_link_status", "UNLINKED"))
                if word and status in {
                    "MISSING", "AMBIGUOUS", "CONFLICTED", "CONTRADICTED",
                    "UNRESOLVED", "CANDIDATE", "NEUTRAL", "UNASSESSED",
                }:
                    feedback_requests.append({
                        "target_module": self.module_id,
                        "feedback_kind": "SEMANTIC_LINK_" + status,
                        "query": str(word),
                        "record_id": sense.get("meaning_id"),
                        "reason": (
                            "semantic composition retained a non-final lexical-to-concept "
                            "link status; retrieve alternatives without choosing a winner"
                        ),
                    })
            if evidence_conflict:
                feedback_requests.append({
                    "target_module": self.module_id,
                    "feedback_kind": "CONTRADICTORY_SEMANTIC_EVIDENCE",
                    "query": str(verb_word or ""),
                    "record_id": next(iter(sorted(concept_ids)), None),
                    "reason": "both supporting and contradicting source evidence are attached to this interpretation",
                })
            if len(subject_senses) > 1 and not any(item.get("context_ids") for item in subject_senses):
                feedback_requests.append({
                    "target_module": "ore.blackboard.lexical_specialist",
                    "feedback_kind": "MISSING_DISAMBIGUATING_CONTEXT",
                    "query": str(subject_word or ""),
                    "reason": "multiple subject meanings remain without an explicit disambiguating context",
                })
            if len(object_senses) > 1 and not any(item.get("context_ids") for item in object_senses):
                feedback_requests.append({
                    "target_module": "ore.blackboard.lexical_specialist",
                    "feedback_kind": "MISSING_DISAMBIGUATING_CONTEXT",
                    "query": str(object_word or ""),
                    "reason": "multiple object meanings remain without an explicit disambiguating context",
                })
            if routed is not None and verb_word and not frame_matches:
                feedback_requests.append({
                    "target_module": self.module_id,
                    "feedback_kind": "MISSING_PREDICATE_FRAME",
                    "query": str(verb_word),
                    "reason": "no exact USG predicate frame was available for the predicate",
                })
            elif any(
                str(getattr(frame, "status", "PRESERVED_ONLY")) in {"UNRESOLVED", "INCOMPLETE"}
                for frame in frame_matches
            ):
                feedback_requests.append({
                    "target_module": self.module_id,
                    "feedback_kind": "UNRESOLVED_PREDICATE_FRAME",
                    "query": str(verb_word),
                    "record_id": next(
                        str(frame.frame_id) for frame in frame_matches
                        if str(getattr(frame, "status", "PRESERVED_ONLY")) in {"UNRESOLVED", "INCOMPLETE"}
                    ),
                    "reason": (
                        "an exact predicate frame exists but has unresolved or incomplete fields; "
                        "preserve it as a non-executable alternative"
                    ),
                })
            all_feedback_requests.extend(feedback_requests)

            usg_references = [
                reference for _role, _word, sense in role_senses
                for reference in sense.get("usg_references", ())
            ]
            frame_ids = tuple(str(item.frame_id) for item in frame_matches)
            findings.append({
                "field": "semantic_hypotheses",
                "finding_type": "semantic_proposition",
                "payload": {
                    "proposition": proposition,
                    "candidate": proposition,
                    "predicate": verb_word,
                    "agent": subject_word,
                    "agent_sense": subject_sense["gloss"],
                    "patient": object_word,
                    "patient_sense": object_sense["gloss"],
                    "semantic_roles": semantic_roles,
                    "semantic_concept_ids": sorted(concept_ids),
                    "usg_evidence": list(evidence_values),
                    "usg_evidence_score": evidence_score,
                    "usg_evidence_score_calibrated_probability": False,
                    "evidence_conflict": evidence_conflict,
                    "evidence_assertion_status": assertion_status,
                    "context_ids": sorted(contexts),
                    "predicate_frame_ids": list(frame_ids),
                    "predicate_frame_statuses": [
                        getattr(item, "status", "PRESERVED") for item in frame_matches
                    ],
                    "usg_feedback_received": [
                        item for item in received_feedback
                        if not item.get("query")
                        or str(item.get("query")).casefold() in {
                            str(subject_word or "").casefold(),
                            str(object_word or "").casefold(),
                            str(verb_word or "").casefold(),
                        }
                    ],
                    "usg_feedback_requests": feedback_requests,
                    "memory_context": memory_context,
                    "memory_context_policy": (
                        "context_only_not_usg_evidence_or_verification"
                    ),
                },
                "source": "module_inference",
                "rules_applied": (
                    "predicate_argument_composition",
                    "compare_supporting_and_contradicting_evidence",
                    "preserve_ambiguous_and_unresolved_alternatives",
                    "do_not_promote_evidence_to_verified_fact",
                ),
                "dependencies": sorted(dependencies),
                "usg_references": usg_references,
                "evidence": list(evidence_values),
            })

        if native_composition is not None and findings:
            findings[0]["payload"]["native_semantic_composition"] = native_composition
            findings[0]["payload"]["native_semantic_composition_owner"] = True
            for finding in findings[1:]:
                finding["payload"]["native_semantic_composition_ref"] = native_composition.get("sequence_id")
        competing = len(findings) > 1
        diagnostics = {
            "native_semantic_composition": native_composition_diagnostics,
            "competing_interpretations": competing,
            "proposition_count": len(findings),
            "proposition_limit": self.MAX_PROPOSITIONS,
            "evidence_is_calibrated_probability": False,
            "usg_evidence_conflicts": sum(
                bool(item["payload"]["evidence_conflict"]) for item in findings
            ),
            "feedback_requests": len(all_feedback_requests),
            "feedback_received": len(received_feedback),
            "usg_feedback_received": [dict(item) for item in received_feedback],
            "usg_routing": (
                {
                    "cache_hits": routed.cache_hits,
                    "cache_misses": routed.cache_misses,
                    "domains": list(routed.domains),
                    "record_count": routed.record_count,
                } if routed is not None else {"available": False}
            ),
        }
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.SUCCESS,
            artifacts=(self._batch(
                findings, context.run_id, self.module_id, diagnostics,
            ),),
            diagnostics=diagnostics,
            provenance={
                "upstream": "syntactic_hypotheses",
                "native_semantic_composition": (
                    "ore_semantic_composition.SemanticCompositionProcessor"
                    if native_composition is not None else native_composition_diagnostics.get("reason")
                ),
                "usg_source_mutation_performed": False,
                "evidence_interpretation": "source support status only; not fact verification",
                "numeric_semantic_features_inferred": False,
            },
        )


class _BlackboardMemoryStoreView:
    """Expose persistent Point 7 memories and task-local examples through one read interface."""

    def __init__(self, persistent_store: Any | None, supplied_episodes: Any = ()) -> None:
        """Bind a caller-owned Point 7 store and immutable task-level episode examples."""
        self.persistent_store = persistent_store
        self.supplied_episodes = tuple(dict(item) for item in supplied_episodes or ())

    def episodes(self) -> list[dict[str, Any]]:
        """Return persistent episodes plus normalized task-local examples without mutating either."""
        records = (
            [dict(item) for item in self.persistent_store.episodes()]
            if self.persistent_store is not None else []
        )
        for index, raw in enumerate(self.supplied_episodes):
            item = dict(raw)
            item.setdefault("trace_id", str(item.get("memory_id") or f"caller-memory-{index}"))
            item.setdefault("sequence_id", "caller_supplied_memory")
            item.setdefault("event_core", {
                "text": item.get("text", item.get("summary", "")),
                "keywords": list(item.get("keywords", ())),
            })
            item.setdefault("trace_strength", 0.5)
            item.setdefault("confidence", 0.5)
            item.setdefault("source_reference", "caller_supplied_memory_store")
            item.setdefault("source_provenance", ["reported"])
            item.setdefault("relations", ())
            item.setdefault("context", {})
            records.append(item)
        return records

    def semantic_records(self) -> list[dict[str, Any]]:
        """Return semantic records only from the persistent Point 7 store."""
        if self.persistent_store is None:
            return []
        return [dict(item) for item in self.persistent_store.semantic_records()]

    def add_episode(self, sequence_id: str, payload: Mapping[str, Any]) -> str:
        """Persist an explicitly authorized episode through the caller-owned Point 7 store."""
        if self.persistent_store is None:
            raise RuntimeError("durable Point 7 memory store is not configured")
        return self.persistent_store.add_episode(sequence_id, payload)


    def feedback_events(self) -> list[dict[str, Any]]:
        """Return the append-only Point 7 corrective-feedback event log."""
        if self.persistent_store is None:
            return []
        reader = getattr(self.persistent_store, "feedback_events", None)
        if not callable(reader):
            return []
        return [dict(item) for item in reader()]

    def add_feedback(self, sequence_id: str, payload: Mapping[str, Any]) -> str | None:
        """Append one feedback request when the injected store exposes Point 7 feedback persistence."""
        if self.persistent_store is None:
            return None
        writer = getattr(self.persistent_store, "add_feedback", None)
        if not callable(writer):
            return None
        return str(writer(sequence_id, payload))


class MemorySpecialist(_ReferenceSpecialist):
    """Retrieve prior Point 7 memories and explicitly encode supported episodic records."""

    module_id = "ore.blackboard.memory_specialist"
    write_fields = {
        "memory_out": "retrieved_memories",
        "working_memory_out": "working_memory",
    }
    subscription_fields = ("semantic_hypotheses", "unresolved_questions")
    sensitivity_weights = {"semantic_hypotheses": 1.0, "unresolved_questions": 0.7}
    activation_threshold = 0.0

    def __init__(self, memory_store: Any | None = None, config: Any | None = None) -> None:
        """Bind an optional caller-owned Point 7 store; retrieval remains read-only by default."""
        from ore_memory_integration import MemoryIntegrationConfig

        if memory_store is not None:
            required = ("episodes", "semantic_records", "add_episode")
            missing = [name for name in required if not callable(getattr(memory_store, name, None))]
            if missing:
                raise TypeError(
                    "memory_store must implement the Point7MemoryStore interface; "
                    f"missing methods: {missing}"
                )
        self.memory_store = memory_store
        self.memory_config = config or MemoryIntegrationConfig()
        self.encoding_policy = None

    def describe(self) -> ModuleManifest:
        """Return the specialist declaration for native Point 7 memory integration."""
        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="Point 7 episodic and semantic memory specialist",
                package_path=self.package_path,
            ),
            responsibilities=(
                "Retrieve prior episodic and semantic records through ORE's Point 7 memory adapters.",
                "Use semantic propositions, roles, concepts and current task goals as retrieval cues.",
                "Publish bounded active-memory references into the shared working-memory state.",
                "Deactivate stale Point 7 references without deleting long-term memories or other modules' working state.",
                "Keep accepted semantic knowledge separate from pending or unresolved candidates.",
                "Encode episodic input only after an explicit task-level request and provenance-policy approval.",
            ),
            input_ports=(
                InputPort("input_root", BLACKBOARD_INPUT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
                InputPort("workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
                InputPort("memory_store", BLACKBOARD_MEMORY_STORE_CONTRACT, ("1.0.0",),
                          required=False, expected_data_type="builtins.dict"),
            ),
            output_ports=(
                OutputPort("memory_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                           "builtins.dict", "Ranked episodic and semantic memory evidence."),
                OutputPort("working_memory_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                           "builtins.dict", "Bounded active memory references and retention state."),
            ),
            capabilities=("memory.episodic_retrieval",),
            dependencies=(ModuleDependency("ore.blackboard.semantic_specialist", required=True),),
            limitations=(
                "A persistent Point7MemoryStore must be injected to enable durable reads and writes.",
                "Current inputs are never encoded unless memory_encoding_request.requested is explicitly true.",
                "Encoding stores episodic records only; it does not promote sentence interpretations into accepted semantic knowledge.",
                "Text-derived blackboard representations are not fabricated into sensory vectors for the separate hippocampal feature encoder.",
                "Retrieval scores rank cue compatibility and are not probabilities of truth or memory accuracy.",
                "Working-memory activation controls availability, not truth, confidence, or long-term retention.",
            ),
        )

    @staticmethod
    def _semantic_cues(semantics: list[Mapping[str, Any]]) -> tuple[dict[str, Any], set[str], list[dict[str, Any]]]:
        """Extract transparent event cues and compact semantic graph records from hypotheses."""
        event_cues: dict[str, Any] = {"propositions": [], "relations": [], "concept_ids": []}
        lexical_cues: set[str] = set()
        interpretation_records: list[dict[str, Any]] = []
        for structure in semantics:
            record = {
                key: structure.get(key)
                for key in ("predicate", "agent", "patient", "semantic_roles", "semantic_concept_ids")
                if structure.get(key) is not None
            }
            if record:
                event_cues["propositions"].append(record)
            for key in ("predicate", "agent", "patient"):
                value = structure.get(key)
                if value:
                    lexical_cues.update(
                        token.casefold() for token in re.findall(r"\w+", str(value))
                    )
            event_cues["concept_ids"].extend(
                str(item) for item in structure.get("semantic_concept_ids", ()) if item
            )
            native = structure.get("native_semantic_composition")
            if isinstance(native, Mapping):
                graph = native.get("sentence_representation", {})
                if isinstance(graph, Mapping):
                    nodes = graph.get("nodes", ())
                    edges = graph.get("edges", ())
                    event_cues["relations"].extend(
                        dict(item) for item in edges if isinstance(item, Mapping)
                    )
                    record["semantic_graph_node_count"] = len(nodes) if isinstance(nodes, (list, tuple)) else 0
                record["native_propositions"] = [
                    dict(item) for item in native.get("propositions", ())
                    if isinstance(item, Mapping)
                ]
            interpretation_records.append(record)
        event_cues["concept_ids"] = sorted(set(event_cues["concept_ids"]))
        return event_cues, lexical_cues, interpretation_records

    @staticmethod
    def _has_unresolved_interpretation(
        semantics: list[Mapping[str, Any]], unresolved_questions: list[Mapping[str, Any]],
    ) -> bool:
        """Prevent durable encoding when the active reading contains unresolved ambiguity or conflict."""
        if len(semantics) != 1:
            return True
        nonfinal = {
            "MISSING", "AMBIGUOUS", "CONFLICTED", "CONTRADICTED",
            "UNRESOLVED", "CANDIDATE", "NEUTRAL", "UNASSESSED", "UNLINKED",
        }
        for structure in semantics:
            if structure.get("evidence_conflict") or structure.get("unresolved", False):
                return True
            if str(structure.get("evidence_assertion_status", "")).upper() in nonfinal:
                return True
            roles = structure.get("semantic_roles", {})
            if isinstance(roles, Mapping) and any(
                str(item.get("link_status", "UNLINKED")).upper() in nonfinal
                for item in roles.values() if isinstance(item, Mapping)
            ):
                return True
        return any(
            item.get("resolved") is False
            or str(item.get("status", "")).casefold() == "unresolved"
            for item in unresolved_questions
        )

    @staticmethod
    def _feedback_requests(semantics: list[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
        """Collect structured feedback requests without translating them into evidence."""
        collected: dict[str, dict[str, Any]] = {}
        for structure in semantics:
            nested = structure.get("payload", {})
            requests = structure.get("usg_feedback_requests", ())
            if not requests and isinstance(nested, Mapping):
                requests = nested.get("usg_feedback_requests", ())
            if not isinstance(requests, (list, tuple)):
                continue
            for request in requests:
                if not isinstance(request, Mapping):
                    continue
                kind = str(request.get("feedback_kind", "")).strip()
                query = str(request.get("query", "")).strip()
                target = str(request.get("target_module", "ore.blackboard.semantic_specialist")).strip()
                if not kind or not query or not target:
                    continue
                record_id = str(request.get("record_id", "")).strip() or None
                key = sha256_json({
                    "target_module": target,
                    "feedback_kind": kind,
                    "query": query.casefold(),
                    "record_id": record_id,
                })
                collected.setdefault(key, {
                    "feedback_key": key,
                    "event_type": "corrective_feedback_request",
                    "target_module": target,
                    "feedback_kind": kind,
                    "query": query,
                    "record_id": record_id,
                    "reason": str(request.get("reason", "")),
                    "status": "open",
                    "source_module": "ore.blackboard.semantic_specialist",
                    "source_finding_id": structure.get("finding_id"),
                    "evidence_kind": "unresolved_information_request",
                    "is_evidence_for_a_hypothesis": False,
                    "is_resolution": False,
                })
        return tuple(collected[key] for key in sorted(collected))

    @staticmethod
    def _feedback_matches_input(
        events: list[Mapping[str, Any]], lexical_cues: tuple[str, ...],
    ) -> tuple[dict[str, Any], ...]:
        """Return open historical feedback whose query overlaps explicit current input tokens."""
        current_tokens = {token.casefold() for token in lexical_cues}
        matches: dict[str, dict[str, Any]] = {}
        for event in events:
            if str(event.get("status", "open")).casefold() != "open":
                continue
            query = str(event.get("query", "")).casefold()
            query_tokens = set(re.findall(r"\w+", query))
            if not query_tokens.intersection(current_tokens):
                continue
            key = str(event.get("feedback_key") or sha256_json(dict(event)))
            matches.setdefault(key, dict(event))
        return tuple(matches[key] for key in sorted(matches))

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        """Retrieve through Point 7 and apply provenance-gated optional episodic encoding."""
        from ore_memory_integration import (
            MemoryEncodingPolicy,
            MemoryQuery,
            MemoryRetrievalCoordinator,
            WorkingMemoryAdapter,
        )
        from ore_workspace.working_memory import WorkingMemoryPolicy

        root = inputs["input_root"].payload
        snapshot = inputs["workspace_snapshot"].payload
        state = snapshot["state"]
        semantics = [
            item for item in state.get("semantic_hypotheses", ())
            if isinstance(item, Mapping)
        ]
        unresolved_questions = [
            item for item in state.get("unresolved_questions", ())
            if isinstance(item, Mapping)
        ]
        persistent_store = self.memory_store
        supplied = (
            inputs["memory_store"].payload.get("episodes", ())
            if "memory_store" in inputs else ()
        )
        encoding_request = (
            inputs["memory_store"].payload.get("encoding_request", {})
            if "memory_store" in inputs else {}
        )
        encoding_requested = (
            isinstance(encoding_request, Mapping)
            and encoding_request.get("requested") is True
        )
        memory_store = (
            _BlackboardMemoryStoreView(persistent_store, supplied)
            if persistent_store is not None or supplied or encoding_requested else None
        )
        if memory_store is None:
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={"reason": "point7_memory_store_not_configured_or_supplied"},
            )

        text = str(root.get("text", ""))
        task_id = str(root.get("task_id") or getattr(context, "task_id", "") or context.run_id)
        goal = str(root.get("goal") or "understand_sentence")
        event_cues, semantic_words, interpretation_records = self._semantic_cues(semantics)
        token_values = [
            str(item.get("token", "")) for item in root.get("tokens", ())
            if isinstance(item, Mapping) and item.get("token")
        ]
        lexical_cues = tuple(dict.fromkeys(
            [*token_values, *sorted(semantic_words)]
        ))
        context_ids = sorted({
            str(item)
            for structure in semantics
            for item in structure.get("context_ids", ())
            if item
        })
        query = MemoryQuery(
            sequence_id=task_id,
            text=text,
            goal=goal,
            lexical_cues=lexical_cues,
            event_cues=event_cues,
            context_cues={"goal": goal, "context_ids": context_ids},
            retrieval_limit=self.memory_config.max_retrieval_items,
        )
        batch = MemoryRetrievalCoordinator(memory_store, self.memory_config).retrieve(query)
        selected = WorkingMemoryAdapter(self.memory_config).select(batch.items, goal, text)
        active_ids = {item.memory_id for item in selected}
        retention_policy = WorkingMemoryPolicy(
            capacity=self.memory_config.max_active_memories,
        )
        working_memory_findings: list[dict[str, Any]] = []
        selected_scores: dict[str, float] = {}
        for evidence in batch.items:
            factors = {
                "goal": evidence.relevance_score if goal else 0.0,
                "recency": float(evidence.context.get("recency_score", 0.5)),
                "context": max(
                    evidence.relevance_score,
                    float(evidence.context.get("context_score", 0.0)),
                ),
                "unresolved": float(evidence.context.get("unresolved_importance", 0.0)),
            }
            score = retention_policy.retention_score(factors)
            selected_scores[evidence.memory_id] = score
            working_memory_findings.append({
                "field": "working_memory",
                "key": f"point7:{evidence.memory_id}",
                "finding_type": "active_memory_reference",
                "payload": {
                    "item_id": f"point7:{evidence.memory_id}",
                    "memory_id": evidence.memory_id,
                    "memory_type": evidence.memory_type,
                    "is_active": evidence.memory_id in active_ids,
                    "action": "activate" if evidence.memory_id in active_ids else "deactivate",
                    "retention_score": score,
                    "retention_factors": factors,
                    "verification_status": evidence.verification_status,
                    "confidence": evidence.confidence,
                    "relevance_score": evidence.relevance_score,
                    "source_reference": evidence.source_reference,
                    "independence_group": evidence.independence_group,
                    "task_id": task_id,
                },
                "source": "point7_working_memory_adapter",
                "rules_applied": (
                    "goal_recency_context_unresolved_retention",
                    "bounded_working_memory_capacity",
                    "activation_does_not_imply_truth",
                ),
                "dependencies": [
                    str(item.get("finding_id"))
                    for item in semantics if item.get("finding_id")
                ],
            })

        previous_point7 = {
            key: item for key, item in state.get("working_memory", {}).items()
            if isinstance(item, Mapping)
            and str(key).startswith("point7:")
            and bool(item.get("is_active", False))
        }
        # Every retrieved record already receives an active/inactive update above;
        # only previously active records absent from this retrieval batch need a
        # separate deactivation finding.
        current_point7 = {f"point7:{item.memory_id}" for item in batch.items}
        deactivated_ids: list[str] = []
        for key, previous in previous_point7.items():
            if key in current_point7:
                continue
            memory_id = str(previous.get("memory_id") or key.removeprefix("point7:"))
            deactivated_ids.append(memory_id)
            working_memory_findings.append({
                "field": "working_memory",
                "key": key,
                "finding_type": "inactive_memory_reference",
                "payload": {
                    "item_id": key,
                    "memory_id": memory_id,
                    "memory_type": previous.get("memory_type", "unknown"),
                    "is_active": False,
                    "action": "deactivate",
                    "deactivation_reason": "not_selected_for_current_task",
                    "task_id": task_id,
                },
                "source": "point7_working_memory_adapter",
                "rules_applied": ("deactivate_unselected_reference_without_deleting_memory",),
                "dependencies": (),
            })

        encoding_report: dict[str, Any] = {
            "requested": False,
            "allowed": False,
            "write_performed": False,
            "reason": "encoding_not_requested",
        }
        if isinstance(encoding_request, Mapping) and encoding_request.get("requested") is True:
            caller_payload = encoding_request.get("payload", {})
            safe_payload = dict(caller_payload) if isinstance(caller_payload, Mapping) else {}
            safe_payload["unresolved"] = bool(
                safe_payload.get("unresolved", False)
                or self._has_unresolved_interpretation(semantics, unresolved_questions)
            )
            encoding_report = {
                **MemoryEncodingPolicy().evaluate(requested=True, payload=safe_payload),
                "requested": True,
                "store_available": persistent_store is not None,
            }
            if encoding_report.get("allowed") and persistent_store is None:
                encoding_report.update({
                    "allowed": False,
                    "reason": "durable_point7_store_not_injected",
                    "write_performed": False,
                })
            elif encoding_report.get("allowed"):
                existing = next((
                    item for item in persistent_store.episodes()
                    if str(item.get("sequence_id", "")) == task_id
                ), None)
                if existing is not None:
                    encoding_report.update({
                        "write_performed": False,
                        "memory_id": str(existing.get("trace_id", "")),
                        "reason": "sequence_already_encoded_idempotently",
                    })
                else:
                    episode_payload = dict(safe_payload)
                    event_core = dict(episode_payload.get("event_core", {}))
                    event_core.setdefault("text", text)
                    event_core["ore_semantic_interpretations"] = interpretation_records
                    episode_payload["event_core"] = event_core
                    episode_payload["sequence_id"] = task_id
                    episode_payload.setdefault("context", {"goal": goal})
                    episode_payload["encoding_method"] = "point7_provenance_gated_episodic_storage"
                    memory_id = persistent_store.add_episode(task_id, episode_payload)
                    encoding_report.update({
                        "write_performed": True,
                        "memory_id": memory_id,
                        "reason": "explicit_supported_learning_request",
                    })

        current_feedback = self._feedback_requests(semantics)
        prior_feedback = memory_store.feedback_events()
        relevant_prior_feedback = self._feedback_matches_input(prior_feedback, lexical_cues)
        existing_feedback_keys = {
            str(item.get("feedback_key"))
            for item in prior_feedback if item.get("feedback_key")
        }
        persisted_feedback: list[dict[str, Any]] = []
        duplicate_feedback: list[str] = []
        unsupported_feedback_store: list[str] = []
        for request in current_feedback:
            key = str(request["feedback_key"])
            if key in existing_feedback_keys:
                duplicate_feedback.append(key)
                continue
            feedback_id = memory_store.add_feedback(task_id, request)
            if feedback_id is None:
                unsupported_feedback_store.append(key)
                continue
            persisted_feedback.append({
                "feedback_id": feedback_id,
                "feedback_key": key,
                "feedback_kind": request["feedback_kind"],
                "query": request["query"],
            })
            existing_feedback_keys.add(key)

        feedback_diagnostics = {
            "store_available": persistent_store is not None
            and callable(getattr(persistent_store, "add_feedback", None))
            and callable(getattr(persistent_store, "feedback_events", None)),
            "current_request_count": len(current_feedback),
            "persisted_count": len(persisted_feedback),
            "duplicate_open_requests_skipped": len(duplicate_feedback),
            "unsupported_store_count": len(unsupported_feedback_store),
            "prior_matching_open_requests": [
                {
                    "feedback_id": item.get("feedback_id"),
                    "feedback_key": item.get("feedback_key"),
                    "feedback_kind": item.get("feedback_kind"),
                    "query": item.get("query"),
                    "record_id": item.get("record_id"),
                    "reason": item.get("reason"),
                    "source_module": item.get("source_module"),
                }
                for item in relevant_prior_feedback
            ],
            "prior_matching_open_request_count": len(relevant_prior_feedback),
            "requests_are_evidence": False,
            "unobserved_requests_are_not_marked_resolved": True,
        }

        dependencies = sorted({
            str(item.get("finding_id"))
            for item in semantics if item.get("finding_id")
        })
        findings: list[dict[str, Any]] = []
        for evidence in batch.items:
            payload = evidence.to_dict()
            payload["active_for_working_memory"] = evidence.memory_id in active_ids
            payload["relevance_score_is_probability"] = False
            findings.append({
                "field": "retrieved_memories",
                "finding_type": f"{evidence.memory_type}_memory",
                "payload": payload,
                "source": "point7_memory_retrieval" if persistent_store is not None else "caller_supplied_memory_store",
                "rules_applied": (
                    "point7_episodic_and_semantic_retrieval",
                    "same_sequence_exclusion",
                    "verification_state_preservation",
                    "bounded_working_memory_selection",
                    "source_independence_preservation",
                ),
                "dependencies": dependencies,
                "confidence": evidence.confidence,
            })

        diagnostics = {
            "processor": "ore_memory_integration.MemoryRetrievalCoordinator",
            "point7_store_available": persistent_store is not None,
            "retrieval": batch.diagnostics,
            "retrieved_count": len(batch.items),
            "active_working_memory_reference_ids": sorted(active_ids),
            "working_memory_selection": [
                {
                    "memory_id": memory_id,
                    "retention_score": selected_scores[memory_id],
                    "active": memory_id in active_ids,
                }
                for memory_id in sorted(selected_scores)
            ],
            "working_memory_capacity": self.memory_config.max_active_memories,
            "deactivated_stale_memory_ids": sorted(deactivated_ids),
            "working_memory_context": WorkingMemoryAdapter(self.memory_config).to_context(selected),
            "episodic_count": sum(item.memory_type == "episodic" for item in batch.items),
            "semantic_count": sum(item.memory_type == "semantic" for item in batch.items),
            "pending_semantic_count": sum(
                item.memory_type == "semantic"
                and item.verification_status.casefold() not in {"accepted", "verified"}
                for item in batch.items
            ),
            "encoding": encoding_report,
            "feedback": feedback_diagnostics,
            "current_interpretation_persisted_as_semantic_fact": False,
        }
        feedback_activity = bool(
            persisted_feedback or relevant_prior_feedback
        )
        if (
            not findings and not working_memory_findings
            and not encoding_report.get("write_performed") and not feedback_activity
        ):
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics=diagnostics | {"reason": "no_relevant_memory_retrieved_or_encoded"},
            )
        all_findings = [*findings, *working_memory_findings]
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.SUCCESS,
            artifacts=(self._batch(all_findings, context.run_id, self.module_id, diagnostics),),
            diagnostics=diagnostics,
            provenance={
                "source": "point7_memory_integration",
                "long_term_store_mutated": bool(encoding_report.get("write_performed")),
                "feedback_event_store_mutated": bool(persisted_feedback),
                "current_sequence_excluded_from_recall": True,
            },
        )


class CorrectiveLearningSpecialist(_ReferenceSpecialist):
    """Run ORE's typed recurrent feedback controller on explicit hypotheses and evidence."""

    def _enrich_request_from_workspace(
        self,
        request: Any,
        snapshot: Mapping[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        """Add semantic conflict and information-gap signals without manufacturing evidence."""
        from dataclasses import replace

        from ore_corrective_learning import ConflictDimension

        state = snapshot.get("state", {}) if isinstance(snapshot, Mapping) else {}
        if not isinstance(state, Mapping):
            state = {}
        dimensions = list(request.compatibility_dimensions)
        seen_gaps: set[tuple[str, str, str | None]] = set()
        conflict_count = 0
        information_gap_count = 0
        feedback_request_count = 0
        unresolved_question_count = 0
        force_review = bool(request.force_review)
        semantic_records = tuple(
            item for item in state.get("semantic_hypotheses", ())
            if isinstance(item, Mapping)
        )

        for index, structure in enumerate(semantic_records):
            finding_id = str(structure.get("finding_id") or f"semantic-{index}")
            status = str(structure.get("evidence_assertion_status", "")).upper()
            is_conflict = bool(structure.get("evidence_conflict")) or status in {
                "CONFLICTED", "CONTRADICTED",
            }
            if is_conflict:
                contradicted = tuple(
                    str(item.get("evidence_id") or item.get("source_id") or "source-evidence")
                    for item in structure.get("usg_evidence", ())
                    if isinstance(item, Mapping)
                    and str(item.get("support_status", "")).upper() in {"CONTRADICTS", "CONTRADICTED"}
                )
                dimensions.append(ConflictDimension(
                    dimension="semantic_evidence_conflict",
                    compatibility_score=0.0,
                    weight=1.0,
                    source=f"blackboard_semantic_finding:{finding_id}",
                    affected_nodes=(finding_id,),
                    affected_modules=("semantic_processor",),
                    contradicting_evidence=contradicted,
                    details={
                        "evidence_assertion_status": status,
                        "evidence_conflict": bool(structure.get("evidence_conflict")),
                        "is_bayesian_evidence": False,
                        "source_finding_id": finding_id,
                    },
                ))
                conflict_count += 1
                force_review = True

            role_gaps: list[str] = []
            roles = structure.get("semantic_roles", {})
            if isinstance(roles, Mapping):
                for role, role_record in roles.items():
                    if not isinstance(role_record, Mapping):
                        continue
                    link_status = str(role_record.get("link_status", "")).upper()
                    if link_status in {
                        "MISSING", "AMBIGUOUS", "CONFLICTED", "CONTRADICTED",
                        "UNRESOLVED", "CANDIDATE", "NEUTRAL", "UNASSESSED", "UNLINKED",
                    }:
                        role_gaps.append(f"{role} lexical-semantic link is {link_status.lower()}")

            if (
                structure.get("unresolved")
                or status in {"UNRESOLVED", "CANDIDATE", "AMBIGUOUS", "MISSING", "UNASSESSED"}
                or role_gaps
            ):
                description = (
                    [str(structure.get("unresolved_reason"))]
                    if structure.get("unresolved_reason") else []
                ) + role_gaps
                if not description:
                    description = [f"semantic assertion remains {status.lower() or 'unresolved'}"]
                dimensions.append(ConflictDimension(
                    dimension="semantic_information_gap",
                    compatibility_score=None,
                    weight=1.0,
                    source=f"blackboard_semantic_finding:{finding_id}",
                    affected_nodes=(finding_id,),
                    affected_modules=("semantic_processor",),
                    missing_information=tuple(description),
                    details={
                        "evidence_assertion_status": status,
                        "is_bayesian_evidence": False,
                        "source_finding_id": finding_id,
                    },
                ))
                information_gap_count += 1
                force_review = True

            raw_requests = structure.get("usg_feedback_requests", ())
            nested = structure.get("payload", {})
            if not raw_requests and isinstance(nested, Mapping):
                raw_requests = nested.get("usg_feedback_requests", ())
            if isinstance(raw_requests, (list, tuple)):
                for item in raw_requests:
                    if not isinstance(item, Mapping):
                        continue
                    kind = str(item.get("feedback_kind", "")).strip()
                    query = str(item.get("query", "")).strip()
                    record_id = str(item.get("record_id", "")).strip() or None
                    target = str(item.get("target_module", "ore.blackboard.semantic_specialist")).strip()
                    if not kind or not query:
                        continue
                    key = (kind, query.casefold(), record_id)
                    if key in seen_gaps:
                        continue
                    seen_gaps.add(key)
                    request_kind = kind.upper()
                    dimension_name = (
                        "contextual_information_gap"
                        if "CONTEXT" in request_kind or "DISAMBIGUATING" in request_kind
                        else "knowledge_predicate_frame_gap"
                        if "PREDICATE" in request_kind or "FRAME" in request_kind
                        else "semantic_information_gap"
                    )
                    dimensions.append(ConflictDimension(
                        dimension=dimension_name,
                        compatibility_score=None,
                        weight=1.0,
                        source=f"blackboard_feedback_request:{target}:{kind}:{query.casefold()}",
                        affected_nodes=(finding_id,),
                        affected_modules=(target,),
                        missing_information=(f"{kind}: {query}",),
                        details={
                            "target_module": target,
                            "feedback_kind": kind,
                            "query": query,
                            "record_id": record_id,
                            "reason": str(item.get("reason", "")),
                            "is_bayesian_evidence": False,
                        },
                    ))
                    feedback_request_count += 1
                    information_gap_count += 1
                    force_review = True

        for index, question in enumerate(state.get("unresolved_questions", ())):
            if not isinstance(question, Mapping) or question.get("resolved") is True:
                continue
            question_requests = question.get("usg_feedback_requests", ())
            question_payload = question.get("payload", {})
            if not question_requests and isinstance(question_payload, Mapping):
                question_requests = question_payload.get("usg_feedback_requests", ())
            if isinstance(question_requests, (list, tuple)):
                for item in question_requests:
                    if not isinstance(item, Mapping):
                        continue
                    kind = str(item.get("feedback_kind", "")).strip()
                    query = str(item.get("query", "")).strip()
                    record_id = str(item.get("record_id", "")).strip() or None
                    target = str(item.get("target_module", "ore.blackboard.semantic_specialist")).strip()
                    if not kind or not query:
                        continue
                    key = (kind, query.casefold(), record_id)
                    if key in seen_gaps:
                        continue
                    seen_gaps.add(key)
                    request_kind = kind.upper()
                    dimension_name = (
                        "contextual_information_gap"
                        if "CONTEXT" in request_kind or "DISAMBIGUATING" in request_kind
                        else "knowledge_predicate_frame_gap"
                        if "PREDICATE" in request_kind or "FRAME" in request_kind
                        else "semantic_information_gap"
                    )
                    dimensions.append(ConflictDimension(
                        dimension=dimension_name,
                        compatibility_score=None,
                        weight=1.0,
                        source=f"blackboard_feedback_request:{target}:{kind}:{query.casefold()}",
                        affected_modules=(target,),
                        missing_information=(f"{kind}: {query}",),
                        details={
                            "target_module": target,
                            "feedback_kind": kind,
                            "query": query,
                            "record_id": record_id,
                            "reason": str(item.get("reason", "")),
                            "origin_question_id": question.get("question_id"),
                            "is_bayesian_evidence": False,
                        },
                    ))
                    feedback_request_count += 1
                    information_gap_count += 1
                    force_review = True

            question_text = str(question.get("question", "")).strip()
            if not question_text:
                continue
            question_id = str(question.get("question_id") or f"unresolved-question-{index}")
            key = ("UNRESOLVED_QUESTION", question_text.casefold(), question_id)
            if key in seen_gaps:
                continue
            seen_gaps.add(key)
            dimensions.append(ConflictDimension(
                dimension="unresolved_workspace_question",
                compatibility_score=None,
                weight=1.0,
                source=f"blackboard_unresolved_question:{question_id}",
                affected_modules=("semantic_processor",),
                missing_information=(question_text,),
                details={"question_id": question_id, "is_bayesian_evidence": False},
            ))
            unresolved_question_count += 1
            information_gap_count += 1
            force_review = True

        module_inputs = dict(request.module_inputs)
        effective_memory_store = self.memory_store or module_inputs.get("memory_store")
        memory_query_generated = False
        if effective_memory_store is not None:
            module_inputs.setdefault("memory_store", effective_memory_store)
            if "memory_query" not in module_inputs:
                from ore_memory_integration import MemoryQuery

                input_snapshot = dict(request.input_snapshot)
                text = str(
                    input_snapshot.get("text")
                    or request.correction_request.context
                    or request.initial_interpretation.get("statement")
                    or request.correction_request.hypotheses[0].statement
                )
                task_id = str(input_snapshot.get("task_id") or request.request_id)
                goal = str(
                    request.context.get("goal")
                    or request.correction_request.context
                    or "recurrent_corrective_review"
                )
                context_cues = dict(request.context)
                context_cues["initial_interpretation"] = dict(request.initial_interpretation)
                module_inputs["memory_query"] = MemoryQuery(
                    sequence_id=task_id,
                    text=text,
                    goal=goal,
                    lexical_cues=tuple(dict.fromkeys(
                        token.casefold() for token in re.findall(r"\w+", text)
                    )),
                    event_cues={},
                    context_cues=context_cues,
                )
                memory_query_generated = True

        enriched = replace(
            request,
            compatibility_dimensions=tuple(dimensions),
            force_review=force_review,
            module_inputs=module_inputs,
        )
        return enriched, {
            "semantic_record_count": len(semantic_records),
            "measured_conflict_signal_count": conflict_count,
            "unmeasured_information_gap_count": information_gap_count,
            "persisted_feedback_request_count": feedback_request_count,
            "unresolved_workspace_question_count": unresolved_question_count,
            "point7_store_available": effective_memory_store is not None,
            "point7_memory_query_generated": memory_query_generated,
            "force_review": force_review,
            "workspace_signals_are_bayesian_evidence": False,
        }

    module_id = "ore.blackboard.corrective_learning_specialist"
    write_fields = {"corrective_out": "corrective_learning"}
    subscription_fields = ("semantic_hypotheses", "unresolved_questions")
    sensitivity_weights = {"semantic_hypotheses": 1.0, "unresolved_questions": 1.0}
    # Typed corrective requests must not be stranded by a small relative delta.
    activation_threshold = 0.0

    def __init__(
        self,
        controller: Any | None = None,
        memory_store: Any | None = None,
    ) -> None:
        """Bind Point 24 and an optional caller-owned read-only Point 7 recall store."""
        if controller is None:
            from ore_corrective_learning import RecurrentFeedbackController
            controller = RecurrentFeedbackController(
                register_logger_annotations=False,
                auto_log=False,
            )
        if not callable(getattr(controller, "process", None)):
            raise TypeError("controller must expose process(RecurrentFeedbackRequest)")
        if memory_store is not None:
            missing = [
                name for name in ("episodes", "semantic_records")
                if not callable(getattr(memory_store, name, None))
            ]
            if missing:
                raise TypeError(f"memory_store must implement the Point 7 read interface; missing {missing}")
        self.controller = controller
        self.memory_store = memory_store

    def describe(self) -> ModuleManifest:
        """Declare the typed request input and the separate correction-history output."""
        from .bridge import BLACKBOARD_CORRECTIVE_REQUEST_CONTRACT

        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="Native Point 24 recurrent corrective-learning specialist",
                package_path=self.package_path,
            ),
            responsibilities=(
                "Run ORE's bounded recurrent feedback controller over a typed caller request.",
                "Retain initial and revised hypotheses, supplied evidence, conflict history and action trace.",
                "Publish the correction state separately without rewriting semantic hypotheses.",
            ),
            input_ports=(
                InputPort(
                    "corrective_request", BLACKBOARD_CORRECTIVE_REQUEST_CONTRACT,
                    ("1.0.0",), required=True, expected_data_type="builtins.dict",
                ),
                InputPort(
                    "workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT,
                    ("1.0.0",), required=True, expected_data_type="builtins.dict",
                ),
            ),
            output_ports=(
                OutputPort(
                    "corrective_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                    "builtins.dict", "Append-only Point 24 correction episode and operation trace.",
                ),
            ),
            capabilities=("cognition.corrective_learning",),
            dependencies=(ModuleDependency("ore.blackboard.semantic_specialist", required=True),),
            limitations=(
                "Only caller-supplied typed hypotheses, likelihoods, source reliability and compatibility dimensions are used.",
                "Semantic confidence, lexical overlap and open feedback requests are never converted into Bayesian evidence.",
                "Posterior concentration is not truth; independent verification requires an explicit verified target.",
                "The controller does not update model parameters or automatically promote workspace knowledge.",
                "Default biological simulation and SQLite auto-logging are disabled.",
                "An injected Point 7 store enables read-only contextual recall for context/knowledge conflicts.",
                "Recalled records become Point 24 evidence only when they already contain explicit hypothesis likelihoods.",
            ),
        )

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        """Run the typed request and publish the complete bounded Point 24 result."""
        from ore_corrective_learning import RecurrentFeedbackRequest

        artifact = inputs.get("corrective_request")
        request = artifact.payload.get("request") if artifact is not None else None
        if not isinstance(request, RecurrentFeedbackRequest):
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={"reason": "typed_recurrent_feedback_request_not_supplied"},
            )

        snapshot_artifact = inputs.get("workspace_snapshot")
        snapshot = snapshot_artifact.payload if snapshot_artifact is not None else {}
        request, workspace_signal_diagnostics = self._enrich_request_from_workspace(
            request, snapshot if isinstance(snapshot, Mapping) else {},
        )
        result = self.controller.process(request)
        payload = result.to_dict()
        payload["blackboard_workspace_signals"] = workspace_signal_diagnostics
        payload.update({
            "knowledge_promoted": False,
            "model_updated": False,
            "semantic_hypotheses_rewritten": False,
            "posterior_probability_is_calibrated_truth": False,
            "result_status": result.status,
        })
        finding = {
            "field": "corrective_learning",
            "finding_type": "recurrent_corrective_learning_episode",
            "payload": payload,
            "source": "ore_corrective_learning.RecurrentFeedbackController",
            "rules_applied": (
                "typed_caller_hypotheses_and_likelihoods_only",
                "point24_evidence_independence_checks",
                "bounded_recurrent_feedback_actions",
                "preserve_initial_interpretation",
                "no_automatic_knowledge_or_model_promotion",
            ),
            "dependencies": (),
        }
        diagnostics = {
            "processor": "ore_corrective_learning.RecurrentFeedbackController",
            "request_id": result.request_id,
            "status": result.status,
            "operation_count": len(result.operation_trace),
            "model_updated": False,
            "knowledge_promoted": False,
            "unresolved_question_count": len(result.episode.unresolved_questions),
            "workspace_signals": workspace_signal_diagnostics,
            "selected_hypothesis_id": result.episode.current_interpretation.get("interpretation_id"),
        }
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.SUCCESS,
            artifacts=(self._batch(
                [finding], context.run_id, self.module_id, diagnostics,
            ),),
            diagnostics=diagnostics,
            provenance={
                "source": "caller_typed_recurrent_feedback_request",
                "model_updated": False,
                "semantic_hypotheses_rewritten": False,
            },
        )


class VerificationSpecialist(_ReferenceSpecialist):
    """Register verification outcomes and unresolved questions (Step 21 demo)."""

    module_id = "ore.blackboard.verification_specialist"
    write_fields = {"verification_out": "unresolved_questions"}
    subscription_fields = ("semantic_hypotheses", "retrieved_memories")
    sensitivity_weights = {
        "semantic_hypotheses": 1.0, "retrieved_memories": 0.5,
    }
    # Verification follows semantic publication even when only a small fraction
    # of a large hypothesis collection changed.
    activation_threshold = 0.0

    def describe(self) -> ModuleManifest:
        """Return this specialist's validated manifest (Step 6)."""
        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="Reference verification specialist",
                package_path=self.package_path,
            ),
            responsibilities=(
                "Check semantic hypotheses against verification rules.",
                "Register unresolved questions for competing readings.",
            ),
            input_ports=(
                InputPort("workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT, ("1.0.0",),
                          required=True, expected_data_type="builtins.dict"),
                InputPort("verification_rules", BLACKBOARD_VERIFICATION_RULES_CONTRACT,
                          ("1.0.0",), required=False, expected_data_type="builtins.dict"),
            ),
            output_ports=(
                OutputPort("verification_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                           "builtins.dict", "Verification question findings."),
            ),
            capabilities=("cognition.verification",),
            limitations=(
                "Reference rule checker; verification is procedural, not empirical truth.",
            ),
        )

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        """Publish one unresolved question per open ambiguity or one verified record."""
        state = inputs["workspace_snapshot"].payload["state"]
        semantics = state.get("semantic_hypotheses", [])
        if not semantics:
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={"reason": "no semantic hypothesis is available yet"},
            )
        rules = ()
        if "verification_rules" in inputs:
            rules = tuple(
                dict(item) for item in inputs["verification_rules"].payload["rules"]
            )
        dependencies = {
            structure["finding_id"] for structure in semantics if structure.get("finding_id")
        }
        findings: list[dict[str, Any]] = []
        competing = len(semantics) > 1
        if competing:
            labels = sorted(str(structure.get("candidate", "")) for structure in semantics)
            feedback_requests: list[dict[str, Any]] = []
            seen_requests: set[tuple[str, str, str | None]] = set()
            for structure in semantics:
                for role_details in structure.get("semantic_roles", {}).values():
                    if not isinstance(role_details, Mapping):
                        continue
                    word = role_details.get("word")
                    status = str(role_details.get("link_status", "UNLINKED"))
                    meaning_id = role_details.get("meaning_id")
                    if word and status in {
                        "AMBIGUOUS", "MISSING", "CONFLICTED", "CONTRADICTED",
                        "UNRESOLVED", "CANDIDATE", "NEUTRAL", "UNASSESSED",
                    }:
                        key = ("ore.blackboard.lexical_specialist", str(word).casefold(), str(meaning_id) if meaning_id else None)
                        if key not in seen_requests:
                            seen_requests.add(key)
                            feedback_requests.append({
                                "target_module": "ore.blackboard.lexical_specialist",
                                "feedback_kind": "VERIFICATION_" + status + "_LEXICAL_MEANING",
                                "query": str(word),
                                "record_id": str(meaning_id) if meaning_id else None,
                                "reason": (
                                    "verification retained competing readings and found a non-final "
                                    "lexical-semantic link; retrieve context and alternatives"
                                ),
                            })
                for request in structure.get("usg_feedback_requests", ()):
                    if isinstance(request, Mapping):
                        key = (
                            str(request.get("target_module", "ore.blackboard.semantic_specialist")),
                            str(request.get("query", "")).casefold(),
                            str(request.get("record_id")) if request.get("record_id") else None,
                        )
                        if key not in seen_requests:
                            seen_requests.add(key)
                            feedback_requests.append(dict(request))
            findings.append({
                "field": "unresolved_questions",
                "key": "question:sense_ambiguity",
                "finding_type": "unresolved_question",
                "payload": {
                    "question_id": "question:sense_ambiguity",
                    "question": "Competing semantic readings remain; request context or source evidence before selecting a reading.",
                    "status": "unresolved",
                    "alternatives": labels,
                    "resolved": False,
                    "usg_feedback_requests": feedback_requests,
                },
                "source": "module_inference",
                "rules_applied": (
                    "competing_readings_check",
                    "request_missing_or_ambiguous_knowledge",
                    "preserve_alternatives_without_selection",
                ),
                "dependencies": sorted(dependencies),
            })
        else:
            structure = semantics[0]
            allowed = True
            for rule in rules:
                predicate = rule.get("requires_verb")
                if predicate and predicate != structure.get("predicate"):
                    continue
                if rule.get("forbid_unknown_arguments") and (
                    structure.get("patient_sense") == "unknown"
                    or structure.get("agent_sense") == "unknown"
                ):
                    allowed = False
            findings.append({
                "field": "unresolved_questions",
                "key": "verify:composition",
                "finding_type": "verification_record",
                "payload": {
                    "question_id": "verify:composition",
                    "question": "Single reading checked against verification rules.",
                    "status": "verified" if allowed else "rejected",
                    "resolved": allowed,
                    "proposition": structure.get("proposition"),
                },
                "source": "module_inference",
                "rules_applied": ("rule_set_check",) if rules else ("structural_check",),
                "dependencies": sorted(dependencies),
            })
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.SUCCESS,
            artifacts=(self._batch(
                findings, context.run_id, self.module_id, {"competing": competing},
            ),),
            diagnostics={"competing_readings": competing, "rules_supplied": bool(rules)},
            provenance={"upstream": "semantic_hypotheses"},
        )


def default_specialists(
    *, memory_store: Any | None = None, corrective_controller: Any | None = None,
) -> tuple[Any, ...]:
    """Return the production blackboard specialists backed by native ORE processors.

    The lexical and verification specialists remain reference implementations;
    syntax, semantic composition and optional neuro-symbolic reasoning use
    native ORE processors. An optional caller-owned Point 7 store and Point 24
    controller may be injected.
    """
    from .native_specialists import NativeSyntaxSpecialist, NeuroSymbolicSpecialist
    from .predictive_feedback import PredictiveCorrectiveLearningSpecialist

    return (
        LexicalSpecialist(),
        NativeSyntaxSpecialist(),
        SemanticSpecialist(),
        NeuroSymbolicSpecialist(),
        MemorySpecialist(memory_store=memory_store),
        PredictiveCorrectiveLearningSpecialist(
            controller=corrective_controller,
            memory_store=memory_store,
        ),
        VerificationSpecialist(),
    )


__all__ = [
    "FALLBACK_LEXICON",
    "LexicalSpecialist",
    "MemorySpecialist",
    "SemanticSpecialist",
    "SyntaxSpecialist",
    "VerificationSpecialist",
    "default_specialists",
]
