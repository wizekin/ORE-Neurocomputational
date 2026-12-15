"""Adapters that connect native ORE cognitive processors to the blackboard.

The blackboard remains the coordination and evidence-management layer. These
adapters delegate linguistic computation to the repository's actual ORE
pipelines and publish their complete inspectable outputs as workspace findings.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, ClassVar

from ore_contracts.module_manifest import (
    InputPort,
    ModuleDependency,
    ModuleIdentity,
    ModuleManifest,
    OutputPort,
)
from ore_contracts.module_protocol import ModuleResult, ModuleStatus
from ore_neurosymbolic.contracts import EpistemicStatus, SemanticFact
from ore_neurosymbolic.coordinator import NeuroSymbolicReasoningCoordinator
from ore_neurosymbolic.request_models import ReasoningRequest
from ore_syntax.contracts import SyntaxConfig, SyntaxRequest
from ore_syntax.pipeline import SyntaxProcessor

from .bridge import (
    BLACKBOARD_FINDING_BATCH_CONTRACT,
    BLACKBOARD_INPUT_CONTRACT,
    BLACKBOARD_NEUROSYMBOLIC_REQUEST_CONTRACT,
    BLACKBOARD_SNAPSHOT_CONTRACT,
)
from .specialists import _BLACKBOARD_PACKAGE_VERSION, _ReferenceSpecialist


class NativeSyntaxSpecialist(_ReferenceSpecialist):
    """Run ORE's nine-stage syntax processor inside the shared blackboard cycle.

    Lexical hypotheses produced upstream are converted into token-indexed POS
    evidence. The native parser's complete result, including dependency arcs,
    predicate arguments, ambiguity analysis and operation trace, is then
    published as one typed syntactic finding. No lexical evidence is rewritten.
    """

    module_id = "ore.blackboard.syntax_specialist"
    write_fields: ClassVar[dict[str, str]] = {"syntax_out": "syntactic_hypotheses"}
    subscription_fields = ("lexical_hypotheses",)
    sensitivity_weights: ClassVar[dict[str, float]] = {"lexical_hypotheses": 1.0}
    # Any genuine lexical update must activate the dependent parser. Relative
    # collection deltas can be small for long inputs, so a 0.5 threshold can
    # silently strand the cognitive pathway after lexical processing.
    activation_threshold = 0.0

    def __init__(self, processor: SyntaxProcessor | None = None) -> None:
        self.processor = processor or SyntaxProcessor(config=SyntaxConfig(simulate_biology=False))

    def describe(self) -> ModuleManifest:
        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="ORE native syntax pipeline specialist",
                package_path="ore_blackboard.native_specialists",
            ),
            responsibilities=(
                "Run the native ORE nine-stage syntax processor over the current input.",
                "Use upstream lexical hypotheses as token-indexed POS evidence.",
                "Publish dependency structure, predicate arguments, ambiguity and operation trace.",
            ),
            input_ports=(
                InputPort(
                    "input_root", BLACKBOARD_INPUT_CONTRACT, ("1.0.0",),
                    required=True, expected_data_type="builtins.dict",
                ),
                InputPort(
                    "workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT, ("1.0.0",),
                    required=True, expected_data_type="builtins.dict",
                ),
            ),
            output_ports=(
                OutputPort(
                    "syntax_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                    "builtins.dict",
                    "Complete output from ore_syntax.SyntaxProcessor.",
                ),
            ),
            capabilities=("language.syntax_parsing", "language.dependency_analysis"),
            dependencies=(ModuleDependency("ore.blackboard.lexical_specialist", required=True),),
            limitations=(
                "Uses the current English-oriented rule-based ORE syntax prototype.",
                "POS and parse scores are model scores, not corpus-calibrated probabilities.",
                "LIF simulation is disabled in this coordinator adapter; the functional parser runs.",
            ),
        )

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        root = inputs["input_root"].payload
        state = inputs["workspace_snapshot"].payload["state"]
        token_records = list(root.get("tokens", ()))
        tokens = [str(item["token"]) for item in token_records if item.get("token")]
        if not tokens:
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={"reason": "input_root_contains_no_tokens"},
            )

        lexical = state.get("lexical_hypotheses", {})
        lexical_evidence: dict[int, dict[str, dict[str, float]]] = {}
        dependencies: set[str] = set()
        for index, token in enumerate(tokens):
            records = lexical.get(token.casefold(), ())
            pos_scores: dict[str, float] = {}
            for record in records:
                pos = str(record.get("part_of_speech", "")).strip().upper()
                if pos and pos != "UNKNOWN":
                    try:
                        score = float(record.get("confidence", 0.6))
                    except (TypeError, ValueError):
                        score = 0.6
                    pos_scores[pos] = max(pos_scores.get(pos, 0.0), min(1.0, max(0.0, score)))
                finding_id = record.get("finding_id")
                if finding_id:
                    dependencies.add(str(finding_id))
            if pos_scores:
                lexical_evidence[index] = pos_scores

        request = SyntaxRequest(
            sequence_id=str(root.get("task_id") or context.run_id),
            tokens=tokens,
            language="en",
            lexical_evidence=lexical_evidence,
            source_reference=str(root.get("input_digest") or ""),
        )
        result = self.processor.process(request)
        serialized = result.to_dict()

        first_predicate = result.predicate_arguments[0] if result.predicate_arguments else {}
        subject = (first_predicate.get("subjects") or [{}])[0].get("token")
        patient = (first_predicate.get("objects") or [{}])[0].get("token")
        predicate = first_predicate.get("predicate")

        finding = {
            "field": "syntactic_hypotheses",
            "finding_type": "native_ore_syntax_result",
            "payload": {
                "schema": serialized["schema"],
                "parse": serialized["constituency_tree"],
                "candidate": serialized["hierarchy"],
                "subject": subject,
                "verb": predicate,
                "object": patient,
                "predicate": predicate,
                "agent": subject,
                "patient": patient,
                "tokens": serialized["tokens"],
                "selected_pos": serialized["selected_pos"],
                "phrases": serialized["phrases"],
                "dependency_arcs": serialized["dependency_arcs"],
                "predicate_arguments": serialized["predicate_arguments"],
                "thematic_roles": serialized["thematic_roles"],
                "ambiguity": serialized["ambiguity"],
                "long_distance_dependencies": serialized["long_distance_dependencies"],
                "operation_trace": serialized["operation_trace"],
                "diagnostics": serialized["diagnostics"],
                "metadata": serialized["metadata"],
                "native_result": serialized,
            },
            "source": "ore_syntax.SyntaxProcessor",
            "rules_applied": (
                "native_ore_syntax_pipeline",
                "upstream_lexical_evidence_integration",
                "preserve_parse_alternatives_and_operation_trace",
            ),
            "dependencies": sorted(dependencies),
            "notes": (
                "Native ORE syntax output. Scores are not calibrated probabilities; "
                "unresolved ambiguity is retained in the result."
            ),
        }
        diagnostics = {
            "processor": "ore_syntax.SyntaxProcessor",
            "token_count": len(tokens),
            "operation_count": len(result.operation_trace),
            "dependency_tree_valid": result.diagnostics.get("dependency_tree_valid", False),
            "unresolved_pos_count": result.diagnostics.get("unresolved_pos_count", 0),
            "unresolved_long_distance_count": result.diagnostics.get(
                "unresolved_long_distance_count", 0
            ),
            "lexical_evidence_token_count": len(lexical_evidence),
            "functional_parser_executed": True,
            "lif_simulation_enabled": False,
        }
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.SUCCESS,
            artifacts=(self._batch([finding], context.run_id, self.module_id, diagnostics),),
            diagnostics=diagnostics,
            provenance={
                "processor": "ore_syntax.SyntaxProcessor",
                "upstream_evidence": "ore.blackboard.lexical_specialist",
                "input_digest": root.get("input_digest"),
            },
        )


class NeuroSymbolicSpecialist(_ReferenceSpecialist):
    """Run Point 3 reasoning over the current blackboard semantic hypotheses.

    Caller-supplied typed facts and rules remain explicit. Accepted blackboard
    semantic hypotheses are projected into HYPOTHESIS-tagged SemanticFact
    records with original finding IDs as source references. The Point 3 engine
    retains its bounded proof workspace; outputs return through the Point 1
    artifact bridge into the authoritative cognitive workspace.
    """

    module_id = "ore.blackboard.neurosymbolic_reasoning_specialist"
    write_fields: ClassVar[dict[str, str]] = {
        "reasoning_out": "semantic_hypotheses",
        "reasoning_questions": "unresolved_questions",
        "reasoning_trace": "artifact_references",
    }
    subscription_fields = (
        "syntactic_hypotheses", "semantic_hypotheses",
        "retrieved_memories", "working_memory",
    )
    sensitivity_weights: ClassVar[dict[str, float]] = {
        "syntactic_hypotheses": 1.0, "semantic_hypotheses": 0.5,
        "retrieved_memories": 0.5, "working_memory": 0.4,
    }
    activation_threshold = 0.0
    timeout_seconds = 45.0

    def __init__(self, coordinator: NeuroSymbolicReasoningCoordinator | None = None) -> None:
        self.coordinator = coordinator

    def describe(self) -> ModuleManifest:
        return ModuleManifest(
            identity=ModuleIdentity(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                module_name="ORE neuro-symbolic reasoning workspace specialist",
                package_path="ore_blackboard.native_specialists",
            ),
            responsibilities=(
                "Run the existing Point 3 symbolic reasoning, proof, ambiguity and conflict pipeline.",
                "Use semantic hypotheses from the current blackboard snapshot as source-linked hypotheses.",
                "Publish derived conclusions, unresolved conflicts and the complete reasoning trace through Point 1.",
            ),
            input_ports=(
                InputPort(
                    "workspace_snapshot", BLACKBOARD_SNAPSHOT_CONTRACT, ("1.0.0",),
                    required=True, expected_data_type="builtins.dict",
                ),
                InputPort(
                    "neurosymbolic_request", BLACKBOARD_NEUROSYMBOLIC_REQUEST_CONTRACT, ("1.0.0",),
                    required=True, expected_data_type="builtins.dict",
                ),
            ),
            output_ports=(
                OutputPort(
                    "reasoning_out", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                    "builtins.dict", "Point 3 conclusions as semantic hypotheses.",
                ),
                OutputPort(
                    "reasoning_questions", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                    "builtins.dict", "Point 3 conflicts and ambiguity as unresolved questions.",
                ),
                OutputPort(
                    "reasoning_trace", BLACKBOARD_FINDING_BATCH_CONTRACT, "1.0.0",
                    "builtins.dict", "Point 3 proof, operation and reproducibility trace.",
                ),
            ),
            capabilities=("reasoning.neurosymbolic",),
            dependencies=(ModuleDependency("ore.blackboard.semantic_specialist", required=True),),
            limitations=(
                "The Point 3 engine's run-local proof workspace is not the authoritative ORE workspace.",
                "Only structured semantic hypotheses with finding IDs are projected into reasoning facts.",
                "Workspace-derived facts are tagged HYPOTHESIS and cannot silently become verified facts.",
                "Caller-supplied rules and facts must be explicit typed ReasoningRequest inputs.",
            ),
        )

    @staticmethod
    def _workspace_facts(
        state: Mapping[str, Any],
    ) -> tuple[tuple[SemanticFact, ...], dict[str, str], int]:
        """Project only source-linked predicate/argument structures into hypothesis facts."""
        raw_records = state.get("semantic_hypotheses", ())
        if isinstance(raw_records, Mapping):
            records: list[Any] = []
            for value in raw_records.values():
                if isinstance(value, Mapping):
                    records.append(value)
                elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                    records.extend(value)
        elif isinstance(raw_records, Sequence) and not isinstance(raw_records, (str, bytes)):
            records = list(raw_records)
        else:
            records = []

        facts: list[SemanticFact] = []
        source_by_fact: dict[str, str] = {}
        skipped = 0
        for record in records:
            if not isinstance(record, Mapping):
                skipped += 1
                continue
            payload = record.get("payload")
            payload = payload if isinstance(payload, Mapping) else record
            finding_id = record.get("finding_id") or payload.get("finding_id")
            subject = payload.get("agent") or payload.get("subject")
            predicate = payload.get("predicate") or payload.get("verb")
            object_value = payload.get("patient") or payload.get("object")
            if not (
                isinstance(finding_id, str) and finding_id
                and isinstance(subject, str) and subject
                and isinstance(predicate, str) and predicate
                and isinstance(object_value, str) and object_value
            ):
                skipped += 1
                continue
            fact_id = f"blackboard:{finding_id}"
            raw_qualifiers = payload.get("qualifiers", {})
            qualifiers = dict(raw_qualifiers) if isinstance(raw_qualifiers, Mapping) else {}
            for qualifier_name in (
                "agent_sense", "predicate_sense", "patient_sense",
                "semantic_concept_ids", "predicate_frame_ids",
                "predicate_frame_statuses", "context_ids", "usg_evidence",
            ):
                if qualifier_name in payload:
                    qualifiers[qualifier_name] = payload[qualifier_name]
            facts.append(SemanticFact(
                fact_id=fact_id,
                subject=subject,
                predicate=predicate,
                object_value=object_value,
                qualifiers=qualifiers,
                polarity=(
                    payload["polarity"]
                    if isinstance(payload.get("polarity"), bool)
                    else not bool(payload.get("negated", False))
                ),
                epistemic_status=EpistemicStatus.HYPOTHESIS,
                source_refs=(finding_id,),
            ))
            source_by_fact[fact_id] = finding_id
        return tuple(facts), source_by_fact, skipped

    def execute(self, inputs: Mapping[str, Any], context: Any) -> ModuleResult:
        """Reason over explicit caller knowledge plus the current workspace hypotheses."""
        snapshot = inputs["workspace_snapshot"].payload
        request_payload = inputs["neurosymbolic_request"].payload
        request = request_payload["request"]
        if not isinstance(request, ReasoningRequest):
            raise TypeError("neurosymbolic_request artifact did not contain a ReasoningRequest")
        if request_payload.get("request_fingerprint") != request.fingerprint():
            raise ValueError("neurosymbolic request fingerprint mismatch")

        workspace_state = snapshot.get("state", {})
        workspace_facts, source_by_fact, skipped = self._workspace_facts(
            workspace_state,
        )
        working_memory = workspace_state.get("working_memory", {})
        active_memory_ids = sorted({
            str(item.get("memory_id"))
            for item in working_memory.values()
            if isinstance(item, Mapping) and item.get("is_active") and item.get("memory_id")
        }) if isinstance(working_memory, Mapping) else []
        memory_context_references = [
            {
                "memory_id": str(item.get("memory_id")),
                "memory_type": str(item.get("memory_type", "unknown")),
                "verification_status": str(item.get("verification_status", "unknown")),
                "source_reference": item.get("source_reference"),
                "relevance_score": item.get("relevance_score"),
                "confidence": item.get("confidence"),
            }
            for item in workspace_state.get("retrieved_memories", ())
            if isinstance(item, Mapping)
            and str(item.get("memory_id", "")) in active_memory_ids
        ]
        facts_by_id = {item.fact_id: item for item in request.facts}
        for fact in workspace_facts:
            if fact.fact_id in facts_by_id:
                source_by_fact.pop(fact.fact_id, None)
            else:
                facts_by_id[fact.fact_id] = fact
        reasoning_task_id = (
            f"{request.task_id}:blackboard:{snapshot.get('workspace_id')}:"
            f"{int(snapshot.get('revision', 0))}"
        )
        effective_request = replace(
            request,
            facts=tuple(facts_by_id.values()),
            task_id=reasoning_task_id,
        )
        if not effective_request.facts and effective_request.usg_bundle is None:
            return ModuleResult(
                module_id=self.module_id,
                module_version=_BLACKBOARD_PACKAGE_VERSION,
                status=ModuleStatus.ABSTAINED,
                diagnostics={
                    "reason": "no caller facts, workspace semantic facts, or USG bundle were available",
                    "blackboard_snapshot_revision": int(snapshot.get("revision", 0)),
                    "workspace_fact_count": len(workspace_facts),
                    "unstructured_or_unlinked_workspace_semantics_skipped": skipped,
                },
                provenance={
                    "processor": "ore_neurosymbolic.NeuroSymbolicReasoningCoordinator",
                    "workspace_context_expected": True,
                    "no_reasoning_run_started": True,
                },
            )
        coordinator = self.coordinator or NeuroSymbolicReasoningCoordinator()
        run = coordinator.run(effective_request)

        findings: list[dict[str, Any]] = []
        conclusion_ids: list[str] = []
        gated_out_conclusion_ids: list[str] = []
        for conclusion in run.conclusions:
            publication_state = getattr(conclusion.publication_state, "value", str(conclusion.publication_state))
            if publication_state not in {"published", "review_requested"}:
                gated_out_conclusion_ids.append(conclusion.finding_id)
                continue
            payload = conclusion.to_dict()
            workspace_sources = sorted({
                source_by_fact[fact_id]
                for fact_id in conclusion.source_fact_ids
                if fact_id in source_by_fact
            })
            payload.update({
                "proposition": conclusion.conclusion.signature(),
                "reasoning_engine": "ore_neurosymbolic",
                "source_workspace_finding_ids": workspace_sources,
                "blackboard_snapshot_revision": int(snapshot.get("revision", 0)),
                "reasoning_workspace_id": run.workspace_id,
                "reasoning_workspace_revision": run.workspace_revision,
            })
            findings.append({
                "field": "semantic_hypotheses",
                "key": f"neurosymbolic:{conclusion.finding_id}",
                "finding_type": "neurosymbolic_derived_hypothesis",
                "payload": payload,
                "source": "ore_neurosymbolic",
                "rules_applied": (),
                "dependencies": tuple(workspace_sources),
                "notes": (
                    "Point 3 derived conclusion. Epistemic status and proof class are "
                    "preserved; publication does not promote the result to verified fact."
                ),
            })
            conclusion_ids.append(conclusion.finding_id)
            if publication_state == "review_requested":
                findings.append({
                    "field": "unresolved_questions",
                    "key": f"neurosymbolic-review:{conclusion.finding_id}",
                    "finding_type": "neurosymbolic_independent_review",
                    "payload": {
                        "question_id": f"neurosymbolic-review:{conclusion.finding_id}",
                        "question": "This Point 3 conclusion requires independent review.",
                        "question_type": "independent_reasoning_review",
                        "finding_id": conclusion.finding_id,
                        "proposition": conclusion.conclusion.signature(),
                        "resolved": False,
                        "status": "unresolved",
                        "publication_state": publication_state,
                        "proof_ref": conclusion.proof_ref,
                        "blackboard_snapshot_revision": int(snapshot.get("revision", 0)),
                    },
                    "source": "ore_neurosymbolic",
                    "rules_applied": (),
                    "dependencies": tuple(workspace_sources),
                    "notes": "Point 3 publication requested independent review; review is not treated as verification.",
                })

        for index, conflict in enumerate(run.conflicts):
            payload = conflict.to_dict()
            conflict_id = str(payload.get("conflict_id") or f"{run.run_id}:conflict:{index}")
            findings.append({
                "field": "unresolved_questions",
                "key": f"neurosymbolic-conflict:{conflict_id}",
                "finding_type": "neurosymbolic_conflict",
                "payload": {
                    **payload,
                    "question_id": f"neurosymbolic-conflict:{conflict_id}",
                    "question": "Point 3 retained competing or contradictory reasoning claims.",
                    "question_type": "neurosymbolic_conflict",
                    "resolved": False,
                    "status": "unresolved",
                    "blackboard_snapshot_revision": int(snapshot.get("revision", 0)),
                },
                "source": "ore_neurosymbolic",
                "rules_applied": (),
                "dependencies": (),
                "notes": "Both claims are retained; no conflict is resolved by arrival order.",
            })

        for index, group in enumerate(run.ambiguity_groups):
            group_payload = dict(group)
            group_id = str(group_payload.get("group_id") or f"{run.run_id}:ambiguity:{index}")
            findings.append({
                "field": "unresolved_questions",
                "key": f"neurosymbolic-ambiguity:{group_id}",
                "finding_type": "neurosymbolic_ambiguity",
                "payload": {
                    **group_payload,
                    "question_id": f"neurosymbolic-ambiguity:{group_id}",
                    "question": "Point 3 retained multiple plausible interpretations.",
                    "question_type": "neurosymbolic_ambiguity",
                    "resolved": False,
                    "status": "unresolved",
                    "blackboard_snapshot_revision": int(snapshot.get("revision", 0)),
                },
                "source": "ore_neurosymbolic",
                "rules_applied": (),
                "dependencies": (),
                "notes": "Ambiguous alternatives remain separate until discriminating evidence is available.",
            })

        findings.append({
            "field": "artifact_references",
            "key": f"neurosymbolic-run:{run.run_id}",
            "finding_type": "neurosymbolic_reasoning_run",
            "payload": {
                "reference_type": "neurosymbolic_reasoning_run",
                "run_id": run.run_id,
                "task_id": run.task_id,
                "caller_reasoning_task_id": request.task_id,
                "reasoning_request_fingerprint": request.fingerprint(),
                "status": run.status,
                "status_reason": run.status_reason,
                "reasoning_workspace_id": run.workspace_id,
                "reasoning_workspace_revision": run.workspace_revision,
                "blackboard_workspace_revision": int(snapshot.get("revision", 0)),
                "ruleset_version": run.ruleset_version,
                "operation_coverage": list(run.operation_coverage),
                "trace": [dict(item) for item in run.trace],
                "proof_summary": dict(run.proof_summary),
                "metrics": dict(run.metrics),
                "reproducibility": dict(run.reproducibility),
                "conclusion_finding_ids": conclusion_ids,
                "gated_out_conclusion_ids": gated_out_conclusion_ids,
                "active_memory_context": memory_context_references,
                "memory_context_is_proof_evidence": False,
                "run_result": run.to_dict(),
                "published_finding_ids": list(run.published_finding_ids),
                "review_requested_ids": list(run.review_requested_ids),
                "goal_satisfied": run.goal_satisfied,
            },
            "source": "ore_neurosymbolic",
            "rules_applied": ("preserve_point03_trace_and_proof_references",),
            "dependencies": (),
            "notes": "Run-local Point 3 trace linked into the authoritative Point 1 workspace.",
        })

        diagnostics = {
            "engine": "ore_neurosymbolic.NeuroSymbolicReasoningCoordinator",
            "status": run.status,
            "reasoning_workspace_id": run.workspace_id,
            "reasoning_workspace_revision": run.workspace_revision,
            "blackboard_snapshot_revision": int(snapshot.get("revision", 0)),
            "caller_fact_count": len(request.facts),
            "workspace_fact_count": len(workspace_facts),
            "workspace_fact_ids": sorted(source_by_fact.values()),
            "active_memory_context_count": len(memory_context_references),
            "memory_context_is_proof_evidence": False,
            "unstructured_or_unlinked_workspace_semantics_skipped": skipped,
            "conclusion_count": len(run.conclusions),
            "bridged_conclusion_count": len(conclusion_ids),
            "gated_out_conclusion_count": len(gated_out_conclusion_ids),
            "conflict_count": len(run.conflicts),
            "ambiguity_group_count": len(run.ambiguity_groups),
            "operation_count": len(run.operation_coverage),
            "trace_completeness": run.trace_completeness,
        }
        return ModuleResult(
            module_id=self.module_id,
            module_version=_BLACKBOARD_PACKAGE_VERSION,
            status=ModuleStatus.FAILED if run.status == "failed" else ModuleStatus.SUCCESS,
            artifacts=(self._batch(findings, context.run_id, self.module_id, diagnostics),),
            diagnostics=diagnostics,
            provenance={
                "processor": "ore_neurosymbolic.NeuroSymbolicReasoningCoordinator",
                "source_workspace_revision": int(snapshot.get("revision", 0)),
                "workspace_semantics_are_hypotheses": True,
            },
        )


__all__ = ["NativeSyntaxSpecialist", "NeuroSymbolicSpecialist"]
