"""Adapters that connect native ORE cognitive processors to the blackboard.

The blackboard remains the coordination and evidence-management layer. These
adapters delegate linguistic computation to the repository's actual ORE
pipelines and publish their complete inspectable outputs as workspace findings.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from ore_contracts.module_manifest import (
    InputPort,
    ModuleDependency,
    ModuleIdentity,
    ModuleManifest,
    OutputPort,
)
from ore_contracts.module_protocol import ModuleResult, ModuleStatus
from ore_syntax.contracts import SyntaxConfig, SyntaxRequest
from ore_syntax.pipeline import SyntaxProcessor

from .bridge import (
    BLACKBOARD_FINDING_BATCH_CONTRACT,
    BLACKBOARD_INPUT_CONTRACT,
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


__all__ = ["NativeSyntaxSpecialist"]
