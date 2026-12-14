"""Integration tests for native ORE processors registered in the blackboard."""
from types import SimpleNamespace

from ore_blackboard.native_specialists import NativeSyntaxSpecialist
from ore_contracts.module_protocol import ModuleStatus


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
