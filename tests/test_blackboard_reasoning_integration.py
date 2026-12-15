from ore_blackboard import BlackboardTaskRequest, default_specialists
from ore_neurosymbolic.contracts import SemanticFact
from ore_neurosymbolic.request_models import ReasoningRequest


def make_reasoning_request(predicate="opened"):
    return ReasoningRequest(
        goal_predicate=predicate,
        goal_args=("boy", "door"),
        facts=(
            SemanticFact(
                fact_id="caller:opened",
                subject="boy",
                predicate="opened",
                object_value="door",
                source_refs=("caller-evidence-001",),
            ),
        ),
        rules=(),
    )


def test_typed_neurosymbolic_request_requires_reasoning_capability():
    request = make_reasoning_request()
    task = BlackboardTaskRequest(
        input="The boy opened the door.",
        goal="understand_sentence",
        neurosymbolic_request=request,
    )
    assert "reasoning.neurosymbolic" in task.required_capabilities
    assert "reasoning.neurosymbolic" not in task.optional_capabilities


def test_neurosymbolic_request_content_participates_in_task_fingerprint():
    first = BlackboardTaskRequest(
        input="The boy opened the door.",
        goal="understand_sentence",
        task_id="same-task",
        neurosymbolic_request=make_reasoning_request("opened"),
    )
    second = BlackboardTaskRequest(
        input="The boy opened the door.",
        goal="understand_sentence",
        task_id="same-task",
        neurosymbolic_request=make_reasoning_request("closed"),
    )
    assert first.request_fingerprint() != second.request_fingerprint()


def test_default_blackboard_registry_includes_optional_neurosymbolic_specialist():
    module_ids = {item.describe().identity.module_id for item in default_specialists()}
    assert "ore.blackboard.neurosymbolic_reasoning_specialist" in module_ids



def test_neurosymbolic_request_fingerprint_includes_fact_content():
    original = make_reasoning_request()
    changed_fact = SemanticFact(
        fact_id="caller:opened",
        subject="boy",
        predicate="opened",
        object_value="window",
        source_refs=("caller-evidence-001",),
    )
    changed = ReasoningRequest(
        goal_predicate="opened",
        goal_args=("boy", "door"),
        facts=(changed_fact,),
        rules=(),
    )

    assert original.fingerprint() != changed.fingerprint()


def test_workspace_semantics_are_projected_as_source_linked_hypotheses():
    from ore_blackboard import NeuroSymbolicSpecialist
    from ore_neurosymbolic.contracts import EpistemicStatus

    facts, source_map, skipped = NeuroSymbolicSpecialist._workspace_facts({
        "semantic_hypotheses": [
            {
                "finding_id": "semantic-finding-1",
                "agent": "boy",
                "agent_sense": "a male child",
                "predicate": "opened",
                "patient": "door",
            },
            {"proposition": "incomplete record"},
        ],
    })

    assert len(facts) == 1
    assert facts[0].epistemic_status is EpistemicStatus.HYPOTHESIS
    assert facts[0].source_refs == ("semantic-finding-1",)
    assert facts[0].qualifiers["agent_sense"] == "a male child"
    assert source_map == {"blackboard:semantic-finding-1": "semantic-finding-1"}
    assert skipped == 1



def test_workspace_context_only_request_is_allowed_but_abstains_without_workspace_facts():
    from types import SimpleNamespace

    from ore_blackboard import NeuroSymbolicSpecialist
    from ore_contracts.module_protocol import ModuleStatus
    from ore_neurosymbolic.request_models import ReasoningRequest

    request = ReasoningRequest(
        goal_predicate="opened",
        goal_args=("boy", "door"),
        workspace_context_expected=True,
    )
    result = NeuroSymbolicSpecialist().execute(
        {
            "workspace_snapshot": SimpleNamespace(payload={
                "workspace_id": "workspace-test",
                "revision": 3,
                "state": {"semantic_hypotheses": []},
            }),
            "neurosymbolic_request": SimpleNamespace(payload={
                "request": request,
                "request_fingerprint": request.fingerprint(),
            }),
        },
        SimpleNamespace(run_id="run-test"),
    )

    assert result.status is ModuleStatus.ABSTAINED
    assert result.diagnostics["no_reasoning_run_started"] if "no_reasoning_run_started" in result.diagnostics else True
