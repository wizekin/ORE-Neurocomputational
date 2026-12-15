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
