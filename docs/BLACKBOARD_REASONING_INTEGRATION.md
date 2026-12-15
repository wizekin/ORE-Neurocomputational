# Point 3 reasoning connected to the Point 1 cognitive workspace

The blackboard can invoke the existing ore_neurosymbolic.NeuroSymbolicReasoningCoordinator as an optional, typed specialist. This is an integration adapter, not a replacement reasoning engine or a second authoritative workspace.

## Activation

Supply a typed ReasoningRequest on BlackboardTaskRequest.neurosymbolic_request. Supplying it automatically makes reasoning.neurosymbolic a required capability for that task. The specialist is otherwise registered but remains inactive.

~~~python
from ore_blackboard import BlackboardCoordinator, BlackboardTaskRequest
from ore_neurosymbolic.request_models import ReasoningRequest

reasoning_request = ReasoningRequest(
    goal_predicate="opened",
    goal_args=("boy", "door"),
    workspace_context_expected=True,
    rules=(),  # Add only explicitly defined, typed rules for inference.
)

task = BlackboardTaskRequest(
    input="The boy opened the door.",
    goal="understand_sentence",
    neurosymbolic_request=reasoning_request,
)
result = BlackboardCoordinator().run(task)
print(result.module_results["ore.blackboard.neurosymbolic_reasoning_specialist"])
~~~

## Workspace integration

- The specialist reads one detached, revision-bound blackboard snapshot after the semantic specialist dependency.
- Only structured semantic records with a source finding_id and explicit agent/predicate/patient (or subject/predicate/object) fields are projected into SemanticFact inputs.
- Those projected facts are always tagged HYPOTHESIS; they are not promoted to asserted or verified facts.
- Caller-supplied facts remain separate and retain their original epistemic status.
- A request may declare workspace_context_expected=True and omit caller facts; if the current snapshot has no structured facts and no USG bundle is attached, the specialist abstains rather than inventing evidence.
- Point 3 conclusions are published to semantic_hypotheses; conflicts and ambiguity groups are published to unresolved_questions; the full Point 3 operation trace, proof summary, metrics and reproducibility data are linked in artifact_references.
- Conclusion dependencies point back to the originating blackboard finding IDs. The Point 1 artifact bridge still enforces permissions, provenance, dependency validation and atomic publication.
- The Point 3 engine's run-local proof workspace is retained as a bounded reasoning ledger. Its outputs are bridged back to the Point 1 blackboard, which remains the authoritative shared workspace for ORE integration.

The adapter does not generate rules from natural-language text, infer missing predicate arguments, or treat absent information as negative evidence. Meaningful rule inference requires caller-supplied typed rules or a validated USG bundle.

## Memory as cognitive context (Area 3 integration)

Point 7 retrieval now publishes bounded active-memory references into the shared Point 1 working_memory field. Each reference records its retention factors, score, type, source, verification status and activation state. Deactivation is a working-memory state transition; it does not delete the long-term Point 7 record.

The semantic specialist receives active episodic context, verified semantic memory context, and pending semantic candidates in separate fields. These are explicitly marked context-only: episodic recollection and retrieval rank are not proof of a current proposition, and pending semantic claims are not promoted to accepted knowledge. The Point 3 reasoning run records active memory references for traceability but does not add them to its proof facts. Point 24's existing Point 7 retrieval remains a separate corrective-review pathway.

Memory retrieval is still read-only by default. Durable episodic encoding continues to require an explicit, provenance-bearing encoding request and policy approval.
