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

## Area 4 — predictive-processing errors routed into corrective review

The new `ore_blackboard.predictive_feedback` adapter connects the native N3
recurrent orthographic prediction pipeline and optional N4 attention/precision
pipeline to the existing Point 24 `RecurrentFeedbackController`.

After a caller runs N3 (and optionally N4), it can create compact, patch-level
signals and attach them to a typed `RecurrentFeedbackRequest`:

```python
from dataclasses import replace
from ore_blackboard import build_predictive_error_signals
from ore_corrective_learning import RecurrentFeedbackRequest

signals = build_predictive_error_signals(n3_result, n4_result)
feedback_request = replace(
    feedback_request,
    module_inputs={
        **feedback_request.module_inputs,
        "predictive_error_signals": signals,
    },
)
```

The bridge retains sequence/patch identity, upstream schema, N3 classwise
prediction error, feature-residual magnitude, optional N4 attention-conditioned
error, convergence/validity status, and the review threshold. It does not
reconstruct labels, invent observations, or alter N3/N4 outputs.

The default blackboard Point 24 specialist now uses
`PredictiveCorrectiveLearningSpecialist`. It validates signal schema and
source identity, routes review-worthy model mismatches into Point 24 as
`predictive_processing_error` conflict dimensions, and preserves the missing
independent observation as an information gap. These dimensions have no
compatibility score and are explicitly marked as **not Bayesian evidence**.
They can trigger targeted investigation but cannot update hypothesis
posteriors, verify a candidate, rewrite semantic hypotheses, or authorize
model learning by themselves.

The default review threshold (0.15) is an engineering trigger, not a calibrated
psychophysical or neural threshold. N3/N4 convergence and validity failures
also request review. Callers should supply independently labelled or otherwise
externally observed outcomes as separate Point 24 evidence when available.

Run the focused bridge tests with:

```bash
python -m pytest tests/test_blackboard_predictive_feedback.py -q
```

## Area 5 — adaptive coordination and bounded resource allocation

Area 5 connects resource estimates to the actual blackboard activation loop.
Previously, the coordinator built a task-level execution plan and resource
estimates, but live event-driven rounds submitted eligible specialists in
subscription order. The coordinator now ranks eligible modules before each
round and passes that order into the scheduler.

For each eligible specialist, the priority record retains required-capability
status, declared capabilities, workspace-change relevance, reliability
estimate, estimated latency and memory use, estimate provenance, heuristic
information-gain term, comparison score, and circuit-breaker state.

Required capability providers are ordered before optional specialists.
Optional specialists whose circuit breakers are open are deferred from that
round. A circuit-open required provider remains subject to the circuit-breaker
safety gate; priority does not override a failed module's protection state.

The scheduler accepts a deterministic module order and a per-round activation
limit. The coordinator computes that limit from the remaining task-wide
activation and module-call budgets, so retries and alternative-provider
recovery cannot silently exceed those global limits. The default worker pool
remains bounded by the task policy.

Each round's priority decision is recorded in operation step 15 and retained in
`resource_plan.module_execution_rounds`. Scores are engineering heuristics,
not probabilities or calibrated expected information gain. The scheduler uses
them to order eligible work; it does not use a low score to discard a mandatory
capability or reinterpret epistemic evidence.

Focused regression tests:

```bash
python -m pytest tests/test_blackboard_resource_allocation.py -q
```


## Area 6 — run-level verification, provenance, and reliability assurance

The coordinator now builds an independent `ore.blackboard.run_assurance.v1`
report after the final finding trace is reconstructed and before the task result
is returned. The report is exposed as `BlackboardTaskResult.assurance` and
serialized by `to_dict()`.

The assurance pass checks:

- Input-root digest integrity and final-finding trace completeness.
- Finding dependency references, dangling trace edges, and trace-node presence.
- Producer accountability against actual invocation records (with the explicit
  cognitive-control producer exempted because it creates coordinator-owned roots).
- Provenance source metadata and a stable payload digest for each accepted,
  pending, and rejected finding.
- Epistemic separation: procedural verification records are not empirical truth;
  memory references remain context; predictive errors remain review signals;
  derived hypotheses are not promoted to facts.

Per-module reliability is summarized from actual invocation outcomes in this
task run. Suppressed computations are not counted as attempts. The report keeps
sample counts and marks fewer than five attempts as insufficient observations.
The observed success fraction is a run-local diagnostic, not a calibrated
probability or a guarantee of future performance.

The assurance report is diagnostic and does not silently rewrite findings,
promote claims, or change the task's goal outcome. Failed checks remain visible
in the report and Step 27 operation trace.


## Area 7 — integrated architecture validation

Every completed coordinator run now includes an `ore.blackboard.architecture_validation.v1`
report on `BlackboardTaskResult.architecture_validation`. It validates all 32
registered algorithm steps, required specialist execution, the independent
assurance report, trace-graph endpoints and producer links, input/trace integrity,
resource-budget compliance, and the reproducibility tuple. A failed invariant
makes validation status `incomplete`; it does not rewrite the task result.

Step 29 records observed specialist work, failures, suppression, and task elapsed
time. It does not claim a sequential-baseline speedup because no paired baseline
run was performed. Step 30 lists the configured integration mechanisms and
marks controlled ablation runs as deferred. Ablation effects are never inferred
from configuration flags. Deferred work is excluded from `operation_coverage`
but remains visible in the full operation trace.

The validator distinguishes required specialist execution from optional
specialist observations. Optional memory, prediction-feedback, and verification
pathways may abstain or remain unselected without being mislabeled as failed
required processing. Validation is diagnostic and preserves the task's original
epistemic categories and goal outcome.
