# Mathematics curriculum M0-M7: code traceability

**Status:** first implementation pass  
**Scope:** mathematical prerequisites and their current repository evidence  
**New API:** \`ore_science.statistics\` and \`ore_science.math_curriculum\`

This document links the M0-M7 curriculum to code without treating the presence of a mathematical expression inside a specialist algorithm as proof of a reusable mathematical foundation.

## Status meanings

| Status | Meaning |
|---|---|
| \`IMPLEMENTED\` | The mapped mathematical operation is represented by a reusable function or a clearly identified implementation. |
| \`SPECIALIZED\` | The operation exists inside one or more domain algorithms, but is not established as a general-purpose teaching primitive. |
| \`PARTIAL\` | Some of the requested topic is represented; the full foundation is not established. |
| \`NOT_VERIFIED\` | This map does not claim a corresponding implementation. This is not proof that no equivalent code exists elsewhere. |

Learning status is recorded separately from code status. Neither code presence nor software tests prove learner mastery, task accuracy, or biological validity.

## M0-M7 summary

| Module | Learning status recorded from the curriculum | Main repository evidence | Main gap |
|---|---|---|---|
| M0 — Quantities | Introductory coverage | \`ore_science/units.py\`, \`ore_temporal/functional.py\` | Basic arithmetic concepts are scattered; a complete reusable arithmetic layer is not established. |
| M1 — Algebra and functions | Introductory coverage | \`ore_formal_reasoning/ir.py\`, \`ore_learning/nn.py\`, \`ore_temporal/functional.py\` | Typed expressions and functions exist; a general symbolic algebra layer is not established. |
| M2 — Logic and relations | Partially studied | \`ore_formal_reasoning/\`, \`ore_graph_intelligence/\` | Formal logic and typed relations exist; full set algebra and the learning sequence remain open. |
| M3 — Vectors and matrices | Not established in the attached learning log | \`ore_hacol/randomized_linalg.py\`, \`ore_learning/nn.py\`, \`ore_graph_intelligence/gnn/\` | Mathematical operations are specialized across algorithms; foundations still need systematic study. |
| M4 — Probability and statistics | In progress through Lesson 1.16 | \`ore_bayesian_causal/\`, \`ore_temporal/functional.py\`, \`ore_science/statistics.py\` | Reusable general statistical primitives were incomplete; this change closes several concrete gaps. |
| M5 — Change over time | Not established in the attached learning log | \`ore_temporal/\`, \`ore_science/adapters/numerical.py\` | Numerical ODE methods exist; a general symbolic calculus layer is not established. |
| M6 — Information and optimization | Not established in the attached learning log | \`ore_bayesian_causal/\`, \`ore_learning/\`, \`ore_rl/constrained.py\` | Broad specialist coverage; concepts are distributed rather than taught and exposed through one foundation layer. |
| M7 — Advanced structures | Not established in the attached learning log | \`ore_bayesian_causal/\`, \`ore_hacol/\`, \`ore_security/\` | Broad specialist coverage; a dedicated reusable complexity-analysis layer is not verified. |

The machine-readable version is available through \`ore_science.math_curriculum.MATH_MODULES\`.

## M4 implementation added in this change

The reusable functions are exposed by \`ore_science.statistics\` and re-exported from \`ore_science\`.

| Function | Mathematical operation |
|---|---|
| \`mean(values)\` | Arithmetic mean of a non-empty sequence |
| \`expected_value(values, probabilities)\` | Discrete expectation \`sum(x_i * p_i)\` |
| \`variance_from_distribution(values, probabilities)\` | Discrete variance \`sum(p_i * (x_i - E[X])**2)\` |
| \`population_variance(values)\` | Variance with denominator \`N\` |
| \`sample_variance(values)\` | Unbiased sample variance with denominator \`N - 1\` |
| \`population_standard_deviation(values)\` | Square root of population variance |
| \`sample_standard_deviation(values)\` | Square root of sample variance |
| \`z_score(value, mean, standard_deviation)\` | Standard score |
| \`normal_cdf(value, mean, standard_deviation)\` | Normal cumulative probability |
| \`normal_interval_probability(lower, upper, mean, standard_deviation)\` | Probability inside a normal-model interval |
| \`empirical_rule_interval(mean, standard_deviation, k)\` | Mean plus/minus 1, 2, or 3 standard deviations |
| \`empirical_rule_reference_coverage(k)\` | Conventional approximate 68%, 95%, or 99.7% |
| \`chebyshev_minimum_coverage(k)\` | Chebyshev lower bound \`max(0, 1 - 1/k**2)\` |
| \`chebyshev_interval_bound(mean, standard_deviation, lower, upper)\` | Bound for a possibly asymmetric interval containing the mean |

### Asymmetric Chebyshev interval

For an interval \`[L, U]\` that contains the mean \`mu\`, this API uses the narrower side:

\`\`\`text
k = min(mu - L, U - mu) / sigma
minimum coverage = max(0, 1 - 1/k^2)
\`\`\`

For mean 600, standard deviation 5, and interval [590, 615]:

- Left distance: 10
- Right distance: 15
- Narrower distance: 10
- \`k = 10 / 5 = 2\`
- Chebyshev minimum coverage: 75%

The returned 75% is a lower bound, not the exact interval probability. The interval must contain the mean and the standard deviation must be positive.

### Normal distribution versus empirical rule versus Chebyshev

These APIs intentionally represent different assumptions:

- \`normal_cdf\` calculates cumulative probability under a normal-distribution model.
- \`empirical_rule_reference_coverage\` returns conventional rounded reference percentages and is intended only for approximately normal distributions.
- \`chebyshev_minimum_coverage\` provides a distribution-independent lower bound for a random variable with finite variance.

The empirical rule is not used to infer a normal distribution from arbitrary data. Chebyshev is not an estimate of exact coverage.

## Programmatic audit

\`\`\`python
from ore_science import audit_repository, get_module

report = audit_repository()
print(report["valid"])
print(report["implementation_status_counts"])

m4 = get_module("M4")
print(m4.learning_status)
for topic in m4.topics:
    print(topic.topic_id, topic.implementation_status, topic.evidence_paths)
\`\`\`

The audit checks that every declared evidence path exists in the supplied repository checkout. It does not execute the mapped algorithms or run their tests.

## Tests added

- \`tests/test_math_foundations.py\` covers descriptive statistics, discrete expectation and variance, the normal CDF, normal interval probability, empirical-rule intervals, Chebyshev bounds, the asymmetric interval case, and invalid inputs.
- \`tests/test_math_curriculum.py\` checks M0-M7 ordering, stable topic IDs, declared statuses, M4 learning progress, and evidence-path auditing.

Run the focused tests with:

\`\`\`bash
python -m pytest tests/test_math_foundations.py tests/test_math_curriculum.py -q
\`\`\`

## Remaining implementation work

This first pass deliberately does not claim to close every M0-M7 gap. The next mathematical implementation targets should be:

1. A reusable M0 arithmetic/ratio/percentage layer with explicit unit-aware behavior.
2. A reusable M3 vector/matrix foundation with shape and dimensional contracts.
3. A reusable M5 calculus/numerical-method boundary that distinguishes symbolic derivatives from numerical integration.
4. A dedicated M7 complexity and scaling analysis with reproducible benchmarks.

The M0-M7 registry should be updated whenever one of those gaps is implemented or when repository evidence changes.