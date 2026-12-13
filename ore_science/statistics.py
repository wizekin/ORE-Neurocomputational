"""Reusable descriptive-statistics and probability bounds for ORE.

These functions provide small, explicit mathematical primitives that can be reused by
ORE algorithms without replacing the specialized probability and inference systems in
ore_bayesian_causal or ore_temporal.

The empirical rule functions return conventional approximate reference percentages and
must only be used when a distribution is reasonably approximated by a normal
distribution. Chebyshev's inequality makes no normality assumption.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = [
    "chebyshev_interval_bound",
    "chebyshev_minimum_coverage",
    "empirical_rule_interval",
    "empirical_rule_reference_coverage",
    "expected_value",
    "mean",
    "normal_cdf",
    "normal_interval_probability",
    "population_standard_deviation",
    "population_variance",
    "sample_standard_deviation",
    "sample_variance",
    "variance_from_distribution",
    "z_score",
]

_EMPIRICAL_RULE_COVERAGE = {1: 0.68, 2: 0.95, 3: 0.997}


def _finite_values(values: Sequence[float], *, minimum_count: int = 1) -> tuple[float, ...]:
    """Convert a non-empty sequence to finite floats and validate its length."""
    if isinstance(values, (str, bytes)):
        raise TypeError("values must be a numeric sequence, not text")
    converted = tuple(float(value) for value in values)
    if len(converted) < minimum_count:
        raise ValueError(f"at least {minimum_count} value(s) are required")
    if any(not math.isfinite(value) for value in converted):
        raise ValueError("all values must be finite")
    return converted


def _finite_scalar(name: str, value: float) -> float:
    """Convert one scalar to a finite float."""
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty sequence."""
    items = _finite_values(values)
    return math.fsum(items) / len(items)


def expected_value(values: Sequence[float], probabilities: Sequence[float]) -> float:
    """Return E[X] = sum(x_i * p_i) for a finite discrete distribution."""
    outcomes = _finite_values(values)
    weights = _finite_values(probabilities)
    if len(outcomes) != len(weights):
        raise ValueError("values and probabilities must have the same length")
    if any(weight < 0.0 or weight > 1.0 for weight in weights):
        raise ValueError("probabilities must lie in [0, 1]")
    if not math.isclose(math.fsum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("probabilities must sum to 1")
    return math.fsum(value * weight for value, weight in zip(outcomes, weights))


def variance_from_distribution(values: Sequence[float],
                                probabilities: Sequence[float]) -> float:
    """Return Var(X) = sum(p_i * (x_i - E[X])**2) for a discrete distribution."""
    outcomes = _finite_values(values)
    weights = _finite_values(probabilities)
    if len(outcomes) != len(weights):
        raise ValueError("values and probabilities must have the same length")
    center = expected_value(outcomes, weights)
    return math.fsum(weight * (value - center) ** 2
                     for value, weight in zip(outcomes, weights))


def population_variance(values: Sequence[float]) -> float:
    """Return population variance, dividing squared deviations by N."""
    items = _finite_values(values)
    center = math.fsum(items) / len(items)
    return math.fsum((item - center) ** 2 for item in items) / len(items)


def sample_variance(values: Sequence[float]) -> float:
    """Return unbiased sample variance, dividing squared deviations by N - 1."""
    items = _finite_values(values, minimum_count=2)
    center = math.fsum(items) / len(items)
    return math.fsum((item - center) ** 2 for item in items) / (len(items) - 1)


def population_standard_deviation(values: Sequence[float]) -> float:
    """Return the population standard deviation."""
    return math.sqrt(population_variance(values))


def sample_standard_deviation(values: Sequence[float]) -> float:
    """Return the sample standard deviation."""
    return math.sqrt(sample_variance(values))


def z_score(value: float, population_mean: float, standard_deviation: float) -> float:
    """Return z = (value - mean) / standard_deviation."""
    observation = _finite_scalar("value", value)
    center = _finite_scalar("population_mean", population_mean)
    spread = _finite_scalar("standard_deviation", standard_deviation)
    if spread <= 0.0:
        raise ValueError("standard_deviation must be greater than zero")
    return (observation - center) / spread


def normal_cdf(value: float, population_mean: float = 0.0,
               standard_deviation: float = 1.0) -> float:
    """Return the cumulative probability P(X <= value) for a normal distribution.

    This uses the error function from Python's standard library; no SciPy dependency is
    required. The function describes a normal model, not an empirical sample.
    """
    observation = _finite_scalar("value", value)
    center = _finite_scalar("population_mean", population_mean)
    spread = _finite_scalar("standard_deviation", standard_deviation)
    if spread <= 0.0:
        raise ValueError("standard_deviation must be greater than zero")
    standardized = (observation - center) / (spread * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(standardized))


def normal_interval_probability(lower: float, upper: float,
                                population_mean: float = 0.0,
                                standard_deviation: float = 1.0) -> float:
    """Return P(lower <= X <= upper) for a normal distribution."""
    low = _finite_scalar("lower", lower)
    high = _finite_scalar("upper", upper)
    if low > high:
        raise ValueError("lower must not exceed upper")
    return max(
        0.0,
        normal_cdf(high, population_mean, standard_deviation)
        - normal_cdf(low, population_mean, standard_deviation),
    )


def empirical_rule_interval(population_mean: float, standard_deviation: float,
                            standard_deviations: int) -> tuple[float, float]:
    """Return mean +/- 1, 2, or 3 standard deviations.

    The conventional empirical-rule percentages are approximate and apply only when
    the distribution is approximately normal. See empirical_rule_reference_coverage
    for the associated reference percentage.
    """
    center = _finite_scalar("population_mean", population_mean)
    spread = _finite_scalar("standard_deviation", standard_deviation)
    if spread <= 0.0:
        raise ValueError("standard_deviation must be greater than zero")
    if isinstance(standard_deviations, bool) or standard_deviations not in _EMPIRICAL_RULE_COVERAGE:
        raise ValueError("standard_deviations must be 1, 2, or 3")
    radius = standard_deviations * spread
    return center - radius, center + radius


def empirical_rule_reference_coverage(standard_deviations: int) -> float:
    """Return the conventional approximate 68%, 95%, or 99.7% reference coverage."""
    if isinstance(standard_deviations, bool) or standard_deviations not in _EMPIRICAL_RULE_COVERAGE:
        raise ValueError("standard_deviations must be 1, 2, or 3")
    return _EMPIRICAL_RULE_COVERAGE[standard_deviations]


def chebyshev_minimum_coverage(standard_deviations: float) -> float:
    """Return max(0, 1 - 1/k**2), Chebyshev's lower bound for k standard deviations.

    A positive informative lower bound requires k > 1. For 0 < k <= 1 the mathematical
    expression is non-positive, so the strongest probability lower bound available
    from this formula is zero.
    """
    k = _finite_scalar("standard_deviations", standard_deviations)
    if k <= 0.0:
        raise ValueError("standard_deviations must be greater than zero")
    if k <= 1.0:
        return 0.0
    return 1.0 - (1.0 / (k * k))


def chebyshev_interval_bound(population_mean: float, standard_deviation: float,
                             lower: float, upper: float) -> dict[str, float]:
    """Return Chebyshev's minimum coverage for an interval containing the mean.

    For an asymmetric interval, the narrower side determines k:
    k = min(mean - lower, upper - mean) / standard_deviation.
    The returned value is a lower bound, not the exact probability inside the interval.
    """
    center = _finite_scalar("population_mean", population_mean)
    spread = _finite_scalar("standard_deviation", standard_deviation)
    low = _finite_scalar("lower", lower)
    high = _finite_scalar("upper", upper)
    if spread <= 0.0:
        raise ValueError("standard_deviation must be greater than zero")
    if low > high:
        raise ValueError("lower must not exceed upper")
    if not low <= center <= high:
        raise ValueError("the interval must contain the population mean")
    narrower_distance = min(center - low, high - center)
    k = narrower_distance / spread
    coverage = chebyshev_minimum_coverage(k) if k > 0.0 else 0.0
    return {
        "sigma_radius": k,
        "minimum_coverage": coverage,
        "minimum_percentage": 100.0 * coverage,
        "lower_distance": center - low,
        "upper_distance": high - center,
    }
