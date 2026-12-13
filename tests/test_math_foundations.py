from __future__ import annotations

import math

import pytest

from ore_science.statistics import (
    chebyshev_interval_bound,
    chebyshev_minimum_coverage,
    empirical_rule_interval,
    empirical_rule_reference_coverage,
    expected_value,
    mean,
    normal_cdf,
    normal_interval_probability,
    population_standard_deviation,
    population_variance,
    sample_standard_deviation,
    sample_variance,
    variance_from_distribution,
    z_score,
)


def test_mean_and_population_statistics():
    assert mean([2, 4, 6, 8]) == pytest.approx(5.0)
    assert population_variance([2, 4, 6, 8]) == pytest.approx(5.0)
    assert population_standard_deviation([2, 4, 6, 8]) == pytest.approx(math.sqrt(5.0))


def test_discrete_expected_value_and_variance():
    outcomes = [0, 10]
    probabilities = [0.25, 0.75]
    assert expected_value(outcomes, probabilities) == pytest.approx(7.5)
    assert variance_from_distribution(outcomes, probabilities) == pytest.approx(18.75)


def test_discrete_distribution_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="sum to 1"):
        expected_value([0, 10], [0.2, 0.2])
    with pytest.raises(ValueError, match="same length"):
        expected_value([0, 10], [1.0])


def test_sample_variance_uses_n_minus_one():
    assert sample_variance([2, 4, 6, 8]) == pytest.approx(20.0 / 3.0)
    assert sample_standard_deviation([2, 4, 6, 8]) == pytest.approx(math.sqrt(20.0 / 3.0))


def test_z_score_and_standard_normal_cdf():
    assert z_score(610, 600, 5) == pytest.approx(2.0)
    assert normal_cdf(0.0) == pytest.approx(0.5)
    assert normal_cdf(1.96) == pytest.approx(0.975002, abs=2e-5)


def test_normal_interval_probability():
    assert normal_interval_probability(-1.96, 1.96) == pytest.approx(0.950004, abs=3e-5)
    assert normal_interval_probability(590, 610, 600, 5) == pytest.approx(
        normal_interval_probability(-2, 2)
    )


def test_empirical_rule_reference_ranges_are_approximate():
    assert empirical_rule_interval(100, 10, 1) == pytest.approx((90, 110))
    assert empirical_rule_interval(100, 10, 2) == pytest.approx((80, 120))
    assert empirical_rule_interval(100, 10, 3) == pytest.approx((70, 130))
    assert empirical_rule_reference_coverage(1) == pytest.approx(0.68)
    assert empirical_rule_reference_coverage(2) == pytest.approx(0.95)
    assert empirical_rule_reference_coverage(3) == pytest.approx(0.997)


def test_chebyshev_symmetric_bound():
    assert chebyshev_minimum_coverage(2) == pytest.approx(0.75)
    assert chebyshev_minimum_coverage(3) == pytest.approx(8.0 / 9.0)
    assert chebyshev_minimum_coverage(1) == pytest.approx(0.0)
    assert chebyshev_minimum_coverage(0.5) == pytest.approx(0.0)


def test_chebyshev_asymmetric_interval_uses_narrower_side():
    result = chebyshev_interval_bound(600, 5, 590, 615)
    assert result["lower_distance"] == pytest.approx(10)
    assert result["upper_distance"] == pytest.approx(15)
    assert result["sigma_radius"] == pytest.approx(2)
    assert result["minimum_coverage"] == pytest.approx(0.75)
    assert result["minimum_percentage"] == pytest.approx(75.0)


def test_invalid_or_ambiguous_statistical_inputs_are_rejected():
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        sample_variance([1])
    with pytest.raises(ValueError):
        z_score(1, 1, 0)
    with pytest.raises(ValueError):
        normal_cdf(1, 0, -1)
    with pytest.raises(ValueError):
        empirical_rule_interval(0, 1, 4)
    with pytest.raises(ValueError, match="standard_deviation must be greater than zero"):
        empirical_rule_interval(0, 0, 2)
    with pytest.raises(ValueError):
        chebyshev_minimum_coverage(0)
    with pytest.raises(ValueError, match="interval must contain"):
        chebyshev_interval_bound(0, 1, 1, 2)
