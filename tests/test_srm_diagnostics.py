import math

import numpy as np
import pytest
from scipy import special, stats

from ab_agent.stats.chi_square_dist import chi_square_survival, regularized_upper_incomplete_gamma
from ab_agent.stats.srm_diagnostics import chi_square_statistic, sample_ratio_mismatch_check

GROUP_COUNTS = [2, 3, 4, 5, 8, 10]
SAMPLE_SIZES = [100, 10_000, 1_000_000]
MISMATCH_SHIFTS = [0.005, 0.01, 0.02, 0.05]
ALPHAS = [0.05, 0.01, 0.001, 1e-4]
DEGREES_OF_FREEDOM = [1, 2, 3, 4, 5, 7, 9, 10, 20, 49, 99, 100, 999]
GAMMA_SHAPES = [0.5, 1.0, 1.5, 2.5, 5.0, 10.0, 49.5, 499.5]


def _ratios(k, rng, equal):
    if equal:
        return np.full(k, 1.0 / k)
    weights = rng.uniform(0.5, 1.5, size=k)
    return weights / weights.sum()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("equal", [True, False])
@pytest.mark.parametrize("n", SAMPLE_SIZES)
@pytest.mark.parametrize("k", GROUP_COUNTS)
def test_chi_square_statistic_matches_scipy(k, n, equal, seed):
    rng = np.random.default_rng(7000 + 1000 * seed + k)
    ratios = _ratios(k, rng, equal)
    observed = rng.multinomial(n, ratios)
    expected = n * ratios
    reference = stats.chisquare(observed, expected)
    assert chi_square_statistic(observed, expected) == pytest.approx(reference.statistic, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("k", GROUP_COUNTS)
def test_chi_square_statistic_by_hand(k):
    observed = [100 + 10 * i for i in range(k)]
    expected = [float(np.mean(observed))] * k
    by_hand = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    assert chi_square_statistic(observed, expected) == pytest.approx(by_hand, rel=1e-14, abs=0)


@pytest.mark.parametrize("a", GAMMA_SHAPES)
def test_regularized_upper_incomplete_gamma_matches_scipy(a):
    x = np.geomspace(1e-8, 2000.0, 2000)
    reference = special.gammaincc(a, x)
    keep = reference >= 1e-290
    ours = np.array([regularized_upper_incomplete_gamma(a, value) for value in x[keep]])
    np.testing.assert_allclose(ours, reference[keep], rtol=1e-10, atol=0)


@pytest.mark.parametrize("df", DEGREES_OF_FREEDOM)
def test_chi_square_survival_matches_scipy_on_grid(df):
    x = np.geomspace(1e-8, 4000.0, 2000)
    reference = stats.chi2.sf(x, df)
    keep = reference >= 1e-290
    ours = np.array([chi_square_survival(value, df) for value in x[keep]])
    np.testing.assert_allclose(ours, reference[keep], rtol=1e-10, atol=0)


@pytest.mark.parametrize("statistic", [0.0, 0.1, 1.0, 3.84, 10.83, 50.0, 500.0])
def test_one_degree_of_freedom_equals_two_group_formula(statistic):
    expected = math.erfc(math.sqrt(statistic / 2.0))
    assert chi_square_survival(statistic, 1) == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("df", DEGREES_OF_FREEDOM)
def test_chi_square_survival_boundaries(df):
    assert chi_square_survival(0.0, df) == 1.0
    assert chi_square_survival(math.inf, df) == 0.0


def test_issue_1_example_matches_scipy():
    observed = [101400, 99550, 99050]
    ratios = [0.34, 0.33, 0.33]
    reference = stats.chisquare(observed, np.sum(observed) * np.asarray(ratios))
    result = sample_ratio_mismatch_check(observed, ratios, alpha=0.001)
    assert result["chi_square"] == pytest.approx(reference.statistic, rel=1e-12, abs=0)
    assert result["p_value"] == pytest.approx(reference.pvalue, rel=1e-10, abs=0)
    assert result["p_value"] == pytest.approx(0.0367, abs=1e-4)
    assert not result["srm_detected"]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("equal", [True, False])
@pytest.mark.parametrize("n", SAMPLE_SIZES)
@pytest.mark.parametrize("k", GROUP_COUNTS)
def test_srm_without_mismatch_matches_scipy(k, n, equal, seed):
    rng = np.random.default_rng(1000 * seed + k)
    ratios = _ratios(k, rng, equal)
    observed = rng.multinomial(n, ratios)
    reference = stats.chisquare(observed, n * ratios)
    result = sample_ratio_mismatch_check(observed, ratios, alpha=0.001)
    assert result["chi_square"] == pytest.approx(reference.statistic, rel=1e-12, abs=1e-12)
    assert result["p_value"] == pytest.approx(reference.pvalue, rel=1e-10, abs=0)


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("shift", MISMATCH_SHIFTS)
@pytest.mark.parametrize("k", GROUP_COUNTS)
def test_srm_with_mismatch_matches_scipy(k, shift, alpha):
    rng = np.random.default_rng(k)
    ratios = np.full(k, 1.0 / k)
    actual = ratios.copy()
    actual[0] *= 1.0 + shift
    actual /= actual.sum()
    observed = rng.multinomial(100_000, actual)
    reference = stats.chisquare(observed, 100_000 * ratios)
    result = sample_ratio_mismatch_check(observed, ratios, alpha=alpha)
    assert result["chi_square"] == pytest.approx(reference.statistic, rel=1e-12, abs=0)
    assert result["p_value"] == pytest.approx(reference.pvalue, rel=1e-10, abs=0)
    assert result["srm_detected"] == (reference.pvalue < alpha)


@pytest.mark.parametrize("k", GROUP_COUNTS)
def test_perfect_split_gives_p_one(k):
    result = sample_ratio_mismatch_check([1000] * k, [1.0 / k] * k, alpha=0.001)
    assert result["chi_square"] == pytest.approx(0.0, abs=1e-12)
    assert result["p_value"] == pytest.approx(1.0, rel=1e-12)
    assert not result["srm_detected"]
