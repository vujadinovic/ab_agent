import json
import math

import numpy as np
import pytest

from ab_agent.stats.result import CommonResultScheme
from ab_agent.stats.two_prop_hyp_test import two_prop_z_test
from ab_agent.stats.welch_test import welch_t_test


def _valid(**overrides):
    fields = {
        "metric": "conversion",
        "method": "welch_t",
        "effect": 1.0,
        "se": 0.5,
        "statistic": 2.0,
        "p_value": 0.04,
        "ci_lower": 0.1,
        "ci_upper": 1.9,
        "alpha": 0.05,
        "n_a": 10,
        "n_b": 12,
        "df": 19.3,
    }
    fields.update(overrides)
    return CommonResultScheme(**fields)


def test_valid_result_is_created():
    r = _valid()
    assert r.p_value == 0.04
    assert r.n_a == 10


def test_result_is_frozen():
    r = _valid()
    with pytest.raises(AttributeError):
        r.p_value = 0.5


@pytest.mark.parametrize("statistic", [math.inf, -math.inf])
def test_infinite_statistic_is_allowed(statistic):
    r = _valid(statistic=statistic, se=0.0, p_value=0.0, ci_lower=1.0, ci_upper=1.0)
    assert r.statistic == statistic


@pytest.mark.parametrize(
    "field, value",
    [
        ("p_value", 7.0),
        ("p_value", -0.1),
        ("p_value", math.nan),
        ("alpha", 0.0),
        ("alpha", 1.0),
        ("alpha", math.nan),
        ("statistic", math.nan),
        ("ci_lower", 5.0),
        ("n_a", -1),
        ("n_b", -1),
    ],
)
def test_invalid_value_raises(field, value):
    with pytest.raises(ValueError):
        _valid(**{field: value})


def test_to_dict_has_all_fields():
    d = _valid().to_dict()
    assert set(d) == {
        "metric", "method", "effect", "se", "statistic", "p_value",
        "ci_lower", "ci_upper", "alpha", "n_a", "n_b", "df",
        "alternative", "significant",
    }


def test_invalid_alternative_raises():
    with pytest.raises(ValueError):
        _valid(alternative="greater")


@pytest.mark.parametrize("p_value, expected", [(0.04, True), (0.05, False), (0.5, False)])
def test_significant_compares_p_value_with_alpha(p_value, expected):
    assert _valid(p_value=p_value).to_dict()["significant"] is expected


def test_to_dict_converts_numpy_types():
    d = _valid(statistic=np.float64(2.0), n_a=np.int64(10)).to_dict()
    assert type(d["statistic"]) is float
    assert type(d["n_a"]) is int


def test_to_dict_survives_json_round_trip_with_inf():
    r = _valid(statistic=math.inf, se=0.0, p_value=0.0, ci_lower=1.0, ci_upper=1.0)
    back = json.loads(json.dumps(r.to_dict()))
    assert back["statistic"] == math.inf
    assert back == r.to_dict()


def test_welch_t_test_returns_scheme():
    r = welch_t_test([1.0, 2.0, 3.0], [2.0, 4.0, 6.0, 8.0], metric="revenue", alpha=0.05)
    assert isinstance(r, CommonResultScheme)
    assert (r.metric, r.method, r.n_a, r.n_b) == ("revenue", "welch_t", 3, 4)
    assert r.df is not None


def test_welch_t_test_zero_variance_returns_scheme():
    r = welch_t_test([1.0, 1.0], [2.0, 2.0], metric="m")
    assert r.statistic == math.inf
    assert r.p_value == 0.0


def test_two_prop_z_test_returns_scheme():
    r = two_prop_z_test(100, 1000, 120, 1000, metric="conversion", alpha=0.05)
    assert isinstance(r, CommonResultScheme)
    assert (r.metric, r.method, r.n_a, r.n_b, r.df) == ("conversion", "two_prop_z", 1000, 1000, None)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 1.5, -0.1, math.nan])
def test_tests_reject_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        welch_t_test([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], metric="m", alpha=alpha)
    with pytest.raises(ValueError):
        two_prop_z_test(10, 100, 12, 100, metric="m", alpha=alpha)


def test_metric_is_required():
    with pytest.raises(TypeError):
        welch_t_test([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])
