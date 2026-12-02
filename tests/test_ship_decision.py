import pytest

from ab_agent.stats.result import CommonResultScheme
from ab_agent.stats.ship_decision import ship_decision
from ab_agent.stats.welch_test import welch_t_test


def _scheme(effect, p_value, metric="m"):
    return CommonResultScheme(
        metric=metric,
        method="welch_t",
        effect=effect,
        se=1.0,
        statistic=effect,
        p_value=p_value,
        ci_lower=effect - 2.0,
        ci_upper=effect + 2.0,
        alpha=0.05,
        n_a=100,
        n_b=100,
        df=198.0,
    )


def test_dict_input_still_works():
    out = ship_decision({"p_value": 0.01, "effect": 1.0, "alpha": 0.05}, [])
    assert out == {"ship": True, "reason": "ship"}


def test_scheme_primary_ships():
    assert ship_decision(_scheme(1.0, 0.01), [])["ship"] is True


def test_scheme_primary_not_significant():
    out = ship_decision(_scheme(1.0, 0.2), [])
    assert out == {"ship": False, "reason": "primary metric not significant"}


def test_negative_effect_does_not_ship_by_default():
    out = ship_decision(_scheme(-30.0, 0.01), [])
    assert out == {"ship": False, "reason": "primary metric effect not positive"}


def test_lower_is_better_primary_ships():
    out = ship_decision(_scheme(-30.0, 0.01), [], primary_direction="negative")
    assert out == {"ship": True, "reason": "ship"}


def test_lower_is_better_primary_with_increase_does_not_ship():
    out = ship_decision(_scheme(30.0, 0.01), [], primary_direction="negative")
    assert out == {"ship": False, "reason": "primary metric effect not negative"}


@pytest.mark.parametrize("direction", ["up", "", None, "Positive"])
def test_invalid_primary_direction_raises(direction):
    with pytest.raises(ValueError):
        ship_decision(_scheme(1.0, 0.01), [], primary_direction=direction)


def test_scheme_guardrail_with_harm_direction_blocks_ship():
    guardrail = (_scheme(-2.0, 0.01, metric="retention"), "negative")
    out = ship_decision(_scheme(1.0, 0.01), [guardrail])
    assert out == {"ship": False, "reason": "guardrail 0 harmed"}


def test_scheme_guardrail_not_harmed_ships():
    guardrail = (_scheme(2.0, 0.01, metric="retention"), "negative")
    assert ship_decision(_scheme(1.0, 0.01), [guardrail])["ship"] is True


def test_scheme_guardrail_without_harm_direction_raises():
    with pytest.raises(ValueError):
        ship_decision(_scheme(1.0, 0.01), [_scheme(-2.0, 0.01)])


def test_scheme_guardrail_with_invalid_harm_direction_raises():
    with pytest.raises(ValueError):
        ship_decision(_scheme(1.0, 0.01), [(_scheme(-2.0, 0.01), "down")])


def test_welch_result_goes_straight_into_ship_decision():
    control = [10.0, 11.0, 9.0, 10.5, 9.5, 10.0, 10.2, 9.8]
    treatment = [12.0, 13.0, 11.5, 12.5, 12.2, 11.8, 12.4, 12.1]
    primary = welch_t_test(control, treatment, metric="revenue")
    out = ship_decision(primary, [])
    assert out == {"ship": True, "reason": "ship"}
