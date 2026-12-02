import numpy as np
import pandas as pd
import pytest

from ab_agent.agent import analysis
from ab_agent.agent.analysis import AnalysisError
from ab_agent.agent.session import ExperimentSession


def _session():
    rng = np.random.default_rng(0)
    half = 1000
    df = pd.DataFrame({
        "variant": np.repeat(["A", "B"], half),
        "converted": np.concatenate([rng.binomial(1, 0.10, half), rng.binomial(1, 0.20, half)]),
        "load_ms": np.concatenate([rng.normal(1000, 100, half), rng.normal(900, 100, half)]),
    })
    s = ExperimentSession(df)
    analysis.configure_experiment(s, "variant", "A", "B")
    analysis.check_sample_ratio(s)
    return s


def test_binary_metric_uses_z_test():
    r = analysis.run_ab_test(_session(), "converted")
    assert r["method"] == "two_proportion_z_test"
    assert r["significant"] and r["effect"] > 0


def test_decision_requires_direction():
    s = _session()
    analysis.run_ab_test(s, "converted")
    with pytest.raises(AnalysisError, match="set_metric_direction"):
        analysis.make_ship_decision(s, "converted")


def test_lower_is_better_primary_is_flipped():
    s = _session()
    analysis.run_ab_test(s, "load_ms")          # treatment is ~100 ms faster
    analysis.set_metric_direction(s, "load_ms", False, "inferred", "latency")
    assert analysis.make_ship_decision(s, "load_ms")["ship"] is True


def test_guardrail_direction_is_respected():
    s = _session()
    for metric in ("converted", "load_ms"):
        analysis.run_ab_test(s, metric)
    analysis.set_metric_direction(s, "converted", True, "inferred", "conversion")
    # If higher load_ms were better, treatment (lower load_ms) would harm the guardrail.
    analysis.set_metric_direction(s, "load_ms", True, "user", "test")
    decision = analysis.make_ship_decision(s, "converted", ["load_ms"])
    assert decision["ship"] is False and "load_ms" in decision["reason"]