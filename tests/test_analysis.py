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

    

# --- adjust_for_multiple_metrics ---------------------------------------------

def _session_with_p_values(p_values):
    """Session whose results hold only the given p-values (all the correction reads)."""
    s = _session()
    for metric, p in p_values.items():
        s.results[metric] = {"p_value": p, "effect": 1.0, "significant": p < 0.05}
    return s


def test_correction_removes_a_chance_finding():
    # 0.03 is significant alone, but not among 5 metrics (BH threshold for the smallest is 0.01).
    s = _session_with_p_values({"m1": 0.03, "m2": 0.4, "m3": 0.6, "m4": 0.7, "m5": 0.9})
    rows = {r["metric"]: r for r in analysis.adjust_for_multiple_metrics(s, ["m1", "m2", "m3", "m4", "m5"])["metrics"]}
    assert rows["m1"]["significant_before_correction"] is True
    assert rows["m1"]["significant_after_correction"] is False


def test_correction_keeps_a_strong_finding():
    s = _session_with_p_values({"m1": 0.001, "m2": 0.4, "m3": 0.6})
    rows = {r["metric"]: r for r in analysis.adjust_for_multiple_metrics(s, ["m1", "m2", "m3"])["metrics"]}
    assert rows["m1"]["significant_after_correction"] is True


def test_bonferroni_is_stricter_than_benjamini_hochberg():
    # BH: the larger p-value 0.04 <= 2/2 * 0.05, so both pass. Bonferroni: both are above 0.05/2.
    s = _session_with_p_values({"m1": 0.03, "m2": 0.04})
    bh = analysis.adjust_for_multiple_metrics(s, ["m1", "m2"], "benjamini_hochberg")
    bonf = analysis.adjust_for_multiple_metrics(s, ["m1", "m2"], "bonferroni")
    assert [r["significant_after_correction"] for r in bh["metrics"]] == [True, True]
    assert [r["significant_after_correction"] for r in bonf["metrics"]] == [False, False]


def test_correction_uses_direction_for_outcome():
    s = _session()
    for metric in ("converted", "load_ms"):
        analysis.run_ab_test(s, metric)
    analysis.set_metric_direction(s, "load_ms", False, "inferred", "latency")
    rows = {r["metric"]: r for r in analysis.adjust_for_multiple_metrics(s, ["converted", "load_ms"])["metrics"]}
    assert rows["load_ms"]["outcome_after_correction"] == "significantly better"
    assert "outcome_after_correction" not in rows["converted"]   # no direction recorded


@pytest.mark.parametrize("metrics, message", [
    (["converted"], "at least 2"),
    (["converted", "converted"], "only once"),
    (["converted", "load_ms"], "run_ab_test"),
])
def test_correction_rejects_bad_input(metrics, message):
    s = _session()
    analysis.run_ab_test(s, "converted")
    with pytest.raises(AnalysisError, match=message):
        analysis.adjust_for_multiple_metrics(s, metrics)


def test_correction_rejects_unknown_method():
    s = _session_with_p_values({"m1": 0.01, "m2": 0.5})
    with pytest.raises(AnalysisError, match="method"):
        analysis.adjust_for_multiple_metrics(s, ["m1", "m2"], "holm")