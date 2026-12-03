"""Bridge between the agent and the stats package.

Plain, deterministic Python: no calls to Claude here. Every function takes the
session, checks its inputs, calls your stats functions and returns a dict.
Because nothing here depends on the model, all of it can be tested with pytest.
"""
import re

import numpy as np
import pandas as pd

from ab_agent.agent import config
from ab_agent.agent.session import ExperimentSession, MetricDirection
from ab_agent.stats.multiple_testing_corrections import (
    benjamini_hochberg_correction,
    bonferroni_correction,
)
from ab_agent.stats.power_and_sample_size import (
    two_proportion_required_sample_size_per_variant,
    two_proportion_statistical_power,
    welch_required_sample_size_per_variant,
    welch_statistical_power,
)
from ab_agent.stats.result import CommonResultScheme
from ab_agent.stats.ship_decision import ship_decision
from ab_agent.stats.srm_diagnostics import sample_ratio_mismatch_check
from ab_agent.stats.two_prop_hyp_test import two_prop_z_test
from ab_agent.stats.welch_test import welch_t_test


class AnalysisError(Exception):
    """A problem the model can fix. The message is written for Claude to read."""


# --- helpers ------------------------------------------------------------------

def _require_column(session: ExperimentSession, column: str):
    if column not in session.df.columns:
        available = ", ".join(str(c) for c in session.df.columns)
        raise AnalysisError(f"Column '{column}' does not exist. Available columns: {available}.")


def _require_configured(session: ExperimentSession):
    if not session.is_configured:
        raise AnalysisError("Groups are not set up yet. Call configure_experiment first.")


def _match_label(series: pd.Series, label: str):
    """Find the real value in the column that the model meant.

    The model always sends labels as text, but the CSV may store 0/1 or 1.0/2.0.
    """
    values = series.dropna().unique()
    for value in values:
        if str(value) == str(label):
            return value
    for value in values:  # second pass, so that "1" matches 1.0
        try:
            if float(value) == float(label):
                return value
        except (TypeError, ValueError):
            pass
    shown = [str(v) for v in values[:20]]
    raise AnalysisError(f"Value '{label}' not found in column '{series.name}'. Existing values: {shown}.")


def _metric_values(session: ExperimentSession, metric: str):
    """Return (control, treatment, n_missing): float arrays without missing values."""
    _require_configured(session)
    _require_column(session, metric)
    if metric == session.group_column:
        raise AnalysisError("The group column cannot be used as a metric.")

    raw = session.df[metric]
    if pd.api.types.is_bool_dtype(raw):
        raw = raw.astype(float)
    numeric = pd.to_numeric(raw, errors="coerce")   # text that is not a number -> NaN
    if numeric.notna().sum() == 0:
        raise AnalysisError(
            f"Column '{metric}' has no numeric values, so it cannot be tested. "
            "Metrics must be numbers (use 0/1 for yes/no metrics)."
        )

    groups = session.df[session.group_column]
    in_experiment = groups.isin([session.control_label, session.treatment_label])
    control = numeric[groups == session.control_label].dropna().to_numpy(dtype=float)
    treatment = numeric[groups == session.treatment_label].dropna().to_numpy(dtype=float)
    n_missing = int(numeric[in_experiment].isna().sum())
    return control, treatment, n_missing


def _is_binary(values: np.ndarray) -> bool:
    return values.size > 0 and set(np.unique(values).tolist()) <= {0.0, 1.0}


def _outcome(result: dict, direction: MetricDirection) -> str:
    if not result["significant"]:
        return "no significant change"
    improved = result["effect"] > 0 if direction.higher_is_better else result["effect"] < 0
    return "significantly better" if improved else "significantly worse"


# --- tools --------------------------------------------------------------------

def configure_experiment(session, group_column, control_label, treatment_label):
    _require_column(session, group_column)
    groups = session.df[group_column]
    distinct = groups.dropna().unique()
    if len(distinct) != 2:
        raise AnalysisError(
            f"Version 1 supports exactly 2 groups, but column '{group_column}' has "
            f"{len(distinct)} distinct values: {[str(v) for v in distinct[:20]]}. "
            "Pick another column, or tell the user this is not supported yet."
        )
    control = _match_label(groups, control_label)
    treatment = _match_label(groups, treatment_label)
    if control == treatment:
        raise AnalysisError("Control and treatment must be two different values.")

    session.group_column = group_column
    session.control_label = control
    session.treatment_label = treatment
    session.reset_analysis()
    return {
        "group_column": group_column,
        "control": str(control),
        "treatment": str(treatment),
        "n_control": int((groups == control).sum()),
        "n_treatment": int((groups == treatment).sum()),
        "rows_without_group": int(groups.isna().sum()),
    }


def check_sample_ratio(session, expected_control_share=0.5, alpha=config.SRM_ALPHA):
    _require_configured(session)
    if not 0 < expected_control_share < 1:
        raise AnalysisError("expected_control_share must be between 0 and 1, e.g. 0.5 for a 50/50 split.")

    groups = session.df[session.group_column]
    observed = [
        int((groups == session.control_label).sum()),
        int((groups == session.treatment_label).sum()),
    ]
    raw = sample_ratio_mismatch_check(
        observed, [expected_control_share, 1 - expected_control_share], alpha
    )
    session.srm = {
        "observed_counts": {"control": observed[0], "treatment": observed[1]},
        "expected_control_share": expected_control_share,
        "observed_control_share": observed[0] / sum(observed),
        "chi_square": float(raw["chi_square"]),
        "degrees_of_freedom": int(raw["degrees_of_freedom"]),
        "p_value": float(raw["p_value"]),
        "alpha": alpha,
        "srm_detected": bool(raw["srm_detected"]),
    }
    session.decision = None
    return session.srm


def set_metric_direction(session, metric, higher_is_better, source, reasoning):
    _require_column(session, metric)
    if not isinstance(higher_is_better, bool):
        raise AnalysisError("higher_is_better must be true or false.")
    if source not in ("user", "inferred"):
        raise AnalysisError("source must be 'user' or 'inferred'.")
    session.directions[metric] = MetricDirection(higher_is_better, source, reasoning)
    session.decision = None
    return {"metric": metric, "higher_is_better": higher_is_better, "source": source}


def run_ab_test(session, metric, metric_type="auto", alpha=config.DEFAULT_ALPHA):
    if not 0 < alpha < 1:
        raise AnalysisError("alpha must be between 0 and 1, e.g. 0.05.")
    control, treatment, n_missing = _metric_values(session, metric)
    if control.size < 2 or treatment.size < 2:
        raise AnalysisError(
            f"Metric '{metric}' needs at least 2 values per group, "
            f"got {control.size} (control) and {treatment.size} (treatment)."
        )

    binary = _is_binary(np.concatenate([control, treatment]))
    if metric_type == "auto":
        metric_type = "binary" if binary else "continuous"
    elif metric_type == "binary" and not binary:
        raise AnalysisError(f"Metric '{metric}' has values other than 0 and 1, so it is not binary.")
    elif metric_type not in ("binary", "continuous"):
        raise AnalysisError("metric_type must be 'auto', 'binary' or 'continuous'.")

    confidence = 1 - alpha
    if metric_type == "binary":
        raw = two_prop_z_test(
            int(control.sum()), int(control.size), int(treatment.sum()), int(treatment.size), confidence
        )
        method, statistic, df = "two_proportion_z_test", raw["z"], None
    else:
        raw = welch_t_test(control, treatment, confidence)
        method, statistic, df = "welch_t_test", raw["t"], raw["df"]

    # Your common result scheme validates the numbers and gives one shape for every test.
    result = CommonResultScheme(
        metric=metric, method=method, effect=raw["effect"], se=raw["se"],
        statistic=statistic, p_value=raw["p_value"],
        ci_lower=raw["ci_lower"], ci_upper=raw["ci_upper"], alpha=alpha,
        n_a=int(control.size), n_b=int(treatment.size), df=df,
    )
    mean_control = float(control.mean())
    out = result.to_dict()
    out.update({
        "metric_type": metric_type,
        "effect_definition": "treatment mean minus control mean, in the metric's own units",
        "confidence_level": confidence,
        "mean_control": mean_control,
        "mean_treatment": float(treatment.mean()),
        "relative_lift": out["effect"] / mean_control if mean_control != 0 else None,
        "std_control": float(control.std(ddof=1)),
        "std_treatment": float(treatment.std(ddof=1)),
        "missing_or_non_numeric_rows": n_missing,
    })
    session.results[metric] = out
    session.decision = None
    return out


def power_analysis(session, metric, minimum_detectable_effect, power=config.DEFAULT_POWER):
    result = session.results.get(metric)
    if result is None:
        raise AnalysisError(f"Call run_ab_test for '{metric}' first; power analysis uses its numbers.")
    if not 0 < power < 1:
        raise AnalysisError("power must be between 0 and 1, e.g. 0.8.")
    mde = float(minimum_detectable_effect)
    if mde == 0:
        raise AnalysisError("minimum_detectable_effect must not be 0.")

    alpha = result["alpha"]
    n_now = min(result["n_a"], result["n_b"])   # conservative: the smaller group

    if result["metric_type"] == "binary":
        baseline = result["mean_control"]
        if not 0 < baseline < 1 or not 0 < baseline + mde < 1:
            raise AnalysisError(
                f"For a rate, baseline ({baseline:.4f}) and baseline + MDE must both be between 0 and 1. "
                "Give the MDE in absolute terms, e.g. 0.01 for one percentage point."
            )
        required = two_proportion_required_sample_size_per_variant(baseline, mde, alpha, power)
        achieved = two_proportion_statistical_power(n_now, baseline, mde, alpha)
    else:
        std_a, std_b = result["std_control"], result["std_treatment"]
        if std_a <= 0 or std_b <= 0:
            raise AnalysisError("A group has zero variance, so power cannot be computed.")
        required = welch_required_sample_size_per_variant(std_a, std_b, mde, alpha, power)
        achieved = welch_statistical_power(n_now, std_a, std_b, mde, alpha)

    return {
        "metric": metric,
        "minimum_detectable_effect": mde,
        "alpha": alpha,
        "target_power": power,
        "required_n_per_group": int(required),
        "current_n_per_group": int(n_now),
        "power_at_current_n": float(achieved),
        "enough_data": n_now >= required,
    }


_CORRECTIONS = {
    "benjamini_hochberg": benjamini_hochberg_correction,
    "bonferroni": bonferroni_correction,
}


def adjust_for_multiple_metrics(session, metrics, method="benjamini_hochberg", alpha=config.DEFAULT_ALPHA):
    """Correct for testing several secondary metrics at once.

    With 20 metrics and alpha 0.05, about one of them looks significant by pure
    chance. The primary metric and guardrails are not corrected here: the primary
    was chosen before looking at the data, and correcting guardrails would make
    it harder to notice harm.
    """
    metrics = list(metrics or [])
    if len(metrics) < 2:
        raise AnalysisError("A correction needs at least 2 metrics. With one metric, use its run_ab_test result.")
    if len(set(metrics)) != len(metrics):
        raise AnalysisError("Each metric may appear only once in the list.")
    if method not in _CORRECTIONS:
        raise AnalysisError(f"method must be one of: {', '.join(_CORRECTIONS)}.")
    if not 0 < alpha < 1:
        raise AnalysisError("alpha must be between 0 and 1, e.g. 0.05.")
    missing = [m for m in metrics if m not in session.results]
    if missing:
        raise AnalysisError(f"Call run_ab_test first for: {', '.join(missing)}.")

    p_values = [session.results[m]["p_value"] for m in metrics]
    significant = _CORRECTIONS[method](p_values, alpha)

    rows = []
    for metric, p_value, is_significant in zip(metrics, p_values, significant):
        row = {
            "metric": metric,
            "p_value": p_value,
            "significant_before_correction": bool(p_value < alpha),
            "significant_after_correction": bool(is_significant),
        }
        direction = session.directions.get(metric)
        if direction is not None:
            row["outcome_after_correction"] = _outcome(
                {**session.results[metric], "significant": bool(is_significant)}, direction
            )
        rows.append(row)

    return {
        "method": method,
        "alpha": alpha,
        "number_of_metrics": len(metrics),
        "metrics": rows,
        "note": "Use significant_after_correction when you report these metrics.",
    }

_GUARDRAIL_REASON = re.compile(r"guardrail (\d+) harmed")
_READABLE_REASONS = {
    "ship": "the primary metric is significantly better and no guardrail is significantly worse",
    "primary metric not significant": "the primary metric shows no significant change",
    "primary metric effect not positive": "the primary metric changed in the wrong direction",
}


def _metric_summary(session, metric):
    r, d = session.results[metric], session.directions[metric]
    return {
        "metric": metric,
        "method": r["method"],
        "mean_control": r["mean_control"],
        "mean_treatment": r["mean_treatment"],
        "effect": r["effect"],
        "relative_lift": r["relative_lift"],
        "ci_lower": r["ci_lower"],
        "ci_upper": r["ci_upper"],
        "p_value": r["p_value"],
        "higher_is_better": d.higher_is_better,
        "direction_source": d.source,
        "outcome": _outcome(r, d),
    }


def make_ship_decision(session, primary_metric, guardrail_metrics=None):
    guardrail_metrics = list(guardrail_metrics or [])
    if primary_metric in guardrail_metrics:
        raise AnalysisError("The primary metric cannot also be a guardrail.")

    # Refuse to decide until every input exists. The message tells Claude what to do.
    metrics = [primary_metric, *guardrail_metrics]
    problems = []
    if session.srm is None:
        problems.append("call check_sample_ratio")
    missing_results = [m for m in metrics if m not in session.results]
    if missing_results:
        problems.append(f"call run_ab_test for: {', '.join(missing_results)}")
    missing_directions = [m for m in metrics if m not in session.directions]
    if missing_directions:
        problems.append(
            f"call set_metric_direction for: {', '.join(missing_directions)} "
            "(use ask_user first if it is not obvious whether higher is better)"
        )
    if problems:
        raise AnalysisError("Cannot decide yet. First " + "; ".join(problems) + ".")

    # ship_decision treats a positive primary effect as an improvement,
    # so for "lower is better" metrics we flip the sign before calling it.
    primary_input = dict(session.results[primary_metric])
    if not session.directions[primary_metric].higher_is_better:
        primary_input["effect"] = -primary_input["effect"]

    # For guardrails, ship_decision already understands direction via harm_direction.
    guardrail_inputs = []
    for metric in guardrail_metrics:
        g = dict(session.results[metric])
        g["harm_direction"] = "negative" if session.directions[metric].higher_is_better else "positive"
        guardrail_inputs.append(g)

    raw = ship_decision(primary_input, guardrail_inputs)

    ship = raw["ship"]
    match = _GUARDRAIL_REASON.fullmatch(raw["reason"])
    if match:
        reason = f"guardrail metric '{guardrail_metrics[int(match.group(1))]}' got significantly worse"
    else:
        reason = _READABLE_REASONS.get(raw["reason"], raw["reason"])

    # Extra gate on top of your rule: with an SRM, no result can be trusted.
    if session.srm["srm_detected"]:
        ship = False
        reason = ("sample ratio mismatch: group sizes do not match the planned split, so randomization "
                  "or logging may be broken and the results cannot be trusted")

    session.decision = {
        "ship": ship,
        "reason": reason,
        "rule": "Ship only if the primary metric is significantly better, no guardrail is "
                "significantly worse, and there is no sample ratio mismatch.",
        "srm_detected": session.srm["srm_detected"],
        "primary": _metric_summary(session, primary_metric),
        "guardrails": [_metric_summary(session, m) for m in guardrail_metrics],
        "ship_decision_raw_output": raw,
    }
    return session.decision