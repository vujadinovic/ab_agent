"""State of one analysis session.

The model never holds data. It refers to columns by name, and every number
it sees comes from a tool that reads this object.
"""
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class MetricDirection:
    higher_is_better: bool
    source: str      # "user" (the user said so) or "inferred" (obvious from the name/question)
    reasoning: str


@dataclass
class ExperimentSession:
    df: pd.DataFrame
    group_column: str | None = None
    control_label: object = None      # the real value from the CSV (str, int, ...)
    treatment_label: object = None
    srm: dict | None = None
    directions: dict[str, MetricDirection] = field(default_factory=dict)
    results: dict[str, dict] = field(default_factory=dict)   # metric -> test result
    decision: dict | None = None

    @property
    def is_configured(self) -> bool:
        return self.group_column is not None

    def reset_analysis(self):
        """Forget everything computed from an earlier group setup."""
        self.srm = None
        self.results.clear()
        self.decision = None