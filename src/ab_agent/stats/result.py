import math
from dataclasses import asdict, dataclass

ALTERNATIVES = ("two-sided",)


def validate_alpha(alpha):
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

@dataclass(frozen=True)
class CommonResultScheme:
    metric: str
    method: str
    effect: float
    se: float
    statistic: float
    p_value: float
    ci_lower: float
    ci_upper: float
    alpha: float
    n_a: int
    n_b: int
    df: float | None = None
    alternative: str = "two-sided"

    def __post_init__(self):
        if not 0.0 <= self.p_value <= 1.0:
            raise ValueError(f"p_value must be in [0, 1], got {self.p_value}.")
        validate_alpha(self.alpha)
        if math.isnan(self.statistic):
            raise ValueError("statistic must not be nan.")
        if not self.ci_lower <= self.ci_upper:
            raise ValueError(
                f"ci_lower must be <= ci_upper, got [{self.ci_lower}, {self.ci_upper}]."
            )
        if self.n_a < 0 or self.n_b < 0:
            raise ValueError(f"n_a and n_b must be >= 0, got {self.n_a} and {self.n_b}.")
        if self.alternative not in ALTERNATIVES:
            raise ValueError(
                f"alternative must be one of {ALTERNATIVES}, got {self.alternative!r}."
            )

    def to_dict(self) -> dict:
        out = {}
        for key, value in asdict(self).items():
            if hasattr(value, "item"):
                value = value.item()
            out[key] = value
        out["significant"] = bool(self.p_value < self.alpha)
        return out
