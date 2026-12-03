"""A compact description of the CSV: what Claude sees instead of the raw rows."""
import pandas as pd

from ab_agent.agent.loading import MAX_DISTINCT_VALUES


def profile_column(series: pd.Series) -> dict:
    n_unique = int(series.nunique(dropna=True))
    info = {
        "name": str(series.name),
        "dtype": str(series.dtype),
        "missing": int(series.isna().sum()),
        "distinct_values": n_unique,
    }
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        info.update(min=float(series.min()), max=float(series.max()), mean=float(series.mean()))
    # Only list values for low-cardinality columns: exactly the ones loading.py sanitized.
    # High-cardinality text (user ids, free text) is never shown to the model.
    if n_unique <= MAX_DISTINCT_VALUES:
        info["values"] = sorted(str(v) for v in series.dropna().unique())
    return info


def profile_dataframe(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": [profile_column(df[name]) for name in df.columns],
    }