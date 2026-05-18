"""Schema inference and target‑column suggestion utilities."""

import pandas as pd
from typing import Dict


def infer_schema(df: pd.DataFrame) -> Dict[str, str]:
    """Return a simple mapping of column names to inferred types.

    Types are one of ``numeric``, ``datetime``, ``categorical``.
    """
    schema = {}
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            schema[col] = "datetime"
        elif pd.api.types.is_numeric_dtype(series):
            schema[col] = "numeric"
        else:
            schema[col] = "categorical"
    return schema


def suggest_target(df: pd.DataFrame) -> str:
    """Heuristic to suggest a target column.

    Chooses the column with the highest cardinality that is **not** a
    pure identifier (i.e., not unique for every row).
    """
    # drop columns that are unique identifiers
    candidates = [c for c in df.columns if df[c].nunique() < len(df) * 0.9]
    if not candidates:
        # fallback to the last column
        return df.columns[-1]
    # pick column with most distinct values (potential label)
    return max(candidates, key=lambda c: df[c].nunique())

