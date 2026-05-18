"""Detect the ML problem type based on target column characteristics."""

import pandas as pd


def detect_problem_type(df: pd.DataFrame, target: str) -> str:
    """Return one of: ``regression``, ``binary_classification``, ``multiclass_classification``, ``time_series``.
    Simple heuristics are used – more sophisticated checks can be added later.
    """
    y = df[target]
    # Time‑series if datetime and sorted index
    if pd.api.types.is_datetime64_any_dtype(y):
        return "time_series"
    # Count unique values
    uniq = y.nunique()
    if uniq == 2:
        return "binary_classification"
    if not pd.api.types.is_numeric_dtype(y):
        return "multiclass_classification"
    if y.dtype.kind in "ui" and uniq <= 20:
        return "multiclass_classification"
    # Default to regression for numeric continuous targets
    return "regression"

