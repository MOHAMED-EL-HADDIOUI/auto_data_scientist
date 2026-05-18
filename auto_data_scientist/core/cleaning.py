"""Data cleaning utilities: missing values, outliers, duplicates."""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


def handle_missing(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """Impute missing values column‑wise.

    Supported strategies: ``mean``, ``median``, ``most_frequent``, ``constant``.
    Numerical columns use the chosen numeric strategy; categorical columns
    default to ``most_frequent``.
    """
    df_clean = df.copy()
    for col in df_clean.columns:
        if df_clean[col].isna().any():
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                imp = SimpleImputer(strategy=strategy)
            else:
                imp = SimpleImputer(strategy="most_frequent")
            df_clean[col] = imp.fit_transform(df_clean[[col]]).ravel()
    return df_clean


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows, returning a new DataFrame."""
    return df.drop_duplicates().reset_index(drop=True)


def cap_outliers(df: pd.DataFrame, z_thresh: float = 3.0) -> pd.DataFrame:
    """Cap numeric outliers using Z‑score threshold.

    Values beyond ``z_thresh`` standard deviations are clipped to the
    nearest threshold value.
    """
    df_cap = df.copy()
    num_cols = df_cap.select_dtypes(include=["number"]).columns
    for col in num_cols:
        series = df_cap[col]
        mean = series.mean()
        std = series.std()
        if std == 0:
            continue
        z = (series - mean) / std
        upper = mean + z_thresh * std
        lower = mean - z_thresh * std
        df_cap[col] = series.clip(lower=lower, upper=upper)
    return df_cap

