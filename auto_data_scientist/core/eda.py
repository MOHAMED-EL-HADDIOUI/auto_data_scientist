"""Exploratory Data Analysis helpers.

Provides quick statistical summaries and common visualizations
using seaborn/matplotlib.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Union


def basic_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Return a one‑row DataFrame with summary stats per column.
    The result mimics a tiny pandas‑profiling output.
    """
    summary = []
    for col in df.columns:
        series = df[col]
        typ = series.dtype
        missing = series.isna().mean()
        uniq = series.nunique()
        summary.append({
            "column": col,
            "dtype": str(typ),
            "missing%": round(missing * 100, 2),
            "unique": uniq,
            "example": series.dropna().iloc[0] if not series.dropna().empty else None,
        })
    return pd.DataFrame(summary)


def correlation_heatmap(df: pd.DataFrame, output_path: Union[str, Path] = None) -> str:
    """Create a Pearson correlation heatmap for numeric columns."""
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.empty:
        raise ValueError("No numeric columns to compute correlations.")
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return str(output_path)
    plt.close(fig)
    return "fig"


def missing_value_chart(df: pd.DataFrame, output_path: Union[str, Path] = None) -> str:
    """Create a horizontal bar chart showing % of missing values per column."""
    missing = df.isna().mean().sort_values(ascending=True) * 100
    missing = missing[missing > 0]
    if missing.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, max(3, len(missing) * 0.4)))
    colors = ["#ef4444" if v > 30 else "#f59e0b" if v > 10 else "#22c55e" for v in missing]
    missing.plot.barh(ax=ax, color=colors)
    ax.set_xlabel("Missing %", fontsize=11)
    ax.set_title("Missing Values by Column", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 100)
    for i, (col, val) in enumerate(missing.items()):
        ax.text(val + 1, i, f"{val:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return str(output_path)
    plt.close(fig)
    return None


def distribution_plots(df: pd.DataFrame, output_path: Union[str, Path] = None) -> str:
    """Create distribution plots for all numeric columns."""
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        return None

    n = len(numeric_cols)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if nrows * ncols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, col in enumerate(numeric_cols):
        ax = axes[i]
        data = df[col].dropna()
        ax.hist(data, bins=30, color="#6366f1", alpha=0.7, edgecolor="white")
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_ylabel("Count")
        mean_val = data.mean()
        ax.axvline(mean_val, color="#ef4444", linestyle="--", label=f"Mean: {mean_val:.2f}")
        ax.legend(fontsize=8)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return str(output_path)
    plt.close(fig)
    return None


def target_distribution(df: pd.DataFrame, target: str, output_path: Union[str, Path] = None) -> str:
    """Create a distribution chart for the target variable (histogram or bar chart)."""
    y = df[target]
    fig, ax = plt.subplots(figsize=(8, 4))

    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 20:
        ax.hist(y.dropna(), bins=40, color="#a855f7", alpha=0.8, edgecolor="white")
        ax.set_ylabel("Count")
    else:
        counts = y.value_counts()
        colors = sns.color_palette("viridis", len(counts))
        counts.plot.bar(ax=ax, color=colors)
        ax.set_ylabel("Count")
        plt.xticks(rotation=45, ha="right")

    ax.set_title(f"Target Variable: {target}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return str(output_path)
    plt.close(fig)
    return None
