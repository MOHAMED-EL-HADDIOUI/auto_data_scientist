"""Evaluation and explainability utilities.

Computes metrics appropriate for the detected problem type, generates
SHAP summary plots, feature importance bar charts, cross-validation
scores, and a model comparison chart.
"""

from typing import Dict, Any, List
import numpy as np
import logging

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# SHAP is optional – import lazily to avoid hard dependency failures
try:
    import shap
except Exception:  # pragma: no cover
    shap = None

logger = logging.getLogger(__name__)


def evaluate_models(
    models: Dict[str, Any],
    preds: Dict[str, np.ndarray],
    X_test: np.ndarray,
    y_true: np.ndarray,
    problem: str,
    X_train: np.ndarray = None,
    y_train: np.ndarray = None,
) -> Dict[str, Dict[str, Any]]:
    """Return comprehensive metrics, feature importances, and optional SHAP plots per model.

    Parameters
    ----------
    models : dict
        Mapping model name → fitted estimator.
    preds : dict
        Mapping model name → predictions on ``X_test``.
    X_test : np.ndarray
        Test feature matrix.
    y_true : np.ndarray
        Ground-truth target values.
    problem : str
        One of ``regression``, ``binary_classification``, ``multiclass_classification``.
    X_train : np.ndarray, optional
        Training features (used for cross-validation if provided).
    y_train : np.ndarray, optional
        Training labels (used for cross-validation if provided).
    """
    results: Dict[str, Dict[str, Any]] = {}

    for name, y_pred in preds.items():
        res: Dict[str, Any] = {}
        model_obj = models.get(name)

        if problem.startswith("regression"):
            res["R2"] = round(r2_score(y_true, y_pred), 4)
            res["MAE"] = round(mean_absolute_error(y_true, y_pred), 4)
            res["RMSE"] = round(np.sqrt(mean_squared_error(y_true, y_pred)), 4)
        else:
            res["Accuracy"] = round(accuracy_score(y_true, y_pred), 4)
            res["F1"] = round(f1_score(y_true, y_pred, average="weighted"), 4)
            res["Precision"] = round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4)
            res["Recall"] = round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4)
            if len(np.unique(y_true)) == 2:
                try:
                    prob = y_pred if y_pred.ndim == 1 else y_pred[:, 1]
                    res["ROC_AUC"] = round(roc_auc_score(y_true, prob), 4)
                except Exception:
                    pass

        # Cross-validation (if training data provided)
        if X_train is not None and y_train is not None and model_obj is not None:
            try:
                scoring = "r2" if problem.startswith("regression") else "accuracy"
                cv_scores = cross_val_score(model_obj, X_train, y_train, cv=5, scoring=scoring)
                res["CV_Mean"] = round(cv_scores.mean(), 4)
                res["CV_Std"] = round(cv_scores.std(), 4)
            except Exception as e:
                logger.warning(f"Cross-validation failed for {name}: {e}")

        # Native feature importance (works for all tree-based models)
        if model_obj is not None and hasattr(model_obj, "feature_importances_"):
            try:
                importances = model_obj.feature_importances_
                fig, ax = plt.subplots(figsize=(8, max(3, len(importances) * 0.25)))
                top_n = min(20, len(importances))
                indices = np.argsort(importances)[-top_n:]
                ax.barh(range(top_n), importances[indices], color="#6366f1", alpha=0.85)
                ax.set_yticks(range(top_n))
                ax.set_yticklabels([f"Feature {i}" for i in indices], fontsize=9)
                ax.set_xlabel("Importance")
                ax.set_title(f"Top {top_n} Feature Importances – {name.upper()}", fontweight="bold")
                plt.tight_layout()
                fi_path = f"feature_imp_{name}.png"
                fig.savefig(fi_path, bbox_inches="tight", dpi=150)
                plt.close(fig)
                res["feature_importance_plot"] = fi_path
            except Exception as e:
                logger.warning(f"Feature importance plot failed for {name}: {e}")

        # SHAP explainability
        if shap is not None and model_obj is not None:
            try:
                expl = shap.TreeExplainer(model_obj)
                shap_vals = expl.shap_values(X_test[:100])
                fig_path = f"shap_{name}.png"
                shap.summary_plot(shap_vals, features=X_test[:100], plot_type="bar", show=False)
                plt.savefig(fig_path, bbox_inches="tight", dpi=150)
                plt.close()
                res["shap_plot"] = fig_path
            except Exception as e:
                logger.debug(f"SHAP failed for {name}: {e}")

        results[name] = res

    return results


def generate_comparison_chart(eval_results: Dict[str, Dict[str, Any]], problem: str, output_path: str = "model_comparison.png") -> str:
    """Generate a grouped bar chart comparing models on key metrics."""
    primary_metric = "R2" if problem.startswith("regression") else "Accuracy"
    secondary_metric = "MAE" if problem.startswith("regression") else "F1"

    model_names = list(eval_results.keys())
    primary_vals = [eval_results[m].get(primary_metric, 0) for m in model_names]
    secondary_vals = [eval_results[m].get(secondary_metric, 0) for m in model_names]

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, primary_vals, width, label=primary_metric, color="#6366f1", alpha=0.9)
    bars2 = ax.bar(x + width / 2, secondary_vals, width, label=secondary_metric, color="#a855f7", alpha=0.9)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([n.upper() for n in model_names], fontsize=11)
    ax.legend(fontsize=10)

    # Value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return output_path


def select_best_model(eval_results: Dict[str, Dict[str, Any]], problem: str) -> str:
    """Return the name of the best-performing model based on primary metric."""
    primary = "R2" if problem.startswith("regression") else "Accuracy"
    best_name = max(eval_results, key=lambda m: eval_results[m].get(primary, 0))
    return best_name
