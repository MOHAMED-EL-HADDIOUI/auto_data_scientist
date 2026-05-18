"""Model training utilities for classification and regression.

Provides a simple wrapper that fits several popular tree‑based models
and returns them together with predictions on a hold‑out set.
"""

from typing import Tuple, Dict, Any
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
# Optional heavy dependencies – import lazily and fall back if unavailable
try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None
try:
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None
from sklearn.model_selection import train_test_split


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    problem: str,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Fit a collection of models and return them with test predictions.

    Parameters
    ----------
    X_train, y_train: training arrays
    X_test: hold‑out features
    problem: one of ``regression`` or ``classification`` (binary/multi)
    """
    models: Dict[str, Any] = {}
    preds: Dict[str, np.ndarray] = {}

    if problem.startswith("regression"):
        models["rf"] = RandomForestRegressor(n_estimators=200, random_state=42)
        if xgb:
            models["xgb"] = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=200, random_state=42)
        if lgb:
            models["lgb"] = lgb.LGBMRegressor(n_estimators=200, random_state=42)
    else:
        models["rf"] = RandomForestClassifier(n_estimators=200, random_state=42)
        if xgb:
            models["xgb"] = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", n_estimators=200, random_state=42)
        if lgb:
            models["lgb"] = lgb.LGBMClassifier(n_estimators=200, random_state=42)

    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        preds[name] = mdl.predict(X_test)

    return models, preds
