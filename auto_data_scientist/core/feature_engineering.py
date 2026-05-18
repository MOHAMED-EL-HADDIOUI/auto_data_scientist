"""Feature engineering helpers: encoding, scaling, train‑test split."""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


def build_preprocess_pipeline(df: pd.DataFrame, target: str) -> Pipeline:
    """Create a Scikit‑learn ``Pipeline`` that handles categorical and numeric features.

    The pipeline returns a transformed ``numpy.ndarray`` ready for model fitting.
    """
    X = df.drop(columns=[target])
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()

    transformer = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), cat_cols),
        ]
    )
    return Pipeline(steps=[("preprocess", transformer)])


def prepare_data(df: pd.DataFrame, target: str, problem: str = None, test_size: float = 0.2, random_state: int = 42):
    """Split data, fit preprocessing pipeline, and return ready‑to‑fit arrays.
    Returns ``X_train``, ``X_test``, ``y_train``, ``y_test`` and the pipeline.
    """
    X = df.drop(columns=[target])
    y = df[target]
    
    if problem and "classification" in problem:
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), index=y.index, name=y.name)

    # Only stratify for classification tasks; continuous regression targets cannot be stratified
    do_stratify = problem and "classification" in problem and len(y.unique()) > 1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if do_stratify else None
    )
    pipeline = build_preprocess_pipeline(df, target)
    X_train_enc = pipeline.fit_transform(X_train)
    X_test_enc = pipeline.transform(X_test)
    return X_train_enc, X_test_enc, y_train, y_test, pipeline

