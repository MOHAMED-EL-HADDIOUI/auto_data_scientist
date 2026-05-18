"""Comprehensive test suite for Auto Data Scientist core modules."""

import pandas as pd
import numpy as np
import pytest
from pathlib import Path

from auto_data_scientist.core import problem_detector, cleaning, feature_engineering, eda, evaluator, schema, trainer


# ═══════════════════════════════════════════════════════════════════════
# Schema Inference
# ═══════════════════════════════════════════════════════════════════════

class TestSchemaInference:
    def test_numeric_columns(self):
        df = pd.DataFrame({"age": [25, 30, 35], "salary": [50000, 60000, 70000]})
        result = schema.infer_schema(df)
        assert result["age"] == "numeric"
        assert result["salary"] == "numeric"

    def test_categorical_columns(self):
        df = pd.DataFrame({"name": ["Alice", "Bob", "Charlie"], "city": ["NY", "LA", "SF"]})
        result = schema.infer_schema(df)
        assert result["name"] == "categorical"
        assert result["city"] == "categorical"

    def test_mixed_columns(self):
        df = pd.DataFrame({"age": [25, 30, 35], "name": ["A", "B", "C"]})
        result = schema.infer_schema(df)
        assert result["age"] == "numeric"
        assert result["name"] == "categorical"


# ═══════════════════════════════════════════════════════════════════════
# Problem Detection
# ═══════════════════════════════════════════════════════════════════════

class TestProblemDetector:
    def test_binary_classification(self):
        df = pd.DataFrame({"target": ["Yes", "No", "Yes", "No"]})
        assert problem_detector.detect_problem_type(df, "target") == "binary_classification"

    def test_binary_numeric(self):
        df = pd.DataFrame({"target": [0, 1, 1, 0, 1]})
        assert problem_detector.detect_problem_type(df, "target") == "binary_classification"

    def test_multiclass_string(self):
        df = pd.DataFrame({"target": ["A", "B", "C", "A", "B"]})
        assert problem_detector.detect_problem_type(df, "target") == "multiclass_classification"

    def test_regression(self):
        df = pd.DataFrame({"target": [1.5, 2.3, 4.1, 3.2, 5.0]})
        assert problem_detector.detect_problem_type(df, "target") == "regression"

    def test_multiclass_integers(self):
        df = pd.DataFrame({"target": [1, 2, 3, 1, 2, 3]})
        assert problem_detector.detect_problem_type(df, "target") == "multiclass_classification"


# ═══════════════════════════════════════════════════════════════════════
# Data Cleaning
# ═══════════════════════════════════════════════════════════════════════

class TestCleaning:
    def test_missing_imputation_numeric(self):
        df = pd.DataFrame({"A": [1.0, np.nan, 3.0], "B": ["X", "Y", np.nan]})
        df_clean = cleaning.handle_missing(df)
        assert df_clean["A"].isna().sum() == 0
        assert df_clean["B"].isna().sum() == 0
        # Median of [1.0, 3.0] is 2.0
        assert df_clean["A"].iloc[1] == 2.0

    def test_drop_duplicates(self):
        df = pd.DataFrame({"A": [1, 1, 2], "B": ["x", "x", "y"]})
        result = cleaning.drop_duplicates(df)
        assert len(result) == 2

    def test_cap_outliers(self):
        df = pd.DataFrame({"A": [10, 12, 11, 9, 10, 1000]})
        df_clean = cleaning.cap_outliers(df, z_thresh=1.5)
        assert df_clean["A"].max() < 1000

    def test_cap_outliers_zero_std(self):
        """Columns with zero variance should not cause errors."""
        df = pd.DataFrame({"A": [5, 5, 5, 5]})
        df_clean = cleaning.cap_outliers(df)
        assert (df_clean["A"] == 5).all()

    def test_no_missing_values(self):
        """If no values are missing, the dataframe should pass through unchanged."""
        df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})
        df_clean = cleaning.handle_missing(df)
        pd.testing.assert_frame_equal(df, df_clean)


# ═══════════════════════════════════════════════════════════════════════
# Feature Engineering
# ═══════════════════════════════════════════════════════════════════════

class TestFeatureEngineering:
    def test_classification_label_encoding(self):
        df = pd.DataFrame({"f1": [1, 2, 3, 4], "target": ["Yes", "No", "Yes", "No"]})
        X_train, X_test, y_train, y_test, pipe = feature_engineering.prepare_data(
            df, target="target", problem="binary_classification", test_size=0.5, random_state=42
        )
        assert pd.api.types.is_numeric_dtype(y_train)
        assert pd.api.types.is_numeric_dtype(y_test)

    def test_regression_no_encoding(self):
        np.random.seed(42)
        df = pd.DataFrame({"f1": np.random.randn(50), "target": np.random.randn(50)})
        X_train, X_test, y_train, y_test, pipe = feature_engineering.prepare_data(
            df, target="target", problem="regression", test_size=0.3, random_state=42
        )
        assert pd.api.types.is_numeric_dtype(y_train)

    def test_output_shapes(self):
        df = pd.DataFrame({"f1": range(20), "f2": range(20), "target": [0, 1] * 10})
        X_train, X_test, y_train, y_test, pipe = feature_engineering.prepare_data(
            df, target="target", problem="binary_classification"
        )
        assert X_train.shape[0] == len(y_train)
        assert X_test.shape[0] == len(y_test)
        assert X_train.shape[0] + X_test.shape[0] == 20


# ═══════════════════════════════════════════════════════════════════════
# EDA
# ═══════════════════════════════════════════════════════════════════════

class TestEDA:
    def test_basic_profile(self):
        df = pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})
        profile = eda.basic_profile(df)
        assert len(profile) == 2
        assert "column" in profile.columns

    def test_correlation_heatmap(self, tmp_path):
        df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
        out = tmp_path / "corr.png"
        result = eda.correlation_heatmap(df, output_path=out)
        assert Path(result).exists()

    def test_no_numeric_raises(self):
        df = pd.DataFrame({"A": ["x", "y", "z"]})
        with pytest.raises(ValueError):
            eda.correlation_heatmap(df)

    def test_missing_value_chart_no_missing(self):
        df = pd.DataFrame({"A": [1, 2, 3]})
        result = eda.missing_value_chart(df)
        assert result is None

    def test_distribution_plots(self, tmp_path):
        df = pd.DataFrame({"A": np.random.randn(100), "B": np.random.randn(100)})
        out = tmp_path / "dist.png"
        result = eda.distribution_plots(df, output_path=out)
        assert Path(result).exists()


# ═══════════════════════════════════════════════════════════════════════
# Trainer & Evaluator (Integration)
# ═══════════════════════════════════════════════════════════════════════

class TestTrainerEvaluator:
    @pytest.fixture
    def classification_data(self):
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        return X[:80], X[80:], y[:80], y[80:]

    @pytest.fixture
    def regression_data(self):
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + X[:, 1] + np.random.randn(100) * 0.1
        return X[:80], X[80:], y[:80], y[80:]

    def test_classification_training(self, classification_data):
        X_train, X_test, y_train, y_test = classification_data
        models, preds = trainer.train_models(X_train, y_train, X_test, "binary_classification")
        assert "rf" in models
        assert "rf" in preds
        assert len(preds["rf"]) == 20

    def test_regression_training(self, regression_data):
        X_train, X_test, y_train, y_test = regression_data
        models, preds = trainer.train_models(X_train, y_train, X_test, "regression")
        assert "rf" in models

    def test_evaluation_classification(self, classification_data):
        X_train, X_test, y_train, y_test = classification_data
        models, preds = trainer.train_models(X_train, y_train, X_test, "binary_classification")
        results = evaluator.evaluate_models(models, preds, X_test, y_test, "binary_classification")
        assert "rf" in results
        assert "Accuracy" in results["rf"]
        assert "F1" in results["rf"]
        assert "Precision" in results["rf"]

    def test_evaluation_regression(self, regression_data):
        X_train, X_test, y_train, y_test = regression_data
        models, preds = trainer.train_models(X_train, y_train, X_test, "regression")
        results = evaluator.evaluate_models(models, preds, X_test, y_test, "regression")
        assert "rf" in results
        assert "R2" in results["rf"]
        assert "MAE" in results["rf"]
        assert "RMSE" in results["rf"]

    def test_best_model_selection(self, classification_data):
        X_train, X_test, y_train, y_test = classification_data
        models, preds = trainer.train_models(X_train, y_train, X_test, "binary_classification")
        results = evaluator.evaluate_models(models, preds, X_test, y_test, "binary_classification")
        best = evaluator.select_best_model(results, "binary_classification")
        assert best in results

    def test_comparison_chart(self, classification_data, tmp_path):
        X_train, X_test, y_train, y_test = classification_data
        models, preds = trainer.train_models(X_train, y_train, X_test, "binary_classification")
        results = evaluator.evaluate_models(models, preds, X_test, y_test, "binary_classification")
        out = str(tmp_path / "comp.png")
        path = evaluator.generate_comparison_chart(results, "binary_classification", output_path=out)
        assert Path(path).exists()
