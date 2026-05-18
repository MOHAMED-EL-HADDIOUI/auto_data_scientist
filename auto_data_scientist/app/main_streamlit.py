"""Streamlit front‑end for Auto Data Scientist.

The UI orchestrates the core pipeline and displays results interactively.
Features: sidebar configuration, tabbed layout, session-state caching,
rich EDA visualizations, model comparison charts, and artifact export.
"""

import sys
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import logging
from pathlib import Path

# Ensure the repository root is on the Python path so the local package can be imported
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.append(str(repo_root))

from auto_data_scientist.core import (
    schema,
    eda,
    cleaning,
    feature_engineering,
    problem_detector,
    trainer,
    evaluator,
    exporter,
)
from auto_data_scientist.core.logger import setup_logging

logger = setup_logging(logging.INFO)

# ─── Page configuration ──────────────────────────────────────────────
st.set_page_config(page_title="Auto Data Scientist", page_icon="✨", layout="wide")


# ─── Custom CSS ───────────────────────────────────────────────────────
def apply_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        /* ── Gradient header text ── */
        h1, h2, h3 {
            background: linear-gradient(135deg, #6366f1, #a855f7, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
        }

        /* ── Modern gradient buttons ── */
        .stButton>button, .stDownloadButton>button {
            border-radius: 10px;
            border: none;
            background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            color: white;
            font-weight: 600;
            padding: 0.6rem 1.2rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
        }
        .stButton>button:hover, .stDownloadButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(99, 102, 241, 0.45);
            color: white;
        }

        /* ── Glassmorphism metric cards ── */
        div[data-testid="metric-container"] {
            background: rgba(255, 255, 255, 0.04);
            backdrop-filter: blur(12px);
            border-radius: 16px;
            padding: 1.2rem 1.5rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
            transition: transform 0.2s ease;
        }
        div[data-testid="metric-container"]:hover {
            transform: translateY(-3px);
        }

        /* ── Tab styling ── */
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.5rem;
            margin-bottom: 1.5rem;
            border-bottom: 2px solid rgba(255, 255, 255, 0.06);
            padding-bottom: 0;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
            font-size: 1rem;
            padding: 0.8rem 1.2rem;
            border-radius: 8px 8px 0 0;
        }

        /* ── Sidebar polish ── */
        section[data-testid="stSidebar"] {
            border-right: 1px solid rgba(255, 255, 255, 0.06);
        }

        /* ── Dataframe styling ── */
        .stDataFrame {
            border-radius: 12px;
            overflow: hidden;
        }

        /* ── Info/Success/Warning boxes ── */
        .stAlert {
            border-radius: 10px;
        }

        /* ── Divider ── */
        hr {
            border-color: rgba(255, 255, 255, 0.06);
        }
        </style>
    """, unsafe_allow_html=True)


# ─── Cached pipeline steps ────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(file_bytes, file_name):
    if file_name.endswith('.csv'):
        return pd.read_csv(file_bytes)
    return pd.read_excel(file_bytes)


@st.cache_data(show_spinner=False)
def run_cleaning(df):
    df_clean = cleaning.handle_missing(df)
    df_clean = cleaning.drop_duplicates(df_clean)
    df_clean = cleaning.cap_outliers(df_clean)
    return df_clean


@st.cache_data(show_spinner=False)
def run_preparation(_df_clean, target, problem):
    return feature_engineering.prepare_data(_df_clean, target, problem)


@st.cache_data(show_spinner=False)
def run_training(_X_train, _y_train, _X_test, problem):
    return trainer.train_models(_X_train, _y_train, _X_test, problem)


@st.cache_data(show_spinner=False)
def run_evaluation(_models, _preds, _X_test, _y_test, problem, _X_train, _y_train):
    return evaluator.evaluate_models(_models, _preds, _X_test, _y_test, problem, _X_train, _y_train)


# ─── Main Application ────────────────────────────────────────────────
def main() -> None:
    apply_custom_css()

    # ── Sidebar ──
    with st.sidebar:
        st.markdown("## ✨ Auto Data Scientist")
        st.caption("Enterprise AI-powered ML pipeline")
        st.divider()

        uploaded = st.file_uploader("📂 Upload Dataset", type=["csv", "xlsx"])

        if uploaded:
            st.divider()
            st.markdown("##### ⚙️ Pipeline Settings")

    # ── Empty state hero ──
    if uploaded is None:
        st.markdown("<br>" * 3, unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.markdown(
                "<h1 style='text-align:center; font-size:3.5rem;'>Unlock Your Data</h1>",
                unsafe_allow_html=True,
            )
            st.markdown(
                "<p style='text-align:center; font-size:1.15rem; color:#9ca3af; max-width:600px; margin:auto;'>"
                "Upload a CSV or Excel file in the sidebar to automatically clean, "
                "engineer features, train multiple ML models, and evaluate performance — all in seconds."
                "</p>",
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

            # Feature highlights
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("🔍", "Auto EDA")
            c2.metric("🧹", "Smart Clean")
            c3.metric("🤖", "3 Models")
            c4.metric("📊", "SHAP AI")
        return

    # ── Load data ──
    file_name = uploaded.name.lower()
    try:
        df = load_data(uploaded, file_name)
    except Exception as e:
        st.error(f"Failed to load file: {e}")
        return

    logger.info(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

    # ── Sidebar: target & problem detection ──
    with st.sidebar:
        target = st.selectbox("🎯 Target Column", options=df.columns, index=len(df.columns) - 1)
        problem = problem_detector.detect_problem_type(df, target)

        problem_label = problem.replace("_", " ").title()
        problem_emoji = {"Regression": "📉", "Binary Classification": "⚖️", "Multiclass Classification": "🏷️"}.get(problem_label, "🔬")
        st.success(f"{problem_emoji} **{problem_label}**")

        st.divider()

        # Dataset summary in sidebar
        st.markdown("##### 📋 Dataset Summary")
        st.markdown(f"- **Rows:** {df.shape[0]:,}")
        st.markdown(f"- **Columns:** {df.shape[1]}")
        st.markdown(f"- **Missing cells:** {df.isna().sum().sum():,}")
        st.markdown(f"- **Duplicates:** {df.duplicated().sum():,}")

    # ── Dashboard header ──
    st.title("✨ Project Dashboard")

    # ── Quick-stats row ──
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Rows", f"{df.shape[0]:,}")
    s2.metric("Features", f"{df.shape[1] - 1}")
    s3.metric("Missing %", f"{(df.isna().sum().sum() / df.size * 100):.1f}%")
    s4.metric("Problem", problem_label)

    # ── Tabs ──
    tab_data, tab_eda, tab_model, tab_export = st.tabs([
        "📊 Data Preview",
        "📈 Analytics",
        "🧠 AI Models",
        "📥 Export Center",
    ])

    try:
        # ─────────── DATA PREVIEW ───────────
        with tab_data:
            st.markdown("### Dataset Preview")
            st.dataframe(df.head(20), use_container_width=True)

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("### Schema Inference")
                inferred = schema.infer_schema(df)
                schema_df = pd.DataFrame([
                    {"Column": k, "Type": v} for k, v in inferred.items()
                ])
                st.dataframe(schema_df, use_container_width=True, hide_index=True)

            with col_b:
                st.markdown("### Descriptive Statistics")
                st.dataframe(df.describe().T.round(3), use_container_width=True)

        # ─────────── ANALYTICS ───────────
        with tab_eda:
            st.markdown("### Exploratory Data Analysis")

            eda_col1, eda_col2 = st.columns(2)

            with eda_col1:
                st.markdown("#### Target Distribution")
                target_path = Path("temp_target_dist.png")
                eda.target_distribution(df, target, output_path=target_path)
                if target_path.exists():
                    st.image(str(target_path), use_column_width=True)

            with eda_col2:
                st.markdown("#### Missing Values")
                miss_path = Path("temp_missing.png")
                result = eda.missing_value_chart(df, output_path=miss_path)
                if result and miss_path.exists():
                    st.image(str(miss_path), use_column_width=True)
                else:
                    st.success("✅ No missing values found in the dataset!")

            st.divider()

            st.markdown("#### Feature Distributions")
            dist_path = Path("temp_distributions.png")
            eda.distribution_plots(df, output_path=dist_path)
            if dist_path.exists():
                st.image(str(dist_path), use_column_width=True)

            st.divider()

            st.markdown("#### Correlation Matrix")
            try:
                corr_path = Path("temp_corr.png")
                eda.correlation_heatmap(df, output_path=corr_path)
                st.image(str(corr_path), use_column_width=True)
            except ValueError as e:
                st.warning(f"Skipped correlation matrix: {e}")

        # ─────────── AI MODELS ───────────
        with tab_model:
            with st.status("⚙️ Running AI Pipeline...", expanded=True) as status:
                st.write("🧹 Cleaning data...")
                df_clean = run_cleaning(df)

                st.write("🔧 Engineering features...")
                X_train, X_test, y_train, y_test, pipeline = run_preparation(df_clean, target, problem)

                st.write("🤖 Training models (RF, XGBoost, LightGBM)...")
                models, preds = run_training(X_train, y_train, X_test, problem)

                st.write("📊 Evaluating performance & cross-validation...")
                eval_results = run_evaluation(models, preds, X_test, y_test, problem, X_train, y_train)

                status.update(label="✅ Pipeline Complete!", state="complete", expanded=False)

            # Best model selection
            best_name = evaluator.select_best_model(eval_results, problem)

            st.markdown("### 🏆 Model Comparison")
            comp_path = evaluator.generate_comparison_chart(eval_results, problem)
            st.image(comp_path, use_column_width=True)

            st.divider()

            st.markdown("### Performance Metrics")
            for model_name, metrics in eval_results.items():
                is_best = model_name == best_name
                label = f"#### {'🏆 ' if is_best else ''}{model_name.upper()} {'  *(Best Model)*' if is_best else ''}"
                st.markdown(label)

                # Filter to numeric-only metrics for display
                display_metrics = {k: v for k, v in metrics.items() if not k.endswith("_plot")}
                cols = st.columns(len(display_metrics))
                for i, (m_name, m_val) in enumerate(display_metrics.items()):
                    cols[i].metric(
                        label=m_name.replace("_", " ").title(),
                        value=f"{m_val:.4f}" if isinstance(m_val, float) else str(m_val),
                    )
                st.divider()

            # Feature importance & SHAP
            st.markdown("### Feature Importance & Explainability")
            fi_cols = st.columns(len(eval_results))
            for i, (name, metrics) in enumerate(eval_results.items()):
                with fi_cols[i]:
                    st.markdown(f"**{name.upper()}**")
                    if "feature_importance_plot" in metrics:
                        st.image(metrics["feature_importance_plot"], use_column_width=True)
                    elif "shap_plot" in metrics:
                        st.image(metrics["shap_plot"], use_column_width=True)
                    else:
                        st.caption("No feature importance available.")

        # ─────────── EXPORT CENTER ───────────
        with tab_export:
            st.markdown("### Download Production Artifacts")
            st.markdown("Take your fully trained pipeline to production.")

            best_model = models[best_name]
            joblib.dump(best_model, "best_model.pkl")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("#### 📓 Jupyter Notebook")
                st.caption("Full pipeline as a ready-to-run notebook with documentation.")
                load_code = f'df = pd.read_csv("{file_name}")' if file_name.endswith('.csv') else f'df = pd.read_excel("{file_name}")'

                pipeline_code = f'''import pandas as pd
from auto_data_scientist.core import cleaning, feature_engineering, trainer, evaluator

# 1. Load data
{load_code}

# 2. Clean data
df_clean = cleaning.handle_missing(df)
df_clean = cleaning.drop_duplicates(df_clean)
df_clean = cleaning.cap_outliers(df_clean)

# 3. Prepare data
X_train, X_test, y_train, y_test, pipeline = feature_engineering.prepare_data(df_clean, target="{target}", problem="{problem}")

# 4. Train models
models_trained, preds_trained = trainer.train_models(X_train, y_train, X_test, problem="{problem}")

# 5. Evaluate models
eval_results = evaluator.evaluate_models(models_trained, preds_trained, X_test, y_test, problem="{problem}")
print(eval_results)
'''
                exporter.notebook_from_pipeline(
                    pipeline_code,
                    output_path="auto_ds.ipynb",
                    target=target,
                    problem=problem,
                    eval_results=eval_results,
                    best_model=best_name,
                )
                with open("auto_ds.ipynb", "rb") as f:
                    st.download_button("📥 Download Notebook", data=f, file_name="auto_ds.ipynb", mime="application/x-ipynb+json")

            with col2:
                st.markdown(f"#### 🧠 Best Model ({best_name.upper()})")
                st.caption("Serialized scikit-learn / XGBoost / LightGBM model binary.")
                with open("best_model.pkl", "rb") as f:
                    st.download_button("🧠 Download Model (.pkl)", data=f, file_name="best_model.pkl", mime="application/octet-stream")

            with col3:
                st.markdown("#### 📊 Cleaned Dataset")
                st.caption("Download the cleaned and preprocessed dataset.")
                csv_data = df_clean.to_csv(index=False).encode("utf-8")
                st.download_button("📄 Download CSV", data=csv_data, file_name="cleaned_data.csv", mime="text/csv")

    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        st.error(f"An error occurred in the pipeline: {str(e)}")


if __name__ == "__main__":
    main()
