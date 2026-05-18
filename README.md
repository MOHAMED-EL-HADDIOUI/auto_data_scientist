# Auto Data Scientist

An end‑to‑end **no‑code** AI platform that ingests a dataset and automatically:

1. Discovers schema & business context
2. Performs exploratory data analysis (correlations, distributions, missing values, target balance)
3. Cleans missing values, outliers and duplicates
4. Engineers features (encoding, scaling)
5. Detects the ML problem type (regression, binary/multiclass classification)
6. Trains several tree‑based models (RandomForest, XGBoost, LightGBM)
7. Evaluates with 5‑fold cross‑validation, comprehensive metrics, and SHAP explainability
8. Selects the best‑performing model automatically
9. Generates a rich, documented Jupyter notebook
10. Shows interactive charts via a modern Streamlit dashboard
11. Provides a production‑ready FastAPI backend for async inference

## Folder layout

```
auto_data_scientist/
├── auto_data_scientist/
│   ├── api/                  # FastAPI backend (async training + status polling)
│   │   ├── __init__.py
│   │   └── main.py           # REST API endpoints
│   ├── app/                  # Streamlit UI
│   │   ├── __init__.py
│   │   └── main_streamlit.py # Dashboard with tabs, caching, rich EDA
│   └── core/                 # Engine modules
│       ├── cleaning.py       # Missing values, duplicates, outlier capping
│       ├── data_loader.py    # CSV, Excel, SQL ingestion
│       ├── eda.py            # Correlation, distributions, missing charts, target viz
│       ├── evaluator.py      # Metrics, cross-validation, SHAP, feature importance, comparison
│       ├── exporter.py       # Rich multi-cell notebook generation
│       ├── feature_engineering.py  # ColumnTransformer, scaling, encoding, label encoding
│       ├── logger.py         # Centralized structured logging
│       ├── problem_detector.py     # Auto ML task detection
│       ├── schema.py         # Schema inference & target suggestion
│       └── trainer.py        # Multi-model tree-based training
├── tests/
│   └── test_core.py          # Comprehensive pytest suite
├── Dockerfile                # Production container
├── requirements.txt
└── README.md
```

## Quick start

```bash
pip install -r requirements.txt

# Streamlit UI
streamlit run auto_data_scientist/app/main_streamlit.py

# FastAPI backend
uvicorn auto_data_scientist.api.main:app --reload
```

Upload a CSV/Excel file, pick the target column and let the system do the rest.

## Running tests

```bash
pytest tests/ -v
```

## Docker

```bash
docker build -t auto-ds .
docker run -p 8000:8000 auto-ds

# Or run the Streamlit UI
docker run -p 8501:8501 auto-ds streamlit run auto_data_scientist/app/main_streamlit.py --server.port=8501 --server.address=0.0.0.0
```

## API Usage

```bash
# Submit a training task
curl -X POST "http://localhost:8000/api/v1/train" \
  -F "file=@my_dataset.csv" \
  -F "target=price"

# Check status
curl "http://localhost:8000/api/v1/status/{task_id}"

# Download trained model
curl -O "http://localhost:8000/api/v1/download/{task_id}"
```

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Streamlit   │────▶│  Core Engine  │◀────│   FastAPI    │
│  Dashboard   │     │  (ML Pipeline)│     │   Backend    │
└──────────────┘     └──────────────┘     └──────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
         RandomForest   XGBoost    LightGBM
```

## Future improvements

- Add LLM‑driven natural‑language explanations.
- Support time‑series specific models (Prophet, ARIMA).
- Recommendation engines (Matrix Factorization, LightFM).
- Hyper‑parameter optimisation (Optuna, Ray Tune).
- Real-time inference API with model versioning.
