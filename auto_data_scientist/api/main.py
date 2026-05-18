"""FastAPI backend for Auto Data Scientist.

Provides asynchronous REST API endpoints for the ML pipeline,
enabling decoupled frontends and programmatic access.
"""

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
import pandas as pd
import numpy as np
import uuid
import io
import joblib
import logging
from typing import Dict, Any

from auto_data_scientist.core import (
    schema, cleaning, feature_engineering, problem_detector, trainer, evaluator
)
from auto_data_scientist.core.logger import setup_logging

logger = setup_logging(logging.INFO)

app = FastAPI(
    title="Auto Data Scientist API",
    description="Enterprise async backend for automated ML pipelines.",
    version="1.0.0",
)

# In-memory task store (swap with Redis + Celery for horizontal scaling)
TASKS: Dict[str, Any] = {}


def process_pipeline_task(task_id: str, df: pd.DataFrame, target: str):
    """Background worker that runs the full ML pipeline."""
    try:
        TASKS[task_id]["status"] = "processing"
        logger.info(f"[{task_id}] Pipeline started – {df.shape[0]} rows, target='{target}'")

        # 1. Problem Detection
        problem = problem_detector.detect_problem_type(df, target)
        TASKS[task_id]["problem_type"] = problem
        logger.info(f"[{task_id}] Detected problem: {problem}")

        # 2. Cleaning
        df_clean = cleaning.handle_missing(df)
        df_clean = cleaning.drop_duplicates(df_clean)
        df_clean = cleaning.cap_outliers(df_clean)

        # 3. Feature Engineering
        X_train, X_test, y_train, y_test, pipeline = feature_engineering.prepare_data(df_clean, target, problem)

        # 4. Training
        models, preds = trainer.train_models(X_train, y_train, X_test, problem)

        # 5. Evaluation (with cross-validation)
        eval_results = evaluator.evaluate_models(models, preds, X_test, y_test, problem, X_train, y_train)

        # 6. Best model selection & persistence
        best_name = evaluator.select_best_model(eval_results, problem)
        model_path = f"{task_id}_model.pkl"
        joblib.dump(models[best_name], model_path)

        # Prepare JSON-safe results
        clean_eval = {}
        for m, metrics in eval_results.items():
            clean_eval[m] = {k: float(v) if isinstance(v, (float, np.floating)) else v
                            for k, v in metrics.items() if not k.endswith("_plot")}

        TASKS[task_id]["status"] = "completed"
        TASKS[task_id]["best_model"] = best_name
        TASKS[task_id]["model_path"] = model_path
        TASKS[task_id]["results"] = clean_eval
        logger.info(f"[{task_id}] Pipeline completed – best model: {best_name}")

    except Exception as e:
        TASKS[task_id]["status"] = "failed"
        TASKS[task_id]["error"] = str(e)
        logger.error(f"[{task_id}] Pipeline failed: {e}", exc_info=True)


@app.get("/")
async def root():
    """Health check and API info."""
    return {
        "service": "Auto Data Scientist API",
        "version": "1.0.0",
        "status": "healthy",
        "endpoints": ["/api/v1/train", "/api/v1/status/{task_id}", "/api/v1/download/{task_id}"],
    }


@app.post("/api/v1/train")
async def train_pipeline(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    target: str = Form(...)
):
    """Upload a dataset and train models asynchronously."""
    contents = await file.read()

    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.BytesIO(contents))
        else:
            df = pd.read_excel(io.BytesIO(contents))
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Could not parse file: {e}"})

    if target not in df.columns:
        return JSONResponse(status_code=400, content={"error": f"Target column '{target}' not found in dataset columns: {list(df.columns)}"})

    task_id = str(uuid.uuid4())
    TASKS[task_id] = {"status": "queued", "rows": len(df), "columns": len(df.columns)}

    background_tasks.add_task(process_pipeline_task, task_id, df, target)
    logger.info(f"Task {task_id} queued for {file.filename} ({len(df)} rows)")

    return {"task_id": task_id, "message": "Pipeline execution started in the background."}


@app.get("/api/v1/status/{task_id}")
async def get_status(task_id: str):
    """Check the status of a background training task."""
    if task_id not in TASKS:
        return JSONResponse(status_code=404, content={"error": "Task not found"})
    return TASKS[task_id]


@app.get("/api/v1/download/{task_id}")
async def download_model(task_id: str):
    """Download the trained model binary for a completed task."""
    if task_id not in TASKS:
        return JSONResponse(status_code=404, content={"error": "Task not found"})
    task = TASKS[task_id]
    if task["status"] != "completed":
        return JSONResponse(status_code=400, content={"error": f"Task is not completed (status: {task['status']})"})
    return FileResponse(task["model_path"], filename="best_model.pkl", media_type="application/octet-stream")
