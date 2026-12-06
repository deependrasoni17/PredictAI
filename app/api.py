
import json
import logging

from contextlib import asynccontextmanager
from typing import Any
from threading import Lock

import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.inference.predictor import PredictAIPredictor


logger = logging.getLogger(__name__)

MAX_ROWS = 20000


# ==========================================
# 1. Application lifecycle
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading PredictAI model artifacts...")

    app.state.predictor = PredictAIPredictor()

    app.state.inference_lock = Lock()

    print("PredictAI models loaded successfully.")

    yield

    del app.state.predictor


# ==========================================
# 2. API configuration
# ==========================================

app = FastAPI(
    title="PredictAI API",

    description=(
        "Explainable Predictive Maintenance and "
        "Remaining Useful Life Estimation using "
        "NASA C-MAPSS FD001. "
        "Research and portfolio demonstration only."
    ),

    version="1.0.0",

    lifespan=lifespan,

    contact={
        "name": "Deependra Soni"
    }
)


# ==========================================
# 3. Request schema
# ==========================================

class PredictionRequest(BaseModel):

    observations: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=MAX_ROWS,
        description=(
            "Sensor observations with engine_id, cycle "
            "and all required input features."
        )
    )

    latest_only: bool = Field(
        default=True,
        description=(
            "Return only the latest prediction "
            "for each engine."
        )
    )


# ==========================================
# 4. Root endpoint
# ==========================================

@app.get("/", tags=["General"])
def root():

    return {
        "project": "PredictAI",
        "version": "1.0.0",

        "description":
            "Explainable Predictive Maintenance",

        "dataset": "NASA C-MAPSS FD001",

        "developer": "Deependra Soni",

        "documentation": "/docs",

        "health": "/health",

        "prediction_endpoint": "/predict",

        "usage":
            "Research and portfolio demonstration only"
    }


# ==========================================
# 5. Health endpoint
# ==========================================

@app.get("/health", tags=["General"])
def health(request: Request):

    predictor = request.app.state.predictor

    return {
        "status": "healthy",

        "model_loaded": True,

        "model": "PredictAI-Net A6 Ensemble",

        "ensemble_members":
            len(predictor.models),

        "sequence_length":
            predictor.seq_len,

        "input_features":
            len(predictor.features),

        "device": "CPU"
    }


# ==========================================
# 6. Input schema endpoint
# ==========================================

@app.get("/schema", tags=["General"])
def input_schema(request: Request):

    predictor = request.app.state.predictor

    return {
        "required_columns":
            predictor.required_columns,

        "sequence_length":
            predictor.seq_len,

        "max_observations": MAX_ROWS,

        "failure_horizon": 20,

        "supported_interval_levels":
            [80, 90, 95],

        "input_requirements": [
            "Each engine must start at cycle 1",
            "Operating cycles must be consecutive",
            "All input values must be numeric and finite",
            "Duplicate engine-cycle observations are not allowed",
            "Ground-truth RUL is not required"
        ]
    }


# ==========================================
# 7. Prediction endpoint
# ==========================================

@app.post("/predict", tags=["Prediction"])
def predict(
    payload: PredictionRequest,
    request: Request
):

    predictor = request.app.state.predictor

    try:

        data = pd.DataFrame(
            payload.observations
        )

        # Shared CPU inference resource
        with request.app.state.inference_lock:

            predictions = predictor.predict(data)

        engine_count = int(
            predictions["engine_id"].nunique()
        )

        if payload.latest_only:

            predictions = (
                predictions.groupby(
                    "engine_id",
                    sort=True
                )
                .tail(1)
                .reset_index(drop=True)
            )

        # Convert NaN values to JSON null
        records = json.loads(
            predictions.to_json(
                orient="records",
                double_precision=15
            )
        )

        return {
            "status": "success",

            "model":
                "PredictAI-Net A6 Ensemble",

            "input_observations":
                len(data),

            "engines": engine_count,

            "returned_predictions":
                len(records),

            "latest_only":
                payload.latest_only,

            "failure_horizon": 20,

            "maintenance_policy":
                "Hybrid_Uncertainty_K3",

            "predictions": records,

            "limitations": [
                "Models trained on simulated FD001 data",
                "Early-life RUL may be underestimated",
                "Prediction intervals are empirical",
                "Anomaly scores are not probabilities",
                "Maintenance recommendations are hypothetical"
            ]
        }

    except (
        ValueError,
        TypeError,
        OverflowError
    ) as error:

        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error"
        ) from error
