import json
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rte_load_forecast.pipeline import REQUIRED_FEATURES

MODEL_DIR = Path(os.getenv("MODEL_DIR", "artifacts/serving"))
APP_VERSION = os.getenv("APP_VERSION", "v1")

app = FastAPI(title="RTE Load Forecast API", version=APP_VERSION)

_pipeline = None
_model_info = {}


def load_serving_bundle() -> tuple:
    global _pipeline, _model_info
    if _pipeline is None:
        pipeline_path = MODEL_DIR / "pipeline.joblib"
        info_path = MODEL_DIR / "model_info.json"
        if not pipeline_path.exists():
            raise RuntimeError(f"Model artifact not found at {pipeline_path}")
        _pipeline = joblib.load(pipeline_path)
        if info_path.exists():
            _model_info = json.loads(info_path.read_text(encoding="utf-8"))
    return _pipeline, _model_info


class LoadRequest(BaseModel):
    temperature_2m: float = Field(..., description="Temperature at 2m (°C)")
    wind_speed_100m: float = Field(..., description="Wind speed at 100m (km/h)")
    shortwave_radiation: float = Field(..., description="Solar radiation (W/m²)")
    cloud_cover: float = Field(..., ge=0.0, le=100.0, description="Cloud cover (%)")
    relative_humidity_2m: float = Field(
        ..., ge=0.0, le=100.0, description="Relative humidity (%)"
    )
    consommation_lag_24h: float = Field(..., gt=0.0, description="Load at t-24h (MW)")
    consommation_lag_168h: float = Field(..., gt=0.0, description="Load at t-168h (MW)")
    is_holiday: str = Field(..., description="'0' or '1'")
    day_of_week: str = Field(..., description="Day index '0' (Mon) to '6' (Sun)")


class LoadResponse(BaseModel):
    predicted_load_mw: float
    model_version: str
    app_version: str


@app.get("/health")
def health() -> dict:
    _, info = load_serving_bundle()
    return {
        "status": "ok",
        "model_version": info.get("selected_model", "unknown"),
        "app_version": APP_VERSION,
    }


@app.post("/predict", response_model=LoadResponse)
def predict(request: LoadRequest) -> LoadResponse:
    try:
        pipeline, info = load_serving_bundle()
        row = pd.DataFrame([request.model_dump()])[REQUIRED_FEATURES]
        pred = float(pipeline.predict(row)[0])
        return LoadResponse(
            predicted_load_mw=round(pred, 4),
            model_version=info.get("selected_model", "unknown"),
            app_version=APP_VERSION,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
