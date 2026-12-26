import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from rte_load_forecast.dataset import compute_sha256
from rte_load_forecast.metrics import (
    asymmetric_imbalance_cost,
    peak_hour_mae,
    wape,
)
from rte_load_forecast.pipeline import REQUIRED_FEATURES, build_pipeline

RAW_PATH = Path("data/raw/eco2mix_meteo_snapshot.csv")
REPORT_PATH = Path("reports/tp02_comparison.json")
MODEL_DIR = Path("artifacts/serving")
TARGET_COL = "consommation"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date_heure"] = pd.to_datetime(df["date_heure"], utc=True).dt.tz_convert(
        "Europe/Paris"
    )
    df = df.sort_values("date_heure").reset_index(drop=True)
    df["consommation_lag_24h"] = df[TARGET_COL].shift(24)
    df["consommation_lag_168h"] = df[TARGET_COL].shift(168)
    df["hour"] = df["date_heure"].dt.hour
    df["is_holiday"] = df["is_holiday"].astype(str)
    df["day_of_week"] = df["day_of_week"].astype(str)
    return df.dropna(
        subset=[TARGET_COL, "consommation_lag_24h", "consommation_lag_168h"]
    )


def chronological_split(df: pd.DataFrame):
    n = len(df)
    train_end = int(n * 0.6)
    valid_end = int(n * 0.8)
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:valid_end].copy(),
        df.iloc[valid_end:].copy(),
    )


def evaluate_predictions(y_true, y_pred, hours) -> dict:
    return {
        "val_wape": wape(y_true, y_pred),
        "val_peak_hour_mae_mw": peak_hour_mae(y_true, y_pred, hours),
        "val_imbalance_cost_eur": asymmetric_imbalance_cost(y_true, y_pred),
    }


def run_training(source_path: Path = RAW_PATH) -> dict:
    raw_df = pd.read_csv(source_path)
    df = prepare_features(raw_df)
    train_df, valid_df, test_df = chronological_split(df)

    X_train, y_train = train_df[REQUIRED_FEATURES], train_df[TARGET_COL]
    X_valid, y_valid = valid_df[REQUIRED_FEATURES], valid_df[TARGET_COL]
    hours_valid = valid_df["hour"].to_numpy()

    results = []

    # Baseline 1: Naive seasonal lag (t - 168h)
    results.append(
        {
            "model": "baseline_lag_168h",
            "fit_seconds": 0.0,
            **evaluate_predictions(
                y_valid, valid_df["consommation_lag_168h"], hours_valid
            ),
        }
    )

    # Baseline 2: Official RTE day-ahead forecast (prevision_j1)
    if valid_df["prevision_j1"].notna().all():
        results.append(
            {
                "model": "baseline_rte_prevision_j1",
                "fit_seconds": 0.0,
                **evaluate_predictions(y_valid, valid_df["prevision_j1"], hours_valid),
            }
        )

    # Candidate regressors
    candidates = {
        "ridge_alpha10": Ridge(alpha=10.0),
        "random_forest_depth12": RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=42
        ),
        "hist_gbr_iter200": HistGradientBoostingRegressor(
            max_iter=200, random_state=42
        ),
    }

    fitted_models = {}
    for name, regressor in candidates.items():
        pipe = build_pipeline(regressor)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_seconds = round(time.perf_counter() - t0, 4)

        preds = pipe.predict(X_valid)
        metrics = evaluate_predictions(y_valid, preds, hours_valid)
        results.append({"model": name, "fit_seconds": fit_seconds, **metrics})
        fitted_models[name] = pipe

    # Select best learned model by primary metric: val_wape (lower is better)
    learned_results = [r for r in results if r["model"] in fitted_models]
    best_entry = min(learned_results, key=lambda r: r["val_wape"])
    best_name = best_entry["model"]
    best_pipeline = fitted_models[best_name]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = MODEL_DIR / "pipeline.joblib"
    joblib.dump(best_pipeline, artifact_path)

    metadata = {
        "selected_model": best_name,
        "selection_metric": "val_wape",
        "selected_metrics": best_entry,
        "features": REQUIRED_FEATURES,
        "target": TARGET_COL,
        "source_sha256": compute_sha256(source_path),
        "split_sizes": {
            "train": len(train_df),
            "validation": len(valid_df),
            "test_reserved": len(test_df),
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (MODEL_DIR / "model_info.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"results": results, "selected": metadata}, indent=2),
        encoding="utf-8",
    )

    print("=== TP02 Validation Comparison (sorted by WAPE) ===")
    for row in sorted(results, key=lambda r: r["val_wape"]):
        print(
            f"{row['model']:26s} | WAPE={row['val_wape']:.4f} | "
            f"PeakMAE={row['val_peak_hour_mae_mw']:.1f} MW | "
            f"Cost={row['val_imbalance_cost_eur']:.1f} EUR/h"
        )
    print(f"\nSaved best pipeline ({best_name}) to {artifact_path}")
    return metadata


if __name__ == "__main__":
    run_training()
