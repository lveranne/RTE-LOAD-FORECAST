import subprocess
import time
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from rte_load_forecast.dataset import compute_sha256
from rte_load_forecast.pipeline import REQUIRED_FEATURES, build_pipeline
from rte_load_forecast.training import (
    RAW_PATH,
    TARGET_COL,
    chronological_split,
    evaluate_predictions,
    prepare_features,
)

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "rte-load-forecast-tp03"
REGISTERED_MODEL_NAME = "rte-load-forecast"


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def run_mlflow_experiment(source_path: Path = RAW_PATH) -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    raw_df = pd.read_csv(source_path)
    df = prepare_features(raw_df)
    train_df, valid_df, test_df = chronological_split(df)

    X_train, y_train = train_df[REQUIRED_FEATURES], train_df[TARGET_COL]
    X_valid, y_valid = valid_df[REQUIRED_FEATURES], valid_df[TARGET_COL]
    hours_valid = valid_df["hour"].to_numpy()

    data_hash = compute_sha256(source_path)
    git_commit = get_git_commit()

    train_dataset = mlflow.data.from_pandas(
        train_df[REQUIRED_FEATURES + [TARGET_COL]],
        name="rte_train",
        targets=TARGET_COL,
    )
    valid_dataset = mlflow.data.from_pandas(
        valid_df[REQUIRED_FEATURES + [TARGET_COL]],
        name="rte_valid",
        targets=TARGET_COL,
    )

    candidates = [
        ("ridge-alpha10", Ridge(alpha=10.0), {"alpha": 10.0}),
        (
            "rf-depth12-n100",
            RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42),
            {"n_estimators": 100, "max_depth": 12, "random_state": 42},
        ),
        (
            "hist-gbr-iter200",
            HistGradientBoostingRegressor(max_iter=200, random_state=42),
            {"max_iter": 200, "random_state": 42},
        ),
    ]

    best_wape = float("inf")
    best_model_uri = None
    best_run_name = None
    best_run_id = None

    for run_name, regressor, params in candidates:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_input(train_dataset, context="training")
            mlflow.log_input(valid_dataset, context="validation")

            mlflow.log_params(
                {
                    "model_type": type(regressor).__name__,
                    "forecast_horizon": "t+24h",
                    "split_ratio": "60/20/20-chronological",
                    **params,
                }
            )
            mlflow.set_tags(
                {
                    "git_commit": git_commit,
                    "data_sha256": data_hash,
                }
            )

            pipe = build_pipeline(regressor)
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            fit_seconds = round(time.perf_counter() - t0, 4)

            preds = pipe.predict(X_valid)
            metrics = evaluate_predictions(y_valid, preds, hours_valid)
            metrics["fit_seconds"] = fit_seconds
            mlflow.log_metrics(metrics)

            provenance = {
                "run_name": run_name,
                "git_commit": git_commit,
                "data_sha256": data_hash,
                "features": REQUIRED_FEATURES,
                "target": TARGET_COL,
                "split_sizes": {
                    "train": len(train_df),
                    "validation": len(valid_df),
                    "test_reserved": len(test_df),
                },
            }
            mlflow.log_dict(provenance, "provenance.json")

            model_info = mlflow.sklearn.log_model(
                sk_model=pipe,
                name="load_pipeline",
                input_example=X_train.head(3),
                serialization_format="cloudpickle",
            )

            print(
                f"[{run_name}] run_id={run.info.run_id} | "
                f"val_wape={metrics['val_wape']:.4f} | "
                f"model_uri={model_info.model_uri}"
            )

            if metrics["val_wape"] < best_wape:
                best_wape = metrics["val_wape"]
                best_model_uri = model_info.model_uri
                best_run_name = run_name
                best_run_id = run.info.run_id

    # Register best model and assign alias 'candidate'
    version = mlflow.register_model(best_model_uri, REGISTERED_MODEL_NAME)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME, "candidate", version.version
    )
    print(
        f"\nRegistered '{best_run_name}' (run_id={best_run_id}) as "
        f"{REGISTERED_MODEL_NAME} v{version.version} with alias @candidate"
    )


if __name__ == "__main__":
    run_mlflow_experiment()
