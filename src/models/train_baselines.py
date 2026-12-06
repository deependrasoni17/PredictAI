
import json
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import regression_metrics


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"
MODEL_DIR = PROJECT_ROOT / "models" / "baselines"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

SUBSET = "FD001"
RANDOM_STATE = 42
TARGET = "RUL"


def load_data():

    train = pd.read_csv(
        DATA_DIR / f"{SUBSET}_train_features.csv"
    )

    val = pd.read_csv(
        DATA_DIR / f"{SUBSET}_val_features.csv"
    )

    with open(
        CONFIG_DIR / f"{SUBSET}_features.json"
    ) as f:
        config = json.load(f)

    return train, val, config


def get_models():

    return {

        "DummyRegressor": DummyRegressor(
            strategy="median"
        ),

        "LinearRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),

        "RidgeRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0))
        ]),

        "RandomForest": RandomForestRegressor(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=3,
            max_features=0.5,
            random_state=RANDOM_STATE,
            n_jobs=2
        )
    }


def validation_endpoints(val):
    """
    Simulate incomplete engine trajectories
    using a reproducible cutoff per engine.
    """

    rng = np.random.default_rng(RANDOM_STATE)

    indices = []

    for _, engine in val.groupby("engine_id"):

        engine = engine.sort_values("cycle")

        fraction = rng.uniform(0.4, 0.9)

        position = int(
            fraction * (len(engine) - 1)
        )

        indices.append(engine.index[position])

    return indices


def main():

    train, val, config = load_data()

    experiments = {
        "E1_original": config["base_features"],
        "E2_engineered": config["all_features"]
    }

    y_train = train[TARGET]
    y_val = val[TARGET]

    endpoint_indices = validation_endpoints(val)

    results = []
    predictions = []

    print("\n========== BASELINE TRAINING ==========")

    print("Training observations:", len(train))
    print("Validation observations:", len(val))
    print("Validation endpoints:", len(endpoint_indices))
    print("Target:", TARGET)

    for experiment, features in experiments.items():

        print(f"\n========== {experiment} ==========")
        print("Number of features:", len(features))

        X_train = train[features]
        X_val = val[features]

        for model_name, model in get_models().items():

            print(f"\nTraining {model_name}...", flush=True)

            start_time = time.perf_counter()

            # Train model
            model.fit(X_train, y_train)

            training_time = (
                time.perf_counter() - start_time
            )

            # Validation predictions
            start_time = time.perf_counter()

            y_pred = model.predict(X_val)

            # RUL cannot be negative
            y_pred = np.maximum(y_pred, 0)

            inference_time = (
                time.perf_counter() - start_time
            )

            # Evaluate all validation observations
            metrics = regression_metrics(
                y_val,
                y_pred
            )

            pred_series = pd.Series(
                y_pred,
                index=val.index
            )

            # Evaluate simulated test-like endpoints
            endpoint_metrics = regression_metrics(
                y_val.loc[endpoint_indices],
                pred_series.loc[endpoint_indices]
            )

            result = {
                "Experiment": experiment,
                "Model": model_name,
                "Features": len(features),

                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],

                "Endpoint_MAE": endpoint_metrics["MAE"],
                "Endpoint_RMSE": endpoint_metrics["RMSE"],
                "NASA_Score": endpoint_metrics["NASA_Score"],

                "Training_Time": training_time,
                "Inference_Time": inference_time
            }

            results.append(result)

            # Save model and required feature names
            model_path = (
                MODEL_DIR /
                f"{SUBSET}_{experiment}_{model_name}.joblib"
            )

            joblib.dump({
                "model": model,
                "features": features,
                "target": TARGET,
                "subset": SUBSET
            }, model_path)

            # Save validation predictions
            prediction_df = val[
                ["engine_id", "cycle", TARGET]
            ].copy()

            prediction_df["Predicted_RUL"] = y_pred

            prediction_df["Experiment"] = experiment
            prediction_df["Model"] = model_name

            prediction_df["Is_Endpoint"] = (
                prediction_df.index.isin(endpoint_indices)
            )

            predictions.append(prediction_df)

            print(f"MAE: {metrics['MAE']:.4f}")
            print(f"RMSE: {metrics['RMSE']:.4f}")
            print(f"R2: {metrics['R2']:.4f}")

            print(
                f"Endpoint RMSE: "
                f"{endpoint_metrics['RMSE']:.4f}"
            )

            print(
                f"NASA Score: "
                f"{endpoint_metrics['NASA_Score']:.4f}"
            )

            print(
                f"Training time: {training_time:.2f} seconds"
            )

    # Save all experimental results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Endpoint_RMSE"
    ).reset_index(drop=True)

    results_df.to_csv(
        METRICS_DIR / f"{SUBSET}_baseline_results.csv",
        index=False
    )

    predictions_df = pd.concat(
        predictions,
        ignore_index=True
    )

    predictions_df.to_csv(
        METRICS_DIR / f"{SUBSET}_baseline_predictions.csv",
        index=False
    )

    print("\n========== FINAL MODEL COMPARISON ==========")

    print(results_df.round(4).to_string(index=False))

    print("\n========== BEST BASELINE ==========")

    print(results_df.iloc[0].to_string())

    print("\nModels saved in:", MODEL_DIR)
    print("Results saved in:", METRICS_DIR)

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
