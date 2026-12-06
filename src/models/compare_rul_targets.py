
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.base import clone

from src.evaluation.metrics import regression_metrics

from src.models.train_baselines import (
    load_data,
    validation_endpoints
)

from src.models.tune_models import get_cutoff_indices


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TUNED_DIR = PROJECT_ROOT / "models" / "tuned"
MODEL_DIR = PROJECT_ROOT / "models" / "rul_experiments"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUBSET = "FD001"

RUL_CAPS = [None, 100, 125, 150]

MODEL_NAMES = ["XGBoost", "LightGBM"]


def main():

    train, val, config = load_data()

    features = config["all_features"]

    X_train = train[features]
    X_val = val[features]

    y_train = train["RUL"]
    y_val = val["RUL"]

    # Same validation endpoints as previous experiments
    endpoint_indices = validation_endpoints(val)

    # Multiple lifecycle stages
    multi_indices = get_cutoff_indices(val)

    # Evaluate performance close to failure
    near_failure = y_val <= 30

    results = []
    predictions = []

    print("\n========== RUL TARGET EXPERIMENTS ==========")

    print("Training observations:", len(train))
    print("Validation observations:", len(val))
    print("Features:", len(features))
    print("Original endpoints:", len(endpoint_indices))
    print("Multiple endpoints:", len(multi_indices))

    for model_name in MODEL_NAMES:

        model_path = (
            TUNED_DIR /
            f"{SUBSET}_E2_{model_name}_tuned.joblib"
        )

        artifact = joblib.load(model_path)

        for cap in RUL_CAPS:

            experiment = (
                "Raw" if cap is None
                else f"Cap{cap}"
            )

            print(
                f"\n========== {model_name} - "
                f"{experiment} =========="
            )

            if cap is None:

                # Reuse previously trained model
                model = artifact["model"]
                training_time = 0.0
                reused = True

            else:

                # Same model architecture and parameters
                model = clone(artifact["model"])

                # Modify only the training target
                capped_target = y_train.clip(upper=cap)

                start = time.perf_counter()

                model.fit(
                    X_train,
                    capped_target
                )

                training_time = (
                    time.perf_counter() - start
                )

                reused = False

            # Predict validation RUL
            y_pred = model.predict(X_val)

            y_pred = np.maximum(y_pred, 0)

            pred_series = pd.Series(
                y_pred,
                index=val.index
            )

            # Overall validation metrics
            overall = regression_metrics(
                y_val,
                y_pred
            )

            # Original endpoint evaluation
            endpoint = regression_metrics(
                y_val.loc[endpoint_indices],
                pred_series.loc[endpoint_indices]
            )

            # Multiple lifecycle cutoff evaluation
            multi = regression_metrics(
                y_val.loc[multi_indices],
                pred_series.loc[multi_indices]
            )

            # Near-failure evaluation
            critical = regression_metrics(
                y_val.loc[near_failure],
                pred_series.loc[near_failure]
            )

            result = {
                "Model": model_name,
                "Experiment": experiment,
                "Features": len(features),

                "MAE": overall["MAE"],
                "RMSE": overall["RMSE"],
                "R2": overall["R2"],

                "Endpoint_MAE": endpoint["MAE"],
                "Endpoint_RMSE": endpoint["RMSE"],
                "NASA_Score": endpoint["NASA_Score"],

                "Multi_Endpoint_RMSE": multi["RMSE"],

                "Near_Failure_MAE": critical["MAE"],
                "Near_Failure_RMSE": critical["RMSE"],

                "Training_Time": training_time,
                "Reused_Model": reused
            }

            results.append(result)

            # Save newly trained models
            if cap is not None:

                joblib.dump({
                    "model": model,
                    "features": features,
                    "subset": SUBSET,
                    "target": "RUL",
                    "rul_cap": cap,
                    "best_params": artifact["best_params"]

                }, MODEL_DIR /
                    f"{SUBSET}_{model_name}_{experiment}.joblib"
                )

            # Save predictions
            prediction_df = val[
                ["engine_id", "cycle", "RUL"]
            ].copy()

            prediction_df["Predicted_RUL"] = y_pred
            prediction_df["Model"] = model_name
            prediction_df["Experiment"] = experiment

            prediction_df["Is_Endpoint"] = (
                prediction_df.index.isin(endpoint_indices)
            )

            predictions.append(prediction_df)

            print(f"MAE: {overall['MAE']:.4f}")
            print(f"RMSE: {overall['RMSE']:.4f}")
            print(f"R2: {overall['R2']:.4f}")

            print(
                f"Endpoint RMSE: "
                f"{endpoint['RMSE']:.4f}"
            )

            print(
                f"NASA Score: "
                f"{endpoint['NASA_Score']:.4f}"
            )

            print(
                f"Multiple Endpoint RMSE: "
                f"{multi['RMSE']:.4f}"
            )

            print(
                f"Near Failure RMSE: "
                f"{critical['RMSE']:.4f}"
            )

            print(
                f"Training time: "
                f"{training_time:.2f} seconds"
            )

    # Save results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Endpoint_RMSE"
    ).reset_index(drop=True)

    results_df.to_csv(
        METRICS_DIR / "FD001_rul_target_results.csv",
        index=False
    )

    pd.concat(
        predictions,
        ignore_index=True
    ).to_csv(
        METRICS_DIR / "FD001_rul_target_predictions.csv",
        index=False
    )

    print("\n========== FINAL RUL TARGET COMPARISON ==========")

    columns = [
        "Model",
        "Experiment",
        "RMSE",
        "Endpoint_MAE",
        "Endpoint_RMSE",
        "NASA_Score",
        "Multi_Endpoint_RMSE",
        "Near_Failure_RMSE"
    ]

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== BEST CONFIGURATION ==========")

    print(results_df.iloc[0].to_string())

    print("\n========== EXPERIMENTS COMPLETED ==========")


if __name__ == "__main__":
    main()
