
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.evaluation.metrics import regression_metrics

from src.models.train_baselines import (
    load_data,
    validation_endpoints
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "boosting"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# Configuration
SUBSET = "FD001"
TARGET = "RUL"
RANDOM_STATE = 42


def get_models():

    return {

        "XGBoost": XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2
        ),

        "LightGBM": LGBMRegressor(
            n_estimators=300,
            max_depth=8,
            num_leaves=31,
            learning_rate=0.05,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_samples=20,
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbosity=-1
        )
    }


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

    print("\n========== BOOSTING MODEL TRAINING ==========")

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

            # Model training
            start_time = time.perf_counter()

            model.fit(X_train, y_train)

            training_time = (
                time.perf_counter() - start_time
            )

            # Validation prediction
            start_time = time.perf_counter()

            y_pred = model.predict(X_val)

            y_pred = np.maximum(y_pred, 0)

            inference_time = (
                time.perf_counter() - start_time
            )

            # Overall validation metrics
            metrics = regression_metrics(
                y_val,
                y_pred
            )

            pred_series = pd.Series(
                y_pred,
                index=val.index
            )

            # Endpoint evaluation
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

            # Save trained model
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

    # Save boosting model results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Endpoint_RMSE"
    ).reset_index(drop=True)

    results_df.to_csv(
        METRICS_DIR / f"{SUBSET}_boosting_results.csv",
        index=False
    )

    predictions_df = pd.concat(
        predictions,
        ignore_index=True
    )

    predictions_df.to_csv(
        METRICS_DIR / f"{SUBSET}_boosting_predictions.csv",
        index=False
    )

    # Load previously trained baseline results
    baseline_results = pd.read_csv(
        METRICS_DIR / f"{SUBSET}_baseline_results.csv"
    )

    # Combine baseline and boosting results
    combined_results = pd.concat(
        [baseline_results, results_df],
        ignore_index=True
    )

    combined_results = combined_results.sort_values(
        "Endpoint_RMSE"
    ).reset_index(drop=True)

    combined_results.to_csv(
        METRICS_DIR / f"{SUBSET}_all_ml_results.csv",
        index=False
    )

    print("\n========== BOOSTING MODEL COMPARISON ==========")

    print(results_df.round(4).to_string(index=False))

    print("\n========== ALL ML MODEL COMPARISON ==========")

    print(combined_results.round(4).to_string(index=False))

    print("\n========== BEST ML MODEL ==========")

    print(combined_results.iloc[0].to_string())

    print("\nModels saved in:", MODEL_DIR)
    print("Results saved in:", METRICS_DIR)

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
