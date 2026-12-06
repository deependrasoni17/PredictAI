
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from src.evaluation.metrics import regression_metrics

from src.models.train_baselines import (
    load_data,
    validation_endpoints
)

from src.models.tune_models import get_cutoff_indices


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

TUNED_DIR = PROJECT_ROOT / "models" / "tuned"
MODEL_DIR = PROJECT_ROOT / "models" / "ablation"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUBSET = "FD001"

N_SPLITS = 3

CANDIDATES = [
    ("LightGBM", 100),
    ("LightGBM", 125),
    ("XGBoost", 150)
]


# 1. Create feature configurations
def get_feature_sets(config):

    base = config["base_features"]
    engineered = config["engineered_features"]

    rolling = [
        col for col in engineered
        if "_mean_" in col or "_std_" in col
    ]

    temporal = [
        col for col in engineered
        if "_lag_" in col
        or "_rate_" in col
        or "_ema_" in col
    ]

    return {
        "F1_original": base,
        "F2_rolling": base + rolling,
        "F3_temporal": base + temporal,
        "F4_all": config["all_features"]
    }


# 2. Engine-wise cross-validation
def cross_validate(model, train, features, cap):

    splitter = GroupKFold(n_splits=N_SPLITS)

    fold_scores = []

    for train_idx, val_idx in splitter.split(
        train,
        groups=train["engine_id"]
    ):

        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]

        # Ensure no engine leakage
        assert set(
            fold_train["engine_id"]
        ).isdisjoint(
            set(fold_val["engine_id"])
        )

        fold_model = clone(model)

        fold_model.fit(
            fold_train[features],
            fold_train["RUL"].clip(upper=cap)
        )

        indices = get_cutoff_indices(fold_val)

        y_true = fold_val.loc[indices, "RUL"]

        y_pred = fold_model.predict(
            fold_val.loc[indices, features]
        )

        y_pred = np.maximum(y_pred, 0)

        metrics = regression_metrics(
            y_true,
            y_pred
        )

        fold_scores.append(metrics["RMSE"])

    return (
        float(np.mean(fold_scores)),
        float(np.std(fold_scores))
    )


# 3. Main experiment
def main():

    train, val, config = load_data()

    feature_sets = get_feature_sets(config)

    endpoint_indices = validation_endpoints(val)
    multi_indices = get_cutoff_indices(val)

    y_val = val["RUL"]

    near_failure = y_val <= 30

    results = []
    predictions = []

    print("\n========== FEATURE ABLATION STUDY ==========")

    print("Training observations:", len(train))
    print("Validation observations:", len(val))

    print("\nFeature configurations:")

    for name, features in feature_sets.items():
        print(name, ":", len(features))

    for model_name, cap in CANDIDATES:

        artifact = joblib.load(
            TUNED_DIR /
            f"{SUBSET}_E2_{model_name}_tuned.joblib"
        )

        for experiment, features in feature_sets.items():

            print(
                f"\n========== {model_name} | "
                f"Cap{cap} | {experiment} =========="
            )

            print("Number of features:", len(features))

            model = clone(artifact["model"])

            # Cross-validation using training engines only
            start = time.perf_counter()

            cv_mean, cv_std = cross_validate(
                model,
                train,
                features,
                cap
            )

            cv_time = time.perf_counter() - start

            # Train using all 80 training engines
            start = time.perf_counter()

            model.fit(
                train[features],
                train["RUL"].clip(upper=cap)
            )

            training_time = time.perf_counter() - start

            # Predict validation RUL
            y_pred = model.predict(val[features])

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

            # Multiple lifecycle stages
            multi = regression_metrics(
                y_val.loc[multi_indices],
                pred_series.loc[multi_indices]
            )

            # Near-failure evaluation
            critical = regression_metrics(
                y_val.loc[near_failure],
                pred_series.loc[near_failure]
            )

            results.append({
                "Model": model_name,
                "RUL_Cap": cap,
                "Experiment": experiment,
                "Features": len(features),

                "CV_RMSE": cv_mean,
                "CV_Std": cv_std,

                "MAE": overall["MAE"],
                "RMSE": overall["RMSE"],
                "R2": overall["R2"],

                "Endpoint_MAE": endpoint["MAE"],
                "Endpoint_RMSE": endpoint["RMSE"],
                "NASA_Score": endpoint["NASA_Score"],

                "Multi_Endpoint_RMSE": multi["RMSE"],
                "Near_Failure_RMSE": critical["RMSE"],

                "CV_Time": cv_time,
                "Training_Time": training_time
            })

            # Save trained model
            joblib.dump({

                "model": model,
                "features": features,
                "subset": SUBSET,
                "target": "RUL",
                "rul_cap": cap

            }, MODEL_DIR /
                f"{SUBSET}_{model_name}_Cap{cap}_{experiment}.joblib"
            )

            # Save validation predictions
            prediction_df = val[
                ["engine_id", "cycle", "RUL"]
            ].copy()

            prediction_df["Predicted_RUL"] = y_pred
            prediction_df["Model"] = model_name
            prediction_df["RUL_Cap"] = cap
            prediction_df["Experiment"] = experiment

            prediction_df["Is_Endpoint"] = (
                prediction_df.index.isin(endpoint_indices)
            )

            predictions.append(prediction_df)

            print(f"CV RMSE: {cv_mean:.4f}")
            print(f"CV Std: {cv_std:.4f}")
            print(f"Overall RMSE: {overall['RMSE']:.4f}")
            print(f"Endpoint RMSE: {endpoint['RMSE']:.4f}")
            print(f"NASA Score: {endpoint['NASA_Score']:.4f}")

            print(
                f"Multiple Endpoint RMSE: "
                f"{multi['RMSE']:.4f}"
            )

            print(
                f"Near Failure RMSE: "
                f"{critical['RMSE']:.4f}"
            )

            print(
                f"Training time: {training_time:.2f} seconds"
            )

    # Save all results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "CV_RMSE"
    ).reset_index(drop=True)

    results_df.to_csv(
        METRICS_DIR / "FD001_feature_ablation_results.csv",
        index=False
    )

    pd.concat(
        predictions,
        ignore_index=True
    ).to_csv(
        METRICS_DIR / "FD001_feature_ablation_predictions.csv",
        index=False
    )

    comparison_columns = [
        "Model",
        "RUL_Cap",
        "Experiment",
        "Features",
        "CV_RMSE",
        "CV_Std",
        "Endpoint_RMSE",
        "NASA_Score",
        "Multi_Endpoint_RMSE",
        "Near_Failure_RMSE"
    ]

    print("\n========== FINAL ABLATION COMPARISON ==========")

    print(
        results_df[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== BEST CV CONFIGURATION ==========")

    print(results_df.iloc[0].to_string())

    print("\n========== BEST VALIDATION ENDPOINT ==========")

    print(
        results_df.sort_values("Endpoint_RMSE")
        .iloc[0]
        .to_string()
    )

    print("\n========== ABLATION STUDY COMPLETED ==========")


if __name__ == "__main__":
    main()
