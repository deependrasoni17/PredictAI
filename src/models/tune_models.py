
import json
import time
import joblib
import optuna
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import GroupKFold

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.evaluation.metrics import regression_metrics

from src.models.train_baselines import (
    load_data,
    validation_endpoints
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models" / "tuned"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
CONFIG_DIR = PROJECT_ROOT / "configs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

SUBSET = "FD001"
TARGET = "RUL"
RANDOM_STATE = 42

N_TRIALS = 15
N_SPLITS = 3

CUTOFF_FRACTIONS = [0.4, 0.65, 0.9]


# 1. Hyperparameter search space
def suggest_parameters(trial, model_name):

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 100, 600, step=50
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 4, 10
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1.0
        ),

        "reg_alpha": trial.suggest_float(
            "reg_alpha", 1e-4, 10.0, log=True
        ),

        "reg_lambda": trial.suggest_float(
            "reg_lambda", 1e-3, 20.0, log=True
        )
    }

    if model_name == "XGBoost":

        params["min_child_weight"] = (
            trial.suggest_int(
                "min_child_weight", 1, 15
            )
        )

        params["gamma"] = trial.suggest_float(
            "gamma", 0.0, 5.0
        )

    elif model_name == "LightGBM":

        params["num_leaves"] = trial.suggest_int(
            "num_leaves", 15, 63
        )

        params["min_child_samples"] = (
            trial.suggest_int(
                "min_child_samples", 10, 100
            )
        )

    return params


# 2. Model creation
def build_model(model_name, params):

    common = {
        "random_state": RANDOM_STATE,
        "n_jobs": 2
    }

    if model_name == "XGBoost":

        return XGBRegressor(
            **params,
            **common,
            objective="reg:squarederror",
            tree_method="hist"
        )

    elif model_name == "LightGBM":

        return LGBMRegressor(
            **params,
            **common,
            objective="regression",
            subsample_freq=1,
            verbosity=-1
        )

    raise ValueError(f"Unknown model: {model_name}")


# 3. Multiple lifecycle cutoffs
def get_cutoff_indices(df):

    indices = []

    for _, engine in df.groupby("engine_id"):

        engine = engine.sort_values("cycle")

        for fraction in CUTOFF_FRACTIONS:

            position = int(
                fraction * (len(engine) - 1)
            )

            indices.append(
                engine.index[position]
            )

    return list(dict.fromkeys(indices))


# 4. Optuna objective function
def objective(
    trial,
    model_name,
    train,
    features
):

    params = suggest_parameters(
        trial,
        model_name
    )

    splitter = GroupKFold(
        n_splits=N_SPLITS
    )

    fold_scores = []

    for train_idx, val_idx in splitter.split(
        train,
        groups=train["engine_id"]
    ):

        fold_train = train.iloc[train_idx]
        fold_val = train.iloc[val_idx]

        # Verify engine separation
        assert set(
            fold_train["engine_id"]
        ).isdisjoint(
            set(fold_val["engine_id"])
        )

        endpoints = get_cutoff_indices(
            fold_val
        )

        model = build_model(
            model_name,
            params
        )

        model.fit(
            fold_train[features],
            fold_train[TARGET]
        )

        y_true = fold_val.loc[
            endpoints, TARGET
        ]

        y_pred = model.predict(
            fold_val.loc[endpoints, features]
        )

        y_pred = np.maximum(y_pred, 0)

        rmse = regression_metrics(
            y_true,
            y_pred
        )["RMSE"]

        fold_scores.append(rmse)

    return float(np.mean(fold_scores))


# 5. Main training function
def main():

    train, val, config = load_data()

    features = config["all_features"]

    endpoint_indices = validation_endpoints(val)

    results = []

    print("\n========== OPTUNA OPTIMIZATION ==========")

    print("Training observations:", len(train))
    print("Validation observations:", len(val))
    print("Features:", len(features))
    print("Trials per model:", N_TRIALS)
    print("Cross-validation folds:", N_SPLITS)

    # Persistent Optuna database
    database = METRICS_DIR / "FD001_optuna.db"

    storage = f"sqlite:///{database}"

    for model_name in ["XGBoost", "LightGBM"]:

        print(f"\n========== TUNING {model_name} ==========")

        study = optuna.create_study(
            study_name=f"FD001_{model_name}_E2_raw_cv_v1",
            direction="minimize",
            storage=storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(
                seed=RANDOM_STATE
            )
        )

        completed = sum(
            trial.state == optuna.trial.TrialState.COMPLETE
            for trial in study.trials
        )

        remaining = max(0, N_TRIALS - completed)

        start_time = time.perf_counter()

        if remaining > 0:

            study.optimize(
                lambda trial: objective(
                    trial,
                    model_name,
                    train,
                    features
                ),
                n_trials=remaining,
                n_jobs=1
            )

        tuning_time = (
            time.perf_counter() - start_time
        )

        print("\nBest CV RMSE:", study.best_value)
        print("Best parameters:", study.best_params)

        # Save trial history
        study.trials_dataframe().to_csv(
            METRICS_DIR /
            f"{SUBSET}_{model_name}_optuna_trials.csv",
            index=False
        )

        # Save best hyperparameters
        with open(
            CONFIG_DIR /
            f"{SUBSET}_{model_name}_best_params.json",
            "w"
        ) as f:

            json.dump({
                "model": model_name,
                "target": TARGET,
                "features": len(features),
                "best_cv_rmse": study.best_value,
                "best_params": study.best_params
            }, f, indent=4)

        # Train final tuned model
        model = build_model(
            model_name,
            study.best_params
        )

        start_time = time.perf_counter()

        model.fit(
            train[features],
            train[TARGET]
        )

        training_time = (
            time.perf_counter() - start_time
        )

        start_time = time.perf_counter()

        y_pred = model.predict(
            val[features]
        )

        y_pred = np.maximum(y_pred, 0)

        inference_time = (
            time.perf_counter() - start_time
        )

        # Overall validation evaluation
        metrics = regression_metrics(
            val[TARGET],
            y_pred
        )

        pred_series = pd.Series(
            y_pred,
            index=val.index
        )

        # Original validation endpoints
        endpoint_metrics = regression_metrics(
            val.loc[endpoint_indices, TARGET],
            pred_series.loc[endpoint_indices]
        )

        results.append({

            "Experiment": "E2_engineered_tuned",
            "Model": model_name,
            "Features": len(features),

            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"],

            "Endpoint_MAE": endpoint_metrics["MAE"],
            "Endpoint_RMSE": endpoint_metrics["RMSE"],
            "NASA_Score": endpoint_metrics["NASA_Score"],

            "Training_Time": training_time,
            "Inference_Time": inference_time,
            "CV_RMSE": study.best_value,
            "Tuning_Time_This_Run": tuning_time
        })

        # Save trained model
        joblib.dump({

            "model": model,
            "features": features,
            "target": TARGET,
            "subset": SUBSET,
            "best_params": study.best_params

        }, MODEL_DIR /
            f"{SUBSET}_E2_{model_name}_tuned.joblib"
        )

        # Save predictions
        predictions = val[
            ["engine_id", "cycle", TARGET]
        ].copy()

        predictions["Predicted_RUL"] = y_pred

        predictions["Is_Endpoint"] = (
            predictions.index.isin(endpoint_indices)
        )

        predictions.to_csv(
            METRICS_DIR /
            f"{SUBSET}_{model_name}_tuned_predictions.csv",
            index=False
        )

        print("\n========== VALIDATION RESULTS ==========")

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

    # Save tuned model results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Endpoint_RMSE"
    )

    results_df.to_csv(
        METRICS_DIR / f"{SUBSET}_tuned_results.csv",
        index=False
    )

    # Compare with previous 12 models
    previous_results = pd.read_csv(
        METRICS_DIR / f"{SUBSET}_all_ml_results.csv"
    )

    combined = pd.concat(
        [previous_results, results_df],
        ignore_index=True
    )

    combined = combined.sort_values(
        "Endpoint_RMSE"
    ).reset_index(drop=True)

    combined.to_csv(
        METRICS_DIR / f"{SUBSET}_ml_comparison.csv",
        index=False
    )

    print("\n========== TUNED MODEL RESULTS ==========")

    print(results_df.round(4).to_string(index=False))

    print("\n========== FINAL ML COMPARISON ==========")

    comparison_columns = [
        "Experiment",
        "Model",
        "Features",
        "MAE",
        "RMSE",
        "R2",
        "Endpoint_MAE",
        "Endpoint_RMSE",
        "NASA_Score"
    ]

    print(
        combined[comparison_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== BEST ML MODEL ==========")

    print(combined.iloc[0].to_string())

    print("\n========== OPTIMIZATION COMPLETED ==========")


if __name__ == "__main__":
    main()

