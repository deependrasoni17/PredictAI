
import json
import joblib
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from src.evaluation.metrics import regression_metrics

from src.models.train_classifiers import (
    evaluate as classification_metrics
)

from src.models.deep_learning.architectures import (
    build_model
)

from src.models.deep_learning.predictai_ablation import (
    AblationNet
)

from src.uncertainty.probability_calibration import (
    score_to_logit,
    evaluate_calibration
)

from src.uncertainty.prediction_intervals import (
    predict_intervals,
    evaluate_intervals
)

from src.optimization.maintenance_optimization import (
    get_warning_flags
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
CONFIG_DIR = ROOT / "configs"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

SEEDS = [42, 123, 2026]

DL_MODELS = [
    "ANN",
    "CNN1D",
    "LSTM",
    "GRU",
    "CNNLSTM",
    "Transformer"
]

RUL_CAP = 125
BATCH_SIZE = 256


def read_config(name):

    with open(CONFIG_DIR / name) as f:
        return json.load(f)


# 1. Freeze evaluation configuration
def freeze_configuration():

    config = {
        "subset": "FD001",
        "primary_regression_model":
            "PredictAI-Net_A6_Ensemble",
        "classical_ml_model":
            "LightGBM_Cap125_F2",
        "dl_comparators": DL_MODELS,
        "ensemble_seeds": SEEDS,
        "ensemble_weights": [1 / 3] * 3,
        "rul_training_cap": RUL_CAP,
        "evaluation_target": "raw_RUL",
        "primary_evaluation":
            "last_observation_per_test_engine",
        "calibrator": "Platt",
        "interval_method": "Adaptive",
        "interval_levels": [0.80, 0.90, 0.95],
        "anomaly_detector": "IsolationForest",
        "maintenance": read_config(
            "FD001_maintenance.json"
        ),
        "calibration": read_config(
            "FD001_A6_calibration.json"
        ),
        "intervals": read_config(
            "FD001_A6_intervals.json"
        ),
        "test_used_for_model_selection": False
    }

    path = CONFIG_DIR / "FD001_official_test.json"

    if path.exists():

        with open(path) as f:
            previous = json.load(f)

        assert previous == config, (
            "Frozen configuration has changed."
        )

    else:

        with open(path, "w") as f:
            json.dump(config, f, indent=4)

    return config


# 2. Load official test input features
def load_test_inputs():

    test = pd.read_csv(
        DATA_DIR / "FD001_test.csv"
    )

    engineered = pd.read_csv(
        DATA_DIR / "FD001_test_features.csv"
    )

    test = test.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    engineered = engineered.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    assert len(test) == 13096
    assert test["engine_id"].nunique() == 100

    assert not test.duplicated(
        ["engine_id", "cycle"]
    ).any()

    pd.testing.assert_frame_equal(
        test[["engine_id", "cycle"]],
        engineered[["engine_id", "cycle"]],
        check_dtype=False
    )

    assert "RUL" not in test.columns
    assert "RUL" not in engineered.columns

    for _, engine in test.groupby("engine_id"):

        cycles = engine["cycle"].to_numpy()

        assert cycles[0] == 1
        assert np.all(np.diff(cycles) == 1)

    return test, engineered


# 3. Create causal test sequences
def create_test_sequences(test, config):

    features = config["features"]

    seq_len = config["sequence_length"]

    scaler = joblib.load(
        MODEL_DIR / "deep_learning" /
        "FD001_sequence_scaler.joblib"
    )

    # Support scaler stored directly or in an artifact
    if isinstance(scaler, dict):
        scaler = scaler["scaler"]

    transformed = scaler.transform(
        test[features]
    ).astype(np.float32)

    sequences = np.empty(
        (len(test), seq_len, len(features)),
        dtype=np.float32
    )

    for _, engine in test.groupby(
        "engine_id", sort=True
    ):

        indices = engine.index.to_numpy()

        values = transformed[indices]

        for i, index in enumerate(indices):

            positions = np.maximum(
                np.arange(i - seq_len + 1, i + 1),
                0
            )

            sequences[index] = values[positions]

    assert np.isfinite(sequences).all()

    return sequences


# 4. Predict using frozen PyTorch models
@torch.no_grad()
def predict_dl(model, X, multitask=False):

    model.eval()

    rul_parts = []
    score_parts = []

    for start in range(0, len(X), BATCH_SIZE):

        x = torch.from_numpy(
            X[start:start + BATCH_SIZE]
        )

        if multitask:

            rul, logits, _ = model(x)

            score_parts.append(
                torch.sigmoid(logits).numpy()
            )

        else:

            rul = model(x)

        rul_parts.append(
            rul.numpy().reshape(-1)
        )

    rul = np.maximum(
        np.concatenate(rul_parts) * RUL_CAP,
        0
    )

    assert np.isfinite(rul).all()

    if multitask:

        scores = np.concatenate(score_parts)

        assert np.isfinite(scores).all()

        return rul, scores

    return rul


# 5. Attach true RUL after predictions
def attach_ground_truth(predictions):

    labels = pd.read_csv(
        DATA_DIR / "FD001_test_rul.csv"
    )

    assert "RUL" in labels.columns
    assert len(labels) == 100

    if "engine_id" not in labels.columns:

        labels["engine_id"] = np.arange(1, 101)

    assert labels["engine_id"].is_unique
    assert (labels["RUL"] >= 0).all()

    assert set(labels["engine_id"]) == set(
        predictions["engine_id"]
    )

    rul_map = labels.set_index(
        "engine_id"
    )["RUL"]

    result = predictions.copy()

    final_cycle = result.groupby(
        "engine_id"
    )["cycle"].transform("max")

    result["Is_Endpoint"] = (
        result["cycle"] == final_cycle
    )

    result["RUL"] = (
        result["engine_id"].map(rul_map)
        + final_cycle
        - result["cycle"]
    )

    result["Failure_Mask"] = result["RUL"] > 0

    result["Actual_Failure"] = (
        result["RUL"] <= 20
    ).astype(int)

    assert result["Is_Endpoint"].sum() == 100

    assert (result["RUL"] >= 0).all()

    return result


# 6. Main official test pipeline
def main():

    torch.set_num_threads(2)

    print("\n========== OFFICIAL FD001 TEST ==========")

    frozen = freeze_configuration()

    test, engineered = load_test_inputs()

    seq_config = read_config(
        "FD001_sequences.json"
    )

    assert seq_config["rul_cap"] == RUL_CAP

    X = create_test_sequences(
        test, seq_config
    )

    print("Test engines:", test["engine_id"].nunique())
    print("Test observations:", len(test))
    print("Sequence shape:", X.shape)
    print("Device: CPU")

    predictions = test[
        ["engine_id", "cycle"]
    ].copy()

    regression_columns = {}

    # 7. Classical ML comparator
    print("\n========== CLASSICAL ML ==========")

    artifact = joblib.load(
        MODEL_DIR / "ablation" /
        "FD001_LightGBM_Cap125_F2_rolling.joblib"
    )

    ml_rul = artifact["model"].predict(
        engineered[artifact["features"]]
    )

    predictions["RUL_LightGBM"] = np.maximum(
        ml_rul, 0
    )

    regression_columns["LightGBM_Cap125_F2"] = (
        "RUL_LightGBM"
    )

    print("LightGBM predictions completed.")

    # 8. Conventional DL comparators
    print("\n========== CONVENTIONAL DL ==========")

    for name in DL_MODELS:

        checkpoint = torch.load(
            MODEL_DIR / "deep_learning" /
            f"FD001_{name}_best.pt",
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["features"] == (
            seq_config["features"]
        )

        assert checkpoint["rul_cap"] == RUL_CAP

        model = build_model(
            name,
            num_features=checkpoint["num_features"],
            seq_len=checkpoint["sequence_length"]
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        column = f"RUL_{name}"

        predictions[column] = predict_dl(model, X)

        regression_columns[name] = column

        print(f"{name}: predictions completed.")

        del model

    # 9. Custom PredictAI-Net ensemble
    print("\n========== PREDICTAI-NET ENSEMBLE ==========")

    rul_members = []
    failure_members = []

    for seed in SEEDS:

        checkpoint = torch.load(
            MODEL_DIR / "deep_learning" / "ablation" /
            f"FD001_A6_lambda030_seed{seed}_best.pt",
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["features"] == (
            seq_config["features"]
        )

        assert checkpoint["rul_cap"] == RUL_CAP

        model = AblationNet(
            num_features=checkpoint["num_features"],
            seq_len=checkpoint["sequence_length"],
            variant=checkpoint["variant"]
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        rul, scores = predict_dl(
            model, X, multitask=True
        )

        rul_members.append(rul)
        failure_members.append(scores)

        column = f"RUL_A6_Seed_{seed}"

        predictions[column] = rul

        predictions[f"Failure_Seed_{seed}"] = scores

        regression_columns[f"A6_Seed_{seed}"] = column

        print(f"Seed {seed}: predictions completed.")

        del model

    rul_stack = np.stack(rul_members)

    failure_stack = np.stack(failure_members)

    predictions["Predicted_RUL"] = (
        rul_stack.mean(axis=0)
    )

    predictions["RUL_Disagreement"] = (
        rul_stack.std(axis=0, ddof=1)
    )

    predictions["Failure_Score"] = (
        failure_stack.mean(axis=0)
    )

    predictions["Failure_Disagreement"] = (
        failure_stack.std(axis=0, ddof=1)
    )

    regression_columns[
        "PredictAI-Net_A6_Ensemble"
    ] = "Predicted_RUL"

    # 10. Apply frozen calibration model
    print("\n========== PROBABILITY CALIBRATION ==========")

    calibration = joblib.load(
        MODEL_DIR / "calibration" /
        "FD001_A6_calibration.joblib"
    )

    platt = calibration["platt"]

    predictions["Platt_Probability"] = (
        platt.predict_proba(
            score_to_logit(
                predictions["Failure_Score"]
            )
        )[:, 1]
    )

    predictions["Failure_Probability"] = (
        predictions["Platt_Probability"]
    )

    thresholds = calibration["thresholds"]

    assert thresholds == frozen[
        "calibration"
    ]["thresholds"]

    # 11. Apply frozen prediction intervals
    print("\n========== PREDICTION INTERVALS ==========")

    interval_config = frozen["intervals"]

    for level in [0.80, 0.90, 0.95]:

        percentage = int(round(level * 100))

        lower, upper = predict_intervals(
            predictions["Predicted_RUL"].to_numpy(),
            interval_config,
            coverage=level,
            method="Adaptive"
        )

        predictions[
            f"Adaptive_Lower_{percentage}"
        ] = lower

        predictions[
            f"Adaptive_Upper_{percentage}"
        ] = upper

    predictions["Lower_RUL"] = (
        predictions["Adaptive_Lower_90"]
    )

    predictions["Upper_RUL"] = (
        predictions["Adaptive_Upper_90"]
    )

    # 12. Apply frozen anomaly detector
    print("\n========== ANOMALY DETECTION ==========")

    anomaly = joblib.load(
        MODEL_DIR / "anomaly_detection" /
        "FD001_anomaly_detectors.joblib"
    )

    sensor_features = anomaly["features"]

    sensor_values = anomaly["scaler"].transform(
        test[sensor_features]
    )

    anomaly_scores = -anomaly[
        "isolation_forest"
    ].score_samples(sensor_values)

    anomaly_threshold = anomaly[
        "thresholds"
    ]["IsolationForest"]

    predictions["Anomaly_Score"] = anomaly_scores

    predictions["Anomaly_Normalized"] = (
        anomaly_scores / anomaly_threshold
    )

    predictions["Anomaly_Flag"] = (
        anomaly_scores > anomaly_threshold
    ).astype(int)

    # 13. Generate causal maintenance warnings
    policy = frozen["maintenance"][
        "selected_policy_parameters"
    ]

    predictions["Maintenance_Warning"] = False

    for _, engine in predictions.groupby(
        "engine_id", sort=True
    ):

        flags = get_warning_flags(
            engine, policy
        )

        predictions.loc[
            engine.index, "Maintenance_Warning"
        ] = flags

    # All prediction operations are completed.
    # Load official ground truth for evaluation only.
    predictions = attach_ground_truth(
        predictions
    )

    endpoints = predictions[
        predictions["Is_Endpoint"]
    ].copy()

    # 14. Official endpoint regression evaluation
    regression_rows = []

    for model_name, column in (
        regression_columns.items()
    ):

        metrics = regression_metrics(
            endpoints["RUL"],
            endpoints[column]
        )

        regression_rows.append({
            "Model": model_name,
            "Engines": len(endpoints),
            **metrics
        })

    regression = pd.DataFrame(
        regression_rows
    ).sort_values("RMSE")

    regression.to_csv(
        METRICS_DIR /
        "FD001_official_regression.csv",
        index=False
    )

    print("\n========== OFFICIAL REGRESSION RESULTS ==========")

    print(
        regression.round(4).to_string(index=False)
    )

    # 15. Secondary full-trajectory regression
    full_rows = []

    for name, mask in [
        ("All_Observed", np.ones(
            len(predictions), dtype=bool
        )),
        ("Near_Failure", predictions["RUL"] <= 30)
    ]:

        subset = predictions.loc[mask]

        if len(subset) == 0:
            continue

        metrics = regression_metrics(
            subset["RUL"],
            subset["Predicted_RUL"]
        )

        # NASA score is primarily an endpoint metric
        metrics.pop("NASA_Score", None)

        full_rows.append({
            "Evaluation_Set": name,
            "Observations": len(subset),
            **metrics
        })

    full_results = pd.DataFrame(full_rows)

    full_results.to_csv(
        METRICS_DIR /
        "FD001_official_trajectory_metrics.csv",
        index=False
    )

    print("\n========== OBSERVED TRAJECTORY RESULTS ==========")

    print(
        full_results.round(4).to_string(index=False)
    )

    # 16. Official failure classification
    classification_rows = []
    calibration_rows = []

    valid = predictions[
        predictions["Failure_Mask"]
    ]

    valid_endpoints = endpoints[
        endpoints["Failure_Mask"]
    ]

    for name, subset in [
        ("Endpoints", valid_endpoints),
        ("All_Observed", valid)
    ]:

        labels = subset[
            "Actual_Failure"
        ].to_numpy(dtype=int)

        if len(np.unique(labels)) < 2:

            print(
                f"Skipping {name}: "
                "only one classification class."
            )

            continue

        scores = subset[
            "Failure_Score"
        ].to_numpy()

        for method, probabilities in [
            ("Uncalibrated", scores),
            (
                "Platt",
                subset["Platt_Probability"].to_numpy()
            )
        ]:

            calibration_rows.append({
                "Evaluation_Set": name,
                "Method": method,
                "Observations": len(subset),
                **evaluate_calibration(
                    labels, probabilities
                )
            })

        for policy_name in [
            "Default",
            "Maximum_F2",
            "High_Recall"
        ]:

            threshold = thresholds[policy_name]

            classification_rows.append({
                "Evaluation_Set": name,
                "Policy": policy_name,
                "Observations": len(subset),
                "Positives": int(labels.sum()),
                "Threshold": threshold,
                **classification_metrics(
                    labels,
                    scores,
                    threshold
                )
            })

    classification = pd.DataFrame(
        classification_rows
    )

    calibration_results = pd.DataFrame(
        calibration_rows
    )

    classification.to_csv(
        METRICS_DIR /
        "FD001_official_classification.csv",
        index=False
    )

    calibration_results.to_csv(
        METRICS_DIR /
        "FD001_official_calibration.csv",
        index=False
    )

    print("\n========== OFFICIAL CLASSIFICATION ==========")

    print(
        classification.round(4)
        .to_string(index=False)
    )

    print("\n========== OFFICIAL CALIBRATION ==========")

    print(
        calibration_results.round(6)
        .to_string(index=False)
    )

    # 17. Official interval coverage
    interval_rows = []

    for level in [0.80, 0.90, 0.95]:

        percentage = int(round(level * 100))

        lower_column = (
            f"Adaptive_Lower_{percentage}"
        )

        upper_column = (
            f"Adaptive_Upper_{percentage}"
        )

        for name, subset in [
            ("Endpoints", endpoints),
            ("All_Observed", predictions),
            (
                "Near_Failure",
                predictions[predictions["RUL"] <= 30]
            ),
            (
                "Healthy",
                predictions[predictions["RUL"] >= 100]
            )
        ]:

            if len(subset) == 0:
                continue

            interval_rows.append({
                "Evaluation_Set": name,
                "Nominal_Coverage": level,

                **evaluate_intervals(
                    subset["RUL"],
                    subset[lower_column],
                    subset[upper_column],
                    level
                )
            })

    intervals = pd.DataFrame(interval_rows)

    intervals.to_csv(
        METRICS_DIR /
        "FD001_official_intervals.csv",
        index=False
    )

    print("\n========== OFFICIAL INTERVAL COVERAGE ==========")

    print(
        intervals.round(4).to_string(index=False)
    )

    # 18. Anomaly evaluation by health stage
    anomaly_eval = valid.copy()

    anomaly_eval["Stage"] = np.select(
        [
            anomaly_eval["RUL"] >= 100,
            anomaly_eval["RUL"] > 20
        ],
        ["Healthy", "Degrading"],
        default="Critical"
    )

    anomaly_results = (
        anomaly_eval.groupby("Stage")
        .agg(
            Observations=("RUL", "size"),
            Engines=("engine_id", "nunique"),
            Alarm_Rate=("Anomaly_Flag", "mean"),
            Median_Normalized_Score=(
                "Anomaly_Normalized", "median"
            )
        )
        .reset_index()
    )

    anomaly_results.to_csv(
        METRICS_DIR /
        "FD001_official_anomaly.csv",
        index=False
    )

    print("\n========== OFFICIAL ANOMALY RESULTS ==========")

    print(
        anomaly_results.round(4)
        .to_string(index=False)
    )

    # 19. Warning evaluation on truncated trajectories
    # Do not treat unobserved future cycles as failures.
    warning_rows = []

    for engine_id, engine in predictions.groupby(
        "engine_id", sort=True
    ):

        observed = engine[
            engine["RUL"] > 0
        ]

        warnings = observed[
            observed["Maintenance_Warning"]
        ]

        critical = observed[
            observed["RUL"].between(1, 20)
        ]

        useful = observed[
            observed["RUL"].between(5, 20)
        ]

        first_lead = (
            float(warnings["RUL"].iloc[0])
            if len(warnings) > 0
            else np.nan
        )

        warning_rows.append({
            "engine_id": engine_id,
            "Endpoint_RUL": engine["RUL"].iloc[-1],
            "Warning_Observed": len(warnings) > 0,
            "First_Warning_Lead": first_lead,
            "Critical_Window_Observed":
                len(critical) > 0,
            "Warning_In_Observed_Critical_Window":
                bool(critical["Maintenance_Warning"].any()),
            "Useful_Window_Observed":
                len(useful) > 0,
            "Warning_In_Observed_Useful_Window":
                bool(useful["Maintenance_Warning"].any())
        })

    warning_results = pd.DataFrame(warning_rows)

    warning_results.to_csv(
        METRICS_DIR /
        "FD001_official_maintenance_warnings.csv",
        index=False
    )

    eligible = warning_results[
        warning_results["Useful_Window_Observed"]
    ]

    print("\n========== OBSERVED MAINTENANCE WARNINGS ==========")

    print(
        "Selected policy:",
        frozen["maintenance"]["selected_policy"]
    )

    print(
        "Engines with observed warnings:",
        warning_results["Warning_Observed"].sum()
    )

    print(
        "Engines with observed useful warning window:",
        len(eligible)
    )

    print(
        "Engines warned in observed useful window:",
        eligible[
            "Warning_In_Observed_Useful_Window"
        ].sum()
    )

    print(
        "Full-lifecycle maintenance cost: "
        "not identifiable from truncated trajectories."
    )

    # 20. Save official predictions
    predictions.to_csv(
        METRICS_DIR /
        "FD001_official_test_predictions.csv",
        index=False
    )

    endpoints.to_csv(
        METRICS_DIR /
        "FD001_official_test_endpoints.csv",
        index=False
    )

    # 21. Official regression comparison plot
    plot_data = regression.sort_values(
        "RMSE", ascending=False
    )

    plt.figure(figsize=(12, 8))

    colors = [
        "seagreen"
        if name == "PredictAI-Net_A6_Ensemble"
        else "steelblue"
        for name in plot_data["Model"]
    ]

    plt.barh(
        plot_data["Model"],
        plot_data["RMSE"],
        color=colors
    )

    plt.xlabel("Official endpoint RMSE (cycles)")
    plt.title("FD001 - Official Test Model Comparison")
    plt.grid(axis="x", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_official_model_comparison.png",
        dpi=300
    )

    plt.close()

    # 22. Actual versus predicted RUL
    actual = endpoints["RUL"]

    predicted = endpoints["Predicted_RUL"]

    limit = max(
        actual.max(),
        predicted.max()
    ) + 5

    plt.figure(figsize=(8, 8))

    plt.scatter(
        actual,
        predicted,
        alpha=0.75
    )

    plt.plot(
        [0, limit],
        [0, limit],
        color="black",
        linestyle="--",
        label="Ideal prediction"
    )

    plt.xlabel("Actual RUL")
    plt.ylabel("Predicted RUL")
    plt.title("PredictAI-Net - Official Test Predictions")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_official_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()

    # 23. Endpoint predictions with intervals
    ordered = endpoints.sort_values(
        "RUL"
    ).reset_index(drop=True)

    positions = np.arange(len(ordered))

    plt.figure(figsize=(15, 7))

    plt.fill_between(
        positions,
        ordered["Adaptive_Lower_90"],
        ordered["Adaptive_Upper_90"],
        alpha=0.25,
        label="Nominal 90% adaptive interval"
    )

    plt.plot(
        positions,
        ordered["RUL"],
        color="black",
        label="Actual RUL"
    )

    plt.scatter(
        positions,
        ordered["Predicted_RUL"],
        s=16,
        label="Predicted RUL"
    )

    plt.xlabel("Test engines ordered by actual RUL")
    plt.ylabel("Remaining useful life")
    plt.title("Official Test Prediction Intervals")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_official_prediction_intervals.png",
        dpi=300
    )

    plt.close()

    # 24. Final verification
    print("\n========== OFFICIAL TEST VERIFICATION ==========")

    print("Test engines:", endpoints["engine_id"].nunique())
    print("Official endpoint observations:", len(endpoints))
    print("Total observed cycles:", len(predictions))
    print("Regression models evaluated:", len(regression))
    print("Model retraining: False")
    print("Scaler refitting: False")
    print("Calibration refitting: False")
    print("Threshold optimization on test: False")

    print("\n========== OFFICIAL TEST COMPLETED ==========")


if __name__ == "__main__":
    main()
