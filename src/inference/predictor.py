
import json
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path

from src.models.deep_learning.predictai_ablation import (
    AblationNet
)

from src.uncertainty.probability_calibration import (
    score_to_logit
)

from src.uncertainty.prediction_intervals import (
    predict_intervals
)

from src.optimization.maintenance_optimization import (
    get_warning_flags
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models"
CONFIG_DIR = ROOT / "configs"

BATCH_SIZE = 256


def read_config(name):

    with open(CONFIG_DIR / name) as f:
        return json.load(f)


class PredictAIPredictor:

    # 1. Load all frozen model artifacts
    def __init__(self):

        torch.set_num_threads(2)

        self.config = read_config(
            "FD001_official_test.json"
        )

        self.sequence_config = read_config(
            "FD001_sequences.json"
        )

        self.features = self.sequence_config["features"]

        self.seq_len = self.sequence_config[
            "sequence_length"
        ]

        self.rul_cap = self.sequence_config["rul_cap"]

        self.seeds = self.config["ensemble_seeds"]

        self.scaler = joblib.load(
            MODEL_DIR / "deep_learning" /
            "FD001_sequence_scaler.joblib"
        )

        if isinstance(self.scaler, dict):

            self.scaler = self.scaler["scaler"]

        # Load all three ensemble members
        self.models = []

        for seed in self.seeds:

            checkpoint = torch.load(
                MODEL_DIR / "deep_learning" /
                "ablation" /
                f"FD001_A6_lambda030_seed{seed}_best.pt",
                map_location="cpu",
                weights_only=True
            )

            assert checkpoint["features"] == self.features

            assert checkpoint["rul_cap"] == self.rul_cap

            model = AblationNet(
                num_features=checkpoint["num_features"],
                seq_len=checkpoint["sequence_length"],
                variant=checkpoint["variant"]
            )

            model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            model.eval()

            model.requires_grad_(False)

            self.models.append(model)

        # Load probability calibrator
        self.calibration = joblib.load(
            MODEL_DIR / "calibration" /
            "FD001_A6_calibration.joblib"
        )

        self.platt = self.calibration["platt"]

        self.thresholds = self.calibration["thresholds"]

        assert self.thresholds == self.config[
            "calibration"
        ]["thresholds"]

        # Load prediction interval configuration
        self.interval_config = self.config[
            "intervals"
        ]

        # Load anomaly detection artifacts
        self.anomaly = joblib.load(
            MODEL_DIR / "anomaly_detection" /
            "FD001_anomaly_detectors.joblib"
        )

        self.sensor_features = self.anomaly["features"]

        self.anomaly_threshold = self.anomaly[
            "thresholds"
        ]["IsolationForest"]

        # Load frozen maintenance policy
        self.maintenance_policy = self.config[
            "maintenance"
        ]["selected_policy_parameters"]

        self.preparation_cycles = self.config[
            "maintenance"
        ]["scenarios"]["Base"]["preparation_cycles"]

        self.required_columns = list(
            dict.fromkeys(
                ["engine_id", "cycle"]
                + self.features
                + self.sensor_features
            )
        )


    # 2. Validate uploaded input data
    def validate_input(self, data):

        if not isinstance(data, pd.DataFrame):

            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if data.empty:

            raise ValueError("Input data is empty.")

        if data.columns.duplicated().any():

            raise ValueError("Duplicate column names.")

        missing = [
            c for c in self.required_columns
            if c not in data.columns
        ]

        if missing:

            raise ValueError(
                f"Missing required columns: {missing}"
            )

        # Ignore extra columns, including target labels
        data = data[
            self.required_columns
        ].copy()

        for column in self.required_columns:

            data[column] = pd.to_numeric(
                data[column],
                errors="raise"
            )

        if not np.isfinite(
            data.to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Input contains missing or infinite values."
            )

        for column in ["engine_id", "cycle"]:

            values = data[column].to_numpy()

            if not (
                (values > 0)
                & (values == np.floor(values))
            ).all():

                raise ValueError(
                    f"{column} must contain positive integers."
                )

            data[column] = data[column].astype(int)

        if data.duplicated(
            ["engine_id", "cycle"]
        ).any():

            raise ValueError(
                "Duplicate engine-cycle observations."
            )

        data = data.sort_values(
            ["engine_id", "cycle"]
        ).reset_index(drop=True)

        # Require complete observed history
        for engine_id, engine in data.groupby("engine_id"):

            cycles = engine["cycle"].to_numpy()

            if (
                cycles[0] != 1
                or not np.all(np.diff(cycles) == 1)
            ):

                raise ValueError(
                    f"Engine {engine_id} must have "
                    "consecutive cycles starting at 1."
                )

        return data


    # 3. Construct causal sequences
    def create_sequences(self, data):

        scaled = self.scaler.transform(
            data[self.features]
        ).astype(np.float32)

        X = np.empty(
            (
                len(data),
                self.seq_len,
                len(self.features)
            ),
            dtype=np.float32
        )

        offsets = np.arange(
            -self.seq_len + 1, 1
        )

        for _, engine in data.groupby(
            "engine_id", sort=True
        ):

            indices = engine.index.to_numpy()

            values = scaled[indices]

            positions = np.maximum(
                np.arange(len(values))[:, None]
                + offsets[None, :],
                0
            )

            X[indices] = values[positions]

        return X


    # 4. Predict using all ensemble members
    @torch.inference_mode()
    def predict_ensemble(self, X):

        rul_predictions = []

        failure_predictions = []

        for model in self.models:

            rul_parts = []

            failure_parts = []

            for start in range(
                0, len(X), BATCH_SIZE
            ):

                x = torch.from_numpy(
                    X[start:start + BATCH_SIZE]
                )

                rul, logits, _ = model(x)

                rul_parts.append(
                    rul.numpy().reshape(-1)
                )

                failure_parts.append(
                    torch.sigmoid(logits)
                    .numpy().reshape(-1)
                )

            rul = np.maximum(
                np.concatenate(rul_parts)
                * self.rul_cap,
                0
            )

            scores = np.concatenate(
                failure_parts
            )

            rul_predictions.append(rul)

            failure_predictions.append(scores)

        rul_stack = np.stack(rul_predictions)

        failure_stack = np.stack(
            failure_predictions
        )

        return {
            "Predicted_RUL":
                rul_stack.mean(axis=0),

            "RUL_Disagreement":
                rul_stack.std(axis=0, ddof=1),

            "Failure_Score":
                failure_stack.mean(axis=0),

            "Failure_Disagreement":
                failure_stack.std(axis=0, ddof=1)
        }


    # 5. Complete end-to-end prediction pipeline
    def predict(self, data):

        data = self.validate_input(data)

        X = self.create_sequences(data)

        result = data[
            ["engine_id", "cycle"]
        ].copy()

        ensemble = self.predict_ensemble(X)

        for name, values in ensemble.items():

            result[name] = values

        # Calibrated probability of failure
        result["Failure_Probability"] = (
            self.platt.predict_proba(
                score_to_logit(
                    result["Failure_Score"]
                )
            )[:, 1]
        )

        # Standard and high-sensitivity warnings
        result["Standard_Failure_Flag"] = (
            result["Failure_Score"]
            >= self.thresholds["Default"]
        ).astype(int)

        result["High_Recall_Failure_Flag"] = (
            result["Failure_Score"]
            >= self.thresholds["High_Recall"]
        ).astype(int)

        # Adaptive prediction intervals
        for level in [0.80, 0.90, 0.95]:

            percentage = int(round(level * 100))

            lower, upper = predict_intervals(
                result["Predicted_RUL"].to_numpy(),
                self.interval_config,
                coverage=level,
                method="Adaptive"
            )

            result[
                f"Adaptive_Lower_{percentage}"
            ] = lower

            result[
                f"Adaptive_Upper_{percentage}"
            ] = upper

        result["Lower_RUL"] = (
            result["Adaptive_Lower_90"]
        )

        result["Upper_RUL"] = (
            result["Adaptive_Upper_90"]
        )

        # Isolation Forest anomaly detection
        sensor_values = self.anomaly[
            "scaler"
        ].transform(
            data[self.sensor_features]
        )

        anomaly_scores = -self.anomaly[
            "isolation_forest"
        ].score_samples(sensor_values)

        result["Anomaly_Score"] = anomaly_scores

        result["Anomaly_Normalized"] = (
            anomaly_scores / self.anomaly_threshold
        )

        result["Anomaly_Flag"] = (
            anomaly_scores > self.anomaly_threshold
        ).astype(int)

        # Causal maintenance warning
        result["Maintenance_Warning"] = False

        result["Maintenance_Scheduled"] = False

        result["Maintenance_Due_Cycle"] = np.nan

        for _, engine in result.groupby(
            "engine_id", sort=True
        ):

            flags = get_warning_flags(
                engine,
                self.maintenance_policy
            )

            result.loc[
                engine.index,
                "Maintenance_Warning"
            ] = flags

            warning_positions = np.flatnonzero(flags)

            # Schedule only once, at first warning
            if len(warning_positions) > 0:

                first = warning_positions[0]

                warning_cycle = int(
                    engine["cycle"].iloc[first]
                )

                due_cycle = (
                    warning_cycle
                    + self.preparation_cycles
                )

                scheduled_indices = (
                    engine.index[first:]
                )

                result.loc[
                    scheduled_indices,
                    "Maintenance_Scheduled"
                ] = True

                result.loc[
                    scheduled_indices,
                    "Maintenance_Due_Cycle"
                ] = due_cycle

        return result


    # 6. Latest prediction per engine
    def predict_latest(self, data):

        predictions = self.predict(data)

        return (
            predictions.groupby(
                "engine_id", sort=True
            )
            .tail(1)
            .reset_index(drop=True)
        )


# 7. Verify inference against existing results
def main():

    print("\n========== PREDICTAI INFERENCE ENGINE ==========")

    predictor = PredictAIPredictor()

    print("Ensemble members:", len(predictor.models))

    print("Sequence length:", predictor.seq_len)

    print("Input features:", len(predictor.features))

    print("Device: CPU")

    # No ground-truth labels required
    test = pd.read_csv(
        ROOT / "data" / "processed" /
        "FD001_test.csv"
    )

    predictions = predictor.predict(test)

    print("\n========== INFERENCE RESULTS ==========")

    print("Predicted observations:", len(predictions))

    print(
        "Independent engines:",
        predictions["engine_id"].nunique()
    )

    # Compare software outputs with previous frozen inference
    reference = pd.read_csv(
        ROOT / "results" / "metrics" /
        "FD001_official_test_predictions.csv"
    )

    reference = reference.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        predictions[["engine_id", "cycle"]],
        reference[["engine_id", "cycle"]],
        check_dtype=False
    )

    print("\n========== PREDICTION PARITY TEST ==========")

    columns = [
        "Predicted_RUL",
        "RUL_Disagreement",
        "Failure_Score",
        "Failure_Probability",
        "Adaptive_Lower_80",
        "Adaptive_Upper_80",
        "Adaptive_Lower_90",
        "Adaptive_Upper_90",
        "Adaptive_Lower_95",
        "Adaptive_Upper_95",
        "Anomaly_Score",
        "Anomaly_Normalized"
    ]

    for column in columns:

        actual = predictions[column].to_numpy()

        expected = reference[column].to_numpy()

        error = np.max(
            np.abs(actual - expected)
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=2e-4
        )

        print(
            f"{column}: PASS | "
            f"Max difference: {error:.8f}"
        )

    for column in [
        "Anomaly_Flag",
        "Maintenance_Warning"
    ]:

        np.testing.assert_array_equal(
            predictions[column].to_numpy(),
            reference[column].to_numpy()
        )

        print(f"{column}: PASS")

    # 8. Verify causality on a shortened history
    engine = test[
        test["engine_id"] == 1
    ].sort_values("cycle")

    prefix = engine.iloc[
        :len(engine) // 2
    ]

    prefix_predictions = predictor.predict(prefix)

    full_predictions = predictions[
        predictions["engine_id"] == 1
    ].iloc[:len(prefix)]

    np.testing.assert_allclose(
        prefix_predictions[columns].to_numpy(),
        full_predictions[columns].to_numpy(),
        rtol=1e-5,
        atol=2e-4
    )

    for column in [
        "Maintenance_Warning",
        "Maintenance_Scheduled"
    ]:

        np.testing.assert_array_equal(
            prefix_predictions[column].to_numpy(),
            full_predictions[column].to_numpy()
        )

    print("\nCausal prefix invariance: PASS")

    # 9. Show example latest predictions
    latest = predictions.groupby(
        "engine_id", sort=True
    ).tail(1)

    print("\n========== SAMPLE ENGINE PREDICTIONS ==========")

    print(
        latest[[
            "engine_id",
            "cycle",
            "Predicted_RUL",
            "Failure_Probability",
            "Lower_RUL",
            "Upper_RUL",
            "Anomaly_Normalized",
            "Maintenance_Scheduled"
        ]]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n========== INFERENCE ENGINE READY ==========")


if __name__ == "__main__":
    main()
