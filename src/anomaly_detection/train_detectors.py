
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from torch.utils.data import DataLoader, TensorDataset

from src.models.deep_learning.train import set_seed


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "anomaly_detection"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
HEALTHY_RUL = 100
FAILURE_HORIZON = 20

THRESHOLD_QUANTILE = 0.95

EPOCHS = 30
BATCH_SIZE = 128
LATENT_DIM = 4

STAGES = ["Healthy", "Degrading", "Critical"]


# 1. Autoencoder architecture
class SensorAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim=15,
        latent_dim=4
    ):

        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, latent_dim)
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.GELU(),
            nn.Linear(16, 32),
            nn.GELU(),
            nn.Linear(32, input_dim)
        )

    def forward(self, x):

        latent = self.encoder(x)

        reconstructed = self.decoder(latent)

        return reconstructed


# 2. Train autoencoder on healthy observations
def train_autoencoder(X_train):

    set_seed(SEED)

    model = SensorAutoencoder(
        input_dim=X_train.shape[1],
        latent_dim=LATENT_DIM
    )

    dataset = TensorDataset(
        torch.from_numpy(
            X_train.astype(np.float32)
        )
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    criterion = nn.MSELoss()

    history = []

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for (x,) in loader:

            optimizer.zero_grad()

            reconstructed = model(x)

            loss = criterion(reconstructed, x)

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item() * len(x)
            )

            total_samples += len(x)

        epoch_loss = total_loss / total_samples

        history.append({
            "Epoch": epoch,
            "Training_Loss": epoch_loss
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Reconstruction Loss: "
            f"{epoch_loss:.6f}"
        )

    model.eval()

    return model, pd.DataFrame(history)


# 3. Autoencoder anomaly score
@torch.no_grad()
def autoencoder_scores(model, X):

    model.eval()

    scores = []

    for start in range(0, len(X), 512):

        x = torch.from_numpy(
            X[start:start + 512]
            .astype(np.float32)
        )

        reconstructed = model(x)

        error = (
            (x - reconstructed) ** 2
        ).mean(dim=1)

        scores.append(
            error.cpu().numpy()
        )

    return np.concatenate(scores)


# 4. PCA reconstruction error
def pca_scores(model, X):

    transformed = model.transform(X)

    reconstructed = model.inverse_transform(
        transformed
    )

    return np.mean(
        (X - reconstructed) ** 2,
        axis=1
    )


# 5. Determine health stage
def get_health_stage(rul):

    return np.select(
        [
            rul >= HEALTHY_RUL,
            rul > FAILURE_HORIZON
        ],
        [
            "Healthy",
            "Degrading"
        ],
        default="Critical"
    )


# 6. Evaluate detector
def evaluate_detector(
    data,
    scores,
    threshold,
    model_name
):

    flags = scores > threshold

    stages = data["Stage"].to_numpy()

    healthy = stages == "Healthy"
    critical = stages == "Critical"
    degrading = stages == "Degrading"

    # Proxy evaluation:
    # distinguish healthy and critical observations
    evaluation_mask = healthy | critical

    labels = critical[evaluation_mask].astype(int)

    predictions = scores[evaluation_mask]

    result = {
        "Model": model_name,

        "Threshold": float(threshold),

        "ROC_AUC_Healthy_vs_Critical":
            roc_auc_score(labels, predictions),

        "AP_Healthy_vs_Critical":
            average_precision_score(
                labels, predictions
            ),

        "Healthy_Alarm_Rate":
            flags[healthy].mean(),

        "Degrading_Alarm_Rate":
            flags[degrading].mean(),

        "Critical_Detection_Rate":
            flags[critical].mean()
    }

    return result, flags


# 7. Main anomaly detection pipeline
def main():

    print("\n========== ANOMALY DETECTION ==========")

    set_seed(SEED)
    torch.set_num_threads(2)

    with open(
        ROOT / "configs/FD001_features.json"
    ) as f:

        feature_config = json.load(f)

    features = feature_config["sensor_columns"]

    assert len(features) == 15

    train = pd.read_csv(
        DATA_DIR / "FD001_train.csv"
    )

    val = pd.read_csv(
        DATA_DIR / "FD001_val.csv"
    )

    train = train[train["RUL"] > 0].copy()

    val = val[val["RUL"] > 0].copy()

    val = val.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    val["Stage"] = get_health_stage(
        val["RUL"].to_numpy()
    )

    # 8. Grouped detector train/calibration split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=SEED
    )

    fit_idx, calibration_idx = next(
        splitter.split(
            train,
            groups=train["engine_id"]
        )
    )

    fit_data = train.iloc[fit_idx].copy()

    calibration_data = train.iloc[
        calibration_idx
    ].copy()

    fit_engines = set(fit_data["engine_id"])

    calibration_engines = set(
        calibration_data["engine_id"]
    )

    validation_engines = set(val["engine_id"])

    assert fit_engines.isdisjoint(
        calibration_engines
    )

    assert fit_engines.isdisjoint(
        validation_engines
    )

    assert calibration_engines.isdisjoint(
        validation_engines
    )

    # Retain only healthy observations
    fit_healthy = fit_data[
        fit_data["RUL"] >= HEALTHY_RUL
    ].copy()

    calibration_healthy = calibration_data[
        calibration_data["RUL"] >= HEALTHY_RUL
    ].copy()

    assert len(fit_healthy) > 0
    assert len(calibration_healthy) > 0

    print("Sensor features:", len(features))
    print("Detector training engines:", len(fit_engines))

    print(
        "Threshold calibration engines:",
        len(calibration_engines)
    )

    print(
        "Validation engines:",
        len(validation_engines)
    )

    print(
        "Healthy training observations:",
        len(fit_healthy)
    )

    print(
        "Healthy calibration observations:",
        len(calibration_healthy)
    )

    print("Validation observations:", len(val))

    print("\nValidation health stages:")

    print(
        val["Stage"].value_counts().to_string()
    )

    # 9. Fit scaler on healthy training data only
    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        fit_healthy[features]
    )

    X_calibration = scaler.transform(
        calibration_healthy[features]
    )

    X_val = scaler.transform(
        val[features]
    )

    for X in [
        X_train, X_calibration, X_val
    ]:
        assert np.isfinite(X).all()

    # 10. Isolation Forest
    print("\n========== ISOLATION FOREST ==========")

    isolation_forest = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=SEED,
        n_jobs=2
    )

    isolation_forest.fit(X_train)

    # Larger values indicate greater abnormality
    if_calibration = (
        -isolation_forest.score_samples(
            X_calibration
        )
    )

    if_val = (
        -isolation_forest.score_samples(X_val)
    )

    print("Isolation Forest training completed.")

    # 11. PCA-based anomaly detector
    print("\n========== PCA DETECTOR ==========")

    pca = PCA(
        n_components=0.95,
        svd_solver="full"
    )

    pca.fit(X_train)

    pca_calibration = pca_scores(
        pca, X_calibration
    )

    pca_val = pca_scores(pca, X_val)

    print("Original dimensions:", X_train.shape[1])

    print("Principal components:", pca.n_components_)

    print(
        "Explained variance:",
        round(
            pca.explained_variance_ratio_.sum(),
            6
        )
    )

    # 12. Deep autoencoder
    print("\n========== AUTOENCODER ==========")

    autoencoder, history = train_autoencoder(
        X_train
    )

    ae_calibration = autoencoder_scores(
        autoencoder, X_calibration
    )

    ae_val = autoencoder_scores(
        autoencoder, X_val
    )

    history.to_csv(
        METRICS_DIR /
        "FD001_autoencoder_history.csv",
        index=False
    )

    # 13. Calibrate thresholds and evaluate
    detectors = {
        "IsolationForest": (
            if_calibration, if_val
        ),

        "PCA": (
            pca_calibration, pca_val
        ),

        "Autoencoder": (
            ae_calibration, ae_val
        )
    }

    results = []
    stage_results = []

    thresholds = {}

    predictions = val[
        ["engine_id", "cycle", "RUL", "Stage"]
    ].copy()

    for name, (cal_scores, val_scores) in (
        detectors.items()
    ):

        assert np.isfinite(cal_scores).all()
        assert np.isfinite(val_scores).all()

        threshold = float(
            np.quantile(
                cal_scores,
                THRESHOLD_QUANTILE,
                method="higher"
            )
        )

        assert threshold > 0

        thresholds[name] = threshold

        result, flags = evaluate_detector(
            val,
            val_scores,
            threshold,
            name
        )

        result["Calibration_Alarm_Rate"] = (
            cal_scores > threshold
        ).mean()

        results.append(result)

        predictions[f"{name}_Score"] = val_scores

        predictions[f"{name}_Normalized"] = (
            val_scores / threshold
        )

        predictions[f"{name}_Anomaly"] = (
            flags.astype(int)
        )

        # Health-stage analysis
        for stage in STAGES:

            mask = (
                val["Stage"].to_numpy() == stage
            )

            subset = predictions.loc[mask].copy()

            engine_alarm_rates = (
                subset.groupby("engine_id")[
                    f"{name}_Anomaly"
                ].mean()
            )

            stage_results.append({
                "Model": name,
                "Stage": stage,
                "Observations": int(mask.sum()),
                "Engines": len(engine_alarm_rates),

                "Mean_Score":
                    val_scores[mask].mean(),

                "Median_Normalized_Score":
                    np.median(
                        val_scores[mask] / threshold
                    ),

                "Alarm_Rate":
                    flags[mask].mean(),

                "Engine_Weighted_Alarm_Rate":
                    engine_alarm_rates.mean()
            })

    comparison = pd.DataFrame(results)

    stage_summary = pd.DataFrame(stage_results)

    comparison.to_csv(
        METRICS_DIR /
        "FD001_anomaly_comparison.csv",
        index=False
    )

    stage_summary.to_csv(
        METRICS_DIR /
        "FD001_anomaly_by_stage.csv",
        index=False
    )

    predictions.to_csv(
        METRICS_DIR /
        "FD001_anomaly_predictions.csv",
        index=False
    )

    # 14. Save trained detector artifacts
    joblib.dump(
        {
            "scaler": scaler,
            "features": features,
            "isolation_forest": isolation_forest,
            "pca": pca,
            "thresholds": thresholds
        },

        MODEL_DIR /
        "FD001_anomaly_detectors.joblib"
    )

    torch.save(
        {
            "model_state_dict":
                autoencoder.state_dict(),

            "input_dim": len(features),
            "latent_dim": LATENT_DIM,
            "features": features,

            "threshold":
                thresholds["Autoencoder"]
        },

        MODEL_DIR /
        "FD001_autoencoder.pt"
    )

    # 15. Autoencoder training curve
    plt.figure(figsize=(9, 6))

    plt.plot(
        history["Epoch"],
        history["Training_Loss"],
        color="steelblue"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction MSE")

    plt.title(
        "Autoencoder - Healthy Sensor Training"
    )

    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_autoencoder_training.png",
        dpi=300
    )

    plt.close()

    # 16. Anomaly scores across degradation stages
    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6)
    )

    for ax, name in zip(axes, detectors):

        sns.boxplot(
            data=predictions,
            x="Stage",
            y=f"{name}_Normalized",
            order=STAGES,
            showfliers=False,
            ax=ax
        )

        ax.axhline(
            1.0,
            color="red",
            linestyle="--",
            label="Anomaly threshold"
        )

        ax.set_title(name)

        ax.set_ylabel(
            "Score / calibration threshold"
        )

        ax.set_yscale("symlog", linthresh=1)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        "FD001_anomaly_stage_comparison.png",
        dpi=300
    )

    plt.close(fig)

    # 17. Stage-specific alarm rates
    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=stage_summary,
        x="Stage",
        y="Alarm_Rate",
        hue="Model",
        order=STAGES
    )

    plt.ylabel("Fraction flagged as anomalous")
    plt.ylim(0, 1.05)
    plt.title("Anomaly Detection by Health Stage")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_anomaly_detection_rates.png",
        dpi=300
    )

    plt.close()

    # 18. Individual engine trajectory
    engine = predictions[
        predictions["engine_id"] == 1
    ].sort_values("cycle")

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 11),
        sharex=True
    )

    critical_start = engine.loc[
        engine["RUL"] <= FAILURE_HORIZON,
        "cycle"
    ].min()

    for ax, name in zip(axes, detectors):

        ax.plot(
            engine["cycle"],
            engine[f"{name}_Normalized"],
            label="Anomaly score"
        )

        ax.axhline(
            1,
            color="red",
            linestyle="--",
            label="Threshold"
        )

        ax.axvspan(
            critical_start,
            engine["cycle"].max() + 1,
            color="red",
            alpha=0.08,
            label="Critical stage"
        )

        ax.set_title(name)

        ax.set_ylabel("Normalized score")

        ax.set_yscale(
            "symlog",
            linthresh=1
        )

        ax.legend()
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Operating cycle")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        "FD001_engine1_anomaly_trajectory.png",
        dpi=300
    )

    plt.close(fig)

    # 19. Save experimental configuration
    config = {
        "subset": "FD001",
        "seed": SEED,
        "features": features,
        "healthy_rul_min": HEALTHY_RUL,
        "failure_horizon": FAILURE_HORIZON,

        "threshold_quantile":
            THRESHOLD_QUANTILE,

        "thresholds": thresholds,

        "threshold_rule":
            "score_strictly_greater_than_threshold",

        "fit_engine_ids":
            sorted(map(int, fit_engines)),

        "calibration_engine_ids":
            sorted(map(int, calibration_engines)),

        "validation_engine_ids":
            sorted(map(int, validation_engines)),

        "autoencoder_epochs": EPOCHS,
        "autoencoder_latent_dim": LATENT_DIM,

        "pca_components":
            int(pca.n_components_),

        "selected_detector": None
    }

    with open(
        ROOT / "configs/FD001_anomaly.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)

    # 20. Final results
    print("\n========== ANOMALY DETECTOR COMPARISON ==========")

    print(
        comparison.round(6)
        .to_string(index=False)
    )

    print("\n========== ANOMALY SCORES BY HEALTH STAGE ==========")

    print(
        stage_summary.round(6)
        .to_string(index=False)
    )

    print("\n========== MODEL THRESHOLDS ==========")

    for name, threshold in thresholds.items():

        print(f"{name}: {threshold:.6f}")

    print("\n========== DATA VERIFICATION ==========")

    print("Training engines:", len(fit_engines))

    print(
        "Calibration engines:",
        len(calibration_engines)
    )

    print(
        "Validation engines:",
        len(validation_engines)
    )

    print("Engine overlap: False")
    print("Official test accessed: False")

    print("\n========== ANOMALY DETECTION COMPLETED ==========")


if __name__ == "__main__":
    main()
