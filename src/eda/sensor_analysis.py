
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from src.data.load_data import load_dataset
from src.data.create_targets import create_rul_target


ROOT = Path(__file__).resolve().parents[2]

FIGURE_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

sns.set_theme(style="whitegrid")


def main():

    raw_train, _, _ = load_dataset("FD001")

    with open(ROOT / "configs/FD001_preprocessing.json") as f:
        config = json.load(f)

    # Use training engines only
    train = raw_train[
        raw_train["engine_id"].isin(
            config["train_engine_ids"]
        )
    ].copy()

    train = create_rul_target(train)

    sensors = [
        f"sensor_{i}" for i in range(1, 22)
    ]

    print("\n========== SENSOR ANALYSIS ==========")
    print("Training engines:", train["engine_id"].nunique())

    # 1. Sensor statistics
    records = []

    for sensor in sensors:

        values = train[sensor]
        constant = values.nunique() <= 1

        records.append({
            "Sensor": sensor,
            "Mean": values.mean(),
            "Std": values.std(),
            "Variance": values.var(),
            "Minimum": values.min(),
            "Maximum": values.max(),
            "Unique_Values": values.nunique(),
            "Constant": constant,

            "Pearson_RUL": (
                np.nan if constant else
                values.corr(train["RUL"])
            ),

            "Spearman_RUL": (
                np.nan if constant else
                values.corr(
                    train["RUL"],
                    method="spearman"
                )
            )
        })

    stats = pd.DataFrame(records)

    stats["Abs_Pearson"] = (
        stats["Pearson_RUL"].abs()
    )

    stats = stats.sort_values(
        "Abs_Pearson",
        ascending=False
    )

    stats.to_csv(
        METRICS_DIR / "FD001_sensor_statistics.csv",
        index=False
    )

    print("\n========== CONSTANT SENSORS ==========")

    print(
        stats.loc[
            stats["Constant"], "Sensor"
        ].tolist()
    )

    print("\n========== SENSOR CORRELATIONS ==========")

    print(
        stats[
            ["Sensor", "Pearson_RUL",
             "Spearman_RUL"]
        ].round(4).to_string(index=False)
    )

    # 2. Sensor degradation plots
    fig, axes = plt.subplots(
        7, 3, figsize=(18, 24)
    )

    axes = axes.flatten()

    engines = sorted(
        train["engine_id"].unique()
    )[:5]

    for ax, sensor in zip(axes, sensors):

        for engine_id in engines:

            data = train[
                train["engine_id"] == engine_id
            ].sort_values("cycle")

            ax.plot(
                data["cycle"],
                data[sensor],
                label=f"Engine {engine_id}",
                alpha=0.8
            )

        ax.set_title(sensor)
        ax.set_xlabel("Operating Cycle")
        ax.set_ylabel("Sensor Value")

    axes[0].legend(fontsize=8)

    fig.suptitle(
        "FD001 - Sensor Degradation Patterns",
        fontsize=20
    )

    plt.tight_layout(rect=[0, 0, 1, 0.98])

    plt.savefig(
        FIGURE_DIR / "FD001_sensor_degradation.png",
        dpi=200
    )

    plt.close()

    # 3. Correlation with RUL
    correlations = (
        stats.dropna(subset=["Pearson_RUL"])
        .set_index("Sensor")
    )

    correlations[
        ["Pearson_RUL", "Spearman_RUL"]
    ].plot(
        kind="barh",
        figsize=(12, 9)
    )

    plt.title("Sensor Correlation with Remaining Useful Life")
    plt.xlabel("Correlation Coefficient")
    plt.axvline(0, color="black")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_sensor_RUL_correlation.png",
        dpi=300
    )

    plt.close()

    # 4. Sensor correlation matrix
    active_sensors = stats.loc[
        ~stats["Constant"], "Sensor"
    ].tolist()

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        train[active_sensors].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1
    )

    plt.title("FD001 - Sensor Correlation Matrix")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_sensor_correlation_matrix.png",
        dpi=300
    )

    plt.close()

    print("\n========== SENSOR ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
