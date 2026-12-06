
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from src.models.train_baselines import load_data


ROOT = Path(__file__).resolve().parents[2]

FIGURE_DIR = ROOT / "results" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"

MODEL_PATH = (
    ROOT / "models" / "ablation" /
    "FD001_LightGBM_Cap125_F2_rolling.joblib"
)

sns.set_theme(style="whitegrid")


def main():

    train, _, config = load_data()

    sensors = config["sensor_columns"]

    print("\n========== STATISTICAL ANALYSIS ==========")

    # 1. Healthy vs near-failure comparison
    healthy = train[train["RUL"] >= 100]
    critical = train[train["RUL"] <= 20]

    print("Healthy observations:", len(healthy))
    print("Near-failure observations:", len(critical))

    # Compare median sensor measurements
    # independently for each engine
    healthy_medians = (
        healthy.groupby("engine_id")[sensors]
        .median()
    )

    critical_medians = (
        critical.groupby("engine_id")[sensors]
        .median()
    )

    common_engines = (
        healthy_medians.index.intersection(
            critical_medians.index
        )
    )

    healthy_medians = healthy_medians.loc[
        common_engines
    ]

    critical_medians = critical_medians.loc[
        common_engines
    ]

    differences = critical_medians - healthy_medians

    train_std = train[sensors].std().replace(
        0, np.nan
    )

    standardized_change = (
        differences.median() / train_std
    )

    comparison = pd.DataFrame({
        "Healthy_Median": healthy_medians.median(),
        "Critical_Median": critical_medians.median(),
        "Median_Paired_Change": differences.median(),
        "Standardized_Change": standardized_change
    })

    comparison["Absolute_Change"] = (
        comparison["Standardized_Change"].abs()
    )

    comparison = comparison.sort_values(
        "Absolute_Change",
        ascending=False
    )

    comparison.to_csv(
        METRICS_DIR / "FD001_sensor_health_comparison.csv"
    )

    print("\nPaired engines:", len(common_engines))

    print("\n========== HEALTHY VS NEAR FAILURE ==========")

    print(comparison.round(5).to_string())

    # 2. Standardized sensor changes
    changes = comparison[
        "Standardized_Change"
    ].sort_values()

    plt.figure(figsize=(12, 8))

    plt.barh(
        changes.index,
        changes.values,
        color=[
            "indianred" if v < 0 else "steelblue"
            for v in changes
        ]
    )

    plt.axvline(0, color="black")
    plt.xlabel("Median Change / Training Standard Deviation")
    plt.title("Sensor Changes from Healthy to Near Failure")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_sensor_health_comparison.png",
        dpi=300
    )

    plt.close()

    # 3. Load best cross-validation model
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    features = artifact["features"]

    # LightGBM gain-based importance
    importance = model.booster_.feature_importance(
        importance_type="gain"
    )

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    })

    importance_df["Importance_Percentage"] = (
        100 * importance_df["Importance"]
        / importance_df["Importance"].sum()
    )

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    importance_df.to_csv(
        METRICS_DIR / "FD001_feature_importance.csv",
        index=False
    )

    print("\n========== TOP 20 IMPORTANT FEATURES ==========")

    print(
        importance_df.head(20)
        .round(4)
        .to_string(index=False)
    )

    # 4. Top feature importance plot
    top_features = importance_df.head(20)

    plt.figure(figsize=(12, 9))

    sns.barplot(
        data=top_features,
        x="Importance_Percentage",
        y="Feature",
        color="steelblue"
    )

    plt.title("LightGBM - Top 20 Features by Gain")
    plt.xlabel("Relative Gain Importance (%)")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_feature_importance.png",
        dpi=300
    )

    plt.close()

    # 5. Aggregate importance by sensor
    importance_df["Source"] = (
        importance_df["Feature"]
        .str.extract(r"^(sensor_\d+)")[0]
        .fillna(importance_df["Feature"])
    )

    sensor_importance = (
        importance_df.groupby("Source")[
            "Importance_Percentage"
        ]
        .sum()
        .sort_values(ascending=False)
    )

    sensor_importance.to_csv(
        METRICS_DIR / "FD001_sensor_importance.csv"
    )

    print("\n========== AGGREGATED SENSOR IMPORTANCE ==========")

    print(sensor_importance.round(4).to_string())

    plt.figure(figsize=(12, 8))

    sensor_importance.sort_values().plot(
        kind="barh",
        color="steelblue"
    )

    plt.title("LightGBM - Aggregated Sensor Importance")
    plt.xlabel("Relative Gain Importance (%)")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_sensor_importance.png",
        dpi=300
    )

    plt.close()

    print("\n========== STATISTICAL ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
