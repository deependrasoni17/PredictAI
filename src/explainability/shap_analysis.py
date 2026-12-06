
import joblib
import shap
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from src.models.train_baselines import load_data
from src.models.tune_models import get_cutoff_indices


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "models" / "ablation" /
    "FD001_LightGBM_Cap125_F2_rolling.joblib"
)

METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"


def main():

    print("\n========== SHAP ANALYSIS ==========")

    _, val, _ = load_data()

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    features = artifact["features"]

    # Use the same 60 validation cutoffs
    indices = get_cutoff_indices(val)

    samples = val.loc[indices].copy()

    X = samples[features]

    print("Model: LightGBM Cap125 F2")
    print("Features:", len(features))
    print("Explanation samples:", len(X))

    # Calculate SHAP values
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw"
    )

    explanation = explainer(X)

    values = np.asarray(explanation.values)
    predictions = model.predict(X)

    assert values.shape == X.shape
    assert np.isfinite(values).all()

    # Verify SHAP additivity
    base_values = np.asarray(
        explanation.base_values
    ).reshape(-1)

    reconstructed = (
        base_values + values.sum(axis=1)
    )

    max_error = np.max(
        np.abs(predictions - reconstructed)
    )

    assert np.allclose(
        predictions,
        reconstructed,
        atol=1e-4,
        rtol=1e-5
    )

    print("SHAP shape:", values.shape)
    print("Maximum additivity error:", max_error)

    # 1. Global feature importance
    importance = pd.DataFrame({
        "Feature": features,
        "Mean_Abs_SHAP": np.abs(values).mean(axis=0),
        "Mean_SHAP": values.mean(axis=0)
    })

    importance = importance.sort_values(
        "Mean_Abs_SHAP",
        ascending=False
    )

    importance.to_csv(
        METRICS_DIR / "FD001_SHAP_importance.csv",
        index=False
    )

    print("\n========== TOP 15 SHAP FEATURES ==========")

    print(
        importance.head(15)
        .round(5)
        .to_string(index=False)
    )

    # 2. Global importance bar plot
    shap.plots.bar(
        explanation,
        max_display=20,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_SHAP_global.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # 3. Beeswarm plot
    shap.plots.beeswarm(
        explanation,
        max_display=20,
        show=False
    )

    plt.savefig(
        FIGURE_DIR / "FD001_SHAP_beeswarm.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # 4. Aggregate attribution by source sensor
    importance["Source"] = (
        importance["Feature"]
        .str.extract(r"^(sensor_\d+)")[0]
        .fillna(importance["Feature"])
    )

    # Sum mean absolute SHAP across
    # raw and engineered features
    sensor_importance = (
        importance.groupby("Source")["Mean_Abs_SHAP"]
        .sum()
        .sort_values(ascending=False)
    )

    sensor_importance.to_csv(
        METRICS_DIR / "FD001_SHAP_sensor_importance.csv"
    )

    print("\n========== SENSOR SHAP IMPORTANCE ==========")

    print(sensor_importance.round(5).to_string())

    plt.figure(figsize=(10, 8))

    sensor_importance.sort_values().plot(
        kind="barh",
        color="steelblue"
    )

    plt.xlabel("Sum of mean absolute SHAP values")
    plt.title("Aggregated Sensor SHAP Importance")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_SHAP_sensor_importance.png",
        dpi=300
    )

    plt.close()

    # 5. Individual near-failure explanation
    i = int(
        np.argmin(samples["RUL"].to_numpy())
    )

    engine = samples.iloc[i]

    print("\n========== INDIVIDUAL EXPLANATION ==========")

    print("Engine ID:", int(engine["engine_id"]))
    print("Cycle:", int(engine["cycle"]))
    print("Actual RUL:", engine["RUL"])
    print("Raw predicted RUL:", predictions[i])
    print("Baseline RUL:", base_values[i])

    shap.plots.waterfall(
        explanation[i],
        max_display=15,
        show=False
    )

    plt.savefig(
        FIGURE_DIR / "FD001_SHAP_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    # 6. Save individual contributions
    local = pd.DataFrame({
        "Feature": features,
        "Feature_Value": X.iloc[i].to_numpy(),
        "SHAP_Value": values[i]
    })

    local["Absolute_SHAP"] = (
        local["SHAP_Value"].abs()
    )

    local = local.sort_values(
        "Absolute_SHAP",
        ascending=False
    )

    local.to_csv(
        METRICS_DIR / "FD001_SHAP_local_explanation.csv",
        index=False
    )

    print(local.head(10).round(5).to_string(index=False))

    print("\n========== SHAP ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
