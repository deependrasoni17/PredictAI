
import numpy as np
import pandas as pd
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from src.evaluation.metrics import regression_metrics

from src.models.train_classifiers import (
    evaluate as classification_metrics
)


ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

SEEDS = [42, 123, 2026]
EXPERIMENT = "A6_lambda030"
THRESHOLD = 0.5


# 1. Common model evaluation
def evaluate(df, rul, failure):

    actual = df["RUL"].to_numpy()

    endpoint = df["Is_Endpoint"].to_numpy(dtype=bool)

    multi = df["Is_Multi_Endpoint"].to_numpy(dtype=bool)

    critical = actual <= 30

    mask = df["Failure_Mask"].to_numpy(dtype=bool)

    overall = regression_metrics(actual, rul)

    end_metrics = regression_metrics(
        actual[endpoint], rul[endpoint]
    )

    multi_metrics = regression_metrics(
        actual[multi], rul[multi]
    )

    critical_metrics = regression_metrics(
        actual[critical], rul[critical]
    )

    cls = classification_metrics(
        df["Actual_Failure"].to_numpy()[mask].astype(int),
        failure[mask],
        THRESHOLD
    )

    return {
        "MAE": overall["MAE"],
        "RMSE": overall["RMSE"],
        "R2": overall["R2"],

        "Endpoint_MAE": end_metrics["MAE"],
        "Endpoint_RMSE": end_metrics["RMSE"],
        "NASA_Score": end_metrics["NASA_Score"],

        "Multi_Endpoint_RMSE":
            multi_metrics["RMSE"],

        "Near_Failure_RMSE":
            critical_metrics["RMSE"],

        **cls
    }


def main():

    print("\n========== DEEP ENSEMBLE ANALYSIS ==========")

    rul_predictions = []
    failure_predictions = []
    results = []

    metadata = None

    columns = [
        "engine_id",
        "cycle",
        "RUL",
        "Actual_Failure",
        "Failure_Mask",
        "Is_Endpoint",
        "Is_Multi_Endpoint"
    ]

    # 2. Load and align predictions
    for seed in SEEDS:

        prefix = f"FD001_{EXPERIMENT}_seed{seed}"

        df = pd.read_csv(
            METRICS_DIR / f"{prefix}_predictions.csv"
        )

        df = df.sort_values(
            ["engine_id", "cycle"]
        ).reset_index(drop=True)

        assert not df.duplicated(
            ["engine_id", "cycle"]
        ).any()

        if metadata is None:

            metadata = df[columns].copy()

        else:

            pd.testing.assert_frame_equal(
                metadata, df[columns]
            )

        rul = df["Predicted_RUL"].to_numpy()
        failure = df["Failure_Score"].to_numpy()

        assert np.isfinite(rul).all()
        assert np.isfinite(failure).all()

        assert ((failure >= 0) & (failure <= 1)).all()

        rul_predictions.append(rul)
        failure_predictions.append(failure)

        metrics = evaluate(metadata, rul, failure)

        results.append({
            "Model": f"Seed_{seed}",
            **metrics
        })

        print(f"Seed {seed}: {len(df)} observations loaded")

    # 3. Ensemble mean and disagreement
    rul_stack = np.stack(rul_predictions)

    failure_stack = np.stack(failure_predictions)

    rul_mean = rul_stack.mean(axis=0)
    rul_std = rul_stack.std(axis=0, ddof=1)

    failure_mean = failure_stack.mean(axis=0)
    failure_std = failure_stack.std(axis=0, ddof=1)

    metrics = evaluate(
        metadata,
        rul_mean,
        failure_mean
    )

    results.append({
        "Model": "Deep_Ensemble",
        **metrics
    })

    # 4. Save ensemble predictions
    ensemble = metadata.copy()

    for i, seed in enumerate(SEEDS):

        ensemble[f"RUL_Seed_{seed}"] = rul_stack[i]

        ensemble[f"Failure_Seed_{seed}"] = (
            failure_stack[i]
        )

    ensemble["Predicted_RUL"] = rul_mean

    ensemble["RUL_Disagreement"] = rul_std

    ensemble["Failure_Score"] = failure_mean

    ensemble["Failure_Disagreement"] = failure_std

    ensemble["Predicted_Failure"] = (
        failure_mean >= THRESHOLD
    ).astype(int)

    ensemble["Absolute_Error"] = np.abs(
        ensemble["RUL"] - rul_mean
    )

    ensemble.to_csv(
        METRICS_DIR / "FD001_A6_ensemble_predictions.csv",
        index=False
    )

    # 5. Evaluate disagreement vs error
    endpoints = ensemble[
        ensemble["Is_Endpoint"].astype(bool)
    ]

    multi = ensemble[
        ensemble["Is_Multi_Endpoint"].astype(bool)
    ]

    diagnostics = []

    for name, subset in [
        ("All_Observations", ensemble),
        ("Endpoints", endpoints),
        ("Multi_Endpoints", multi)
    ]:

        correlation = subset[
            "RUL_Disagreement"
        ].corr(
            subset["Absolute_Error"],
            method="spearman"
        )

        diagnostics.append({
            "Evaluation_Set": name,
            "Observations": len(subset),

            "Mean_Disagreement":
                subset["RUL_Disagreement"].mean(),

            "Mean_Absolute_Error":
                subset["Absolute_Error"].mean(),

            "Disagreement_Error_Spearman":
                correlation
        })

    diagnostics = pd.DataFrame(diagnostics)

    diagnostics.to_csv(
        METRICS_DIR / "FD001_A6_uncertainty_diagnostics.csv",
        index=False
    )

    # 6. Uncertainty across health stages
    ensemble["Stage"] = np.select(
        [
            ensemble["RUL"] >= 100,
            ensemble["RUL"] > 20
        ],
        [
            "Healthy",
            "Degrading"
        ],
        default="Critical"
    )

    # Exclude padding and actual failure cycle
    stage_data = ensemble[
        (ensemble["cycle"] >= 30)
        & (ensemble["RUL"] > 0)
    ]

    # Equal engine weighting within each stage
    stage_summary = (
        stage_data.groupby(
            ["Stage", "engine_id"]
        )[
            [
                "RUL_Disagreement",
                "Failure_Disagreement",
                "Absolute_Error"
            ]
        ]
        .mean()
        .groupby(level=0)
        .mean()
        .reindex(["Healthy", "Degrading", "Critical"])
    )

    stage_summary.to_csv(
        METRICS_DIR / "FD001_A6_uncertainty_by_stage.csv"
    )

    # 7. Individual engine visualization
    engine = ensemble[
        ensemble["engine_id"] == 1
    ].sort_values("cycle")

    cycles = engine["cycle"].to_numpy()

    mean = engine["Predicted_RUL"].to_numpy()

    std = engine["RUL_Disagreement"].to_numpy()

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 10),
        sharex=True
    )

    axes[0].plot(
        cycles,
        engine["RUL"],
        label="Actual RUL",
        color="black"
    )

    for seed in SEEDS:

        axes[0].plot(
            cycles,
            engine[f"RUL_Seed_{seed}"],
            alpha=0.25,
            label=f"Seed {seed}"
        )

    axes[0].plot(
        cycles,
        mean,
        color="steelblue",
        linewidth=2,
        label="Ensemble RUL"
    )

    axes[0].fill_between(
        cycles,
        np.maximum(mean - std, 0),
        mean + std,
        alpha=0.2,
        color="steelblue",
        label="Mean +/- 1 SD (model disagreement)"
    )

    axes[0].set_ylabel("RUL (cycles)")
    axes[0].set_title("Engine 1 - Ensemble RUL")
    axes[0].legend()

    # Failure scores
    valid = engine["Failure_Mask"].astype(bool)

    for seed in SEEDS:

        axes[1].plot(
            engine.loc[valid, "cycle"],
            engine.loc[valid, f"Failure_Seed_{seed}"],
            alpha=0.3
        )

    axes[1].plot(
        engine.loc[valid, "cycle"],
        engine.loc[valid, "Failure_Score"],
        color="darkorange",
        linewidth=2,
        label="Ensemble failure score"
    )

    axes[1].axhline(
        THRESHOLD,
        color="red",
        linestyle="--",
        label="Initial threshold"
    )

    axes[1].set_xlabel("Operating cycle")
    axes[1].set_ylabel("Failure score")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].legend()

    for ax in axes:
        ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_A6_ensemble_engine1.png",
        dpi=300
    )

    plt.close()

    # 8. Disagreement vs actual error
    plt.figure(figsize=(9, 6))

    plt.scatter(
        multi["RUL_Disagreement"],
        multi["Absolute_Error"],
        alpha=0.7
    )

    plt.xlabel("Model disagreement (cycles)")
    plt.ylabel("Absolute prediction error (cycles)")
    plt.title("Disagreement vs RUL Prediction Error")
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_A6_disagreement_vs_error.png",
        dpi=300
    )

    plt.close()

    # 9. Save model comparison
    comparison = pd.DataFrame(results)

    comparison.to_csv(
        METRICS_DIR / "FD001_A6_ensemble_comparison.csv",
        index=False
    )

    # 10. Save ensemble configuration
    config = {
        "subset": "FD001",
        "experiment": EXPERIMENT,
        "seeds": SEEDS,
        "aggregation": "arithmetic_mean",
        "rul_aggregation": "mean_of_nonnegative_predictions",
        "disagreement": "sample_standard_deviation",
        "threshold": THRESHOLD,
        "probability_calibrated": False,
        "checkpoints": [
            f"models/deep_learning/ablation/"
            f"FD001_{EXPERIMENT}_seed{s}_best.pt"
            for s in SEEDS
        ]
    }

    with open(
        ROOT / "configs/FD001_A6_ensemble.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)

    print("\n========== ENSEMBLE REGRESSION COMPARISON ==========")

    print(
        comparison[[
            "Model",
            "MAE",
            "RMSE",
            "Endpoint_RMSE",
            "Multi_Endpoint_RMSE",
            "NASA_Score",
            "Near_Failure_RMSE"
        ]].round(4).to_string(index=False)
    )

    print("\n========== ENSEMBLE CLASSIFICATION COMPARISON ==========")

    print(
        comparison[[
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1",
            "F2",
            "ROC_AUC",
            "Average_Precision",
            "FN",
            "FP"
        ]].round(4).to_string(index=False)
    )

    print("\n========== UNCERTAINTY DIAGNOSTICS ==========")

    print(diagnostics.round(4).to_string(index=False))

    print("\n========== UNCERTAINTY BY HEALTH STAGE ==========")

    print(stage_summary.round(4).to_string())

    print("\n========== ENSEMBLE ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
