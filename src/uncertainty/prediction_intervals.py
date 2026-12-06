
import json
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

LEVELS = [0.80, 0.90, 0.95]

GROUPS = ["Low", "Medium", "High"]

MIN_SAMPLES = 30
MIN_ENGINES = 15


# 1. Predicted RUL groups
def get_rul_group(predictions):

    predictions = np.asarray(predictions)

    return np.select(
        [
            predictions <= 30,
            predictions <= 70
        ],
        [
            "Low",
            "Medium"
        ],
        default="High"
    )


# 2. Estimate empirical residual quantiles
def fit_intervals(calibration):

    calibration = calibration.copy()

    calibration["Residual"] = np.abs(
        calibration["RUL"]
        - calibration["Predicted_RUL"]
    )

    calibration["RUL_Group"] = get_rul_group(
        calibration["Predicted_RUL"]
    )

    config = {
        "subset": "FD001",
        "experiment": "A6_lambda030",
        "fit_data": "grouped_oof_multi_endpoints",
        "coverage_levels": LEVELS,
        "group_boundaries": [30, 70],
        "min_samples": MIN_SAMPLES,
        "min_engines": MIN_ENGINES,
        "global": {},
        "adaptive": {}
    }

    rows = []

    for level in LEVELS:

        key = str(int(level * 100))

        global_q = float(
            np.quantile(
                calibration["Residual"],
                level,
                method="higher"
            )
        )

        config["global"][key] = global_q

        config["adaptive"][key] = {}

        rows.append({
            "Coverage": level,
            "Method": "Global",
            "Group": "All",
            "Samples": len(calibration),
            "Engines": calibration["engine_id"].nunique(),
            "Residual_Quantile": global_q,
            "Fallback": False
        })

        for group in GROUPS:

            subset = calibration[
                calibration["RUL_Group"] == group
            ]

            n_samples = len(subset)

            n_engines = subset[
                "engine_id"
            ].nunique()

            fallback = (
                n_samples < MIN_SAMPLES
                or n_engines < MIN_ENGINES
            )

            if fallback:

                q = global_q

            else:

                q = float(
                    np.quantile(
                        subset["Residual"],
                        level,
                        method="higher"
                    )
                )

            config["adaptive"][key][group] = q

            rows.append({
                "Coverage": level,
                "Method": "Adaptive",
                "Group": group,
                "Samples": n_samples,
                "Engines": n_engines,
                "Residual_Quantile": q,
                "Fallback": fallback
            })

    return config, pd.DataFrame(rows)


# 3. Apply intervals without actual RUL
def predict_intervals(
    predictions,
    config,
    coverage=0.90,
    method="Adaptive"
):

    predictions = np.maximum(
        np.asarray(predictions, dtype=float), 0
    )

    key = str(int(round(coverage * 100)))

    if method == "Global":

        q = config["global"][key]

    elif method == "Adaptive":

        groups = get_rul_group(predictions)

        q = np.asarray([
            config["adaptive"][key][g]
            for g in groups
        ])

    else:

        raise ValueError(
            f"Unknown interval method: {method}"
        )

    lower = np.maximum(
        predictions - q, 0
    )

    upper = predictions + q

    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()

    assert (lower <= predictions).all()
    assert (upper >= predictions).all()

    return lower, upper


# 4. Evaluate prediction intervals
def evaluate_intervals(
    actual,
    lower,
    upper,
    coverage
):

    actual = np.asarray(actual)
    lower = np.asarray(lower)
    upper = np.asarray(upper)

    covered = (
        (actual >= lower)
        & (actual <= upper)
    )

    width = upper - lower

    alpha = 1 - coverage

    # Penalize wide intervals and observations
    # outside the predicted interval
    interval_score = (
        width
        + (2 / alpha)
        * np.maximum(lower - actual, 0)
        + (2 / alpha)
        * np.maximum(actual - upper, 0)
    )

    return {
        "Observations": len(actual),

        "Empirical_Coverage":
            float(covered.mean()),

        "Coverage_Gap":
            float(covered.mean() - coverage),

        "Mean_Width":
            float(width.mean()),

        "Median_Width":
            float(np.median(width)),

        "Below_Lower":
            int((actual < lower).sum()),

        "Above_Upper":
            int((actual > upper).sum()),

        "Mean_Interval_Score":
            float(interval_score.mean())
    }


# 5. Main uncertainty pipeline
def main():

    print("\n========== RUL PREDICTION INTERVALS ==========")

    oof = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_oof_predictions.csv"
    )

    val = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_calibrated_predictions.csv"
    )

    assert set(oof["engine_id"]).isdisjoint(
        set(val["engine_id"])
    )

    assert not oof.duplicated(
        ["engine_id", "cycle"]
    ).any()

    assert not val.duplicated(
        ["engine_id", "cycle"]
    ).any()

    # Fit intervals using OOF lifecycle cutoffs
    calibration = oof[
        oof["Is_Multi_Endpoint"].astype(bool)
    ].copy()

    assert len(calibration) == 240

    assert calibration["engine_id"].nunique() == 80

    assert len(val) == 4070

    print("Calibration observations:", len(calibration))

    print(
        "Calibration engines:",
        calibration["engine_id"].nunique()
    )

    print(
        "Validation engines:",
        val["engine_id"].nunique()
    )

    # Residual quantiles
    config, quantiles = fit_intervals(calibration)

    quantiles.to_csv(
        METRICS_DIR /
        "FD001_A6_interval_quantiles.csv",
        index=False
    )

    print("\n========== RESIDUAL QUANTILES ==========")

    print(
        quantiles.round(4)
        .to_string(index=False)
    )

    # 6. Independent-from-fitting validation sets
    evaluation_sets = {
        "All": np.ones(len(val), dtype=bool),

        "Endpoints":
            val["Is_Endpoint"].to_numpy(dtype=bool),

        "Multi_Endpoints":
            val["Is_Multi_Endpoint"].to_numpy(dtype=bool),

        "Near_Failure":
            val["RUL"].to_numpy() <= 30,

        "Healthy":
            val["RUL"].to_numpy() >= 100
    }

    actual = val["RUL"].to_numpy()

    predictions = val[
        "Predicted_RUL"
    ].to_numpy()

    results = []

    for method in ["Global", "Adaptive"]:

        for level in LEVELS:

            percentage = int(round(level * 100))

            lower, upper = predict_intervals(
                predictions,
                config,
                coverage=level,
                method=method
            )

            # Save bounds for dashboard and evaluation
            val[
                f"{method}_Lower_{percentage}"
            ] = lower

            val[
                f"{method}_Upper_{percentage}"
            ] = upper

            val[
                f"{method}_Covered_{percentage}"
            ] = (
                (actual >= lower)
                & (actual <= upper)
            )

            for name, mask in evaluation_sets.items():

                metrics = evaluate_intervals(
                    actual[mask],
                    lower[mask],
                    upper[mask],
                    level
                )

                results.append({
                    "Method": method,
                    "Nominal_Coverage": level,
                    "Evaluation_Set": name,
                    **metrics
                })

    results = pd.DataFrame(results)

    results.to_csv(
        METRICS_DIR /
        "FD001_A6_interval_comparison.csv",
        index=False
    )

    val.to_csv(
        METRICS_DIR /
        "FD001_A6_interval_predictions.csv",
        index=False
    )

    with open(
        ROOT / "configs/FD001_A6_intervals.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)

    # 7. Coverage comparison
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 6)
    )

    for ax, name in zip(
        axes,
        ["Endpoints", "Multi_Endpoints"]
    ):

        ax.plot(
            [0.75, 1],
            [0.75, 1],
            color="black",
            linestyle="--",
            label="Ideal coverage"
        )

        for method in ["Global", "Adaptive"]:

            subset = results[
                (results["Method"] == method)
                & (results["Evaluation_Set"] == name)
            ].sort_values("Nominal_Coverage")

            ax.plot(
                subset["Nominal_Coverage"],
                subset["Empirical_Coverage"],
                marker="o",
                label=method
            )

        ax.set_title(name)
        ax.set_xlabel("Nominal coverage")
        ax.set_ylabel("Empirical coverage")
        ax.set_xlim(0.75, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend()
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        "FD001_A6_interval_coverage.png",
        dpi=300
    )

    plt.close(fig)

    # 8. Coverage-width trade-off
    plt.figure(figsize=(9, 6))

    for method in ["Global", "Adaptive"]:

        subset = results[
            (results["Method"] == method)
            & (
                results["Evaluation_Set"]
                == "Multi_Endpoints"
            )
        ].sort_values("Nominal_Coverage")

        plt.plot(
            subset["Mean_Width"],
            subset["Empirical_Coverage"],
            marker="o",
            label=method
        )

        for _, row in subset.iterrows():

            plt.annotate(
                f"{row['Nominal_Coverage']:.0%}",
                (
                    row["Mean_Width"],
                    row["Empirical_Coverage"]
                ),
                xytext=(4, 6),
                textcoords="offset points"
            )

    plt.xlabel("Mean interval width (cycles)")
    plt.ylabel("Empirical coverage")
    plt.title("Prediction Interval Coverage-Width Trade-off")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_interval_tradeoff.png",
        dpi=300
    )

    plt.close()

    # 9. Individual engine interval visualization
    engine = val[
        val["engine_id"] == 1
    ].sort_values("cycle")

    assert len(engine) > 0

    cycles = engine["cycle"].to_numpy()

    plt.figure(figsize=(14, 7))

    for percentage, opacity in [
        (95, 0.12),
        (90, 0.17),
        (80, 0.23)
    ]:

        plt.fill_between(
            cycles,
            engine[f"Adaptive_Lower_{percentage}"],
            engine[f"Adaptive_Upper_{percentage}"],
            color="steelblue",
            alpha=opacity,
            label=f"{percentage}% nominal interval"
        )

    plt.plot(
        cycles,
        engine["RUL"],
        color="black",
        linewidth=2,
        label="Actual RUL"
    )

    plt.plot(
        cycles,
        engine["Predicted_RUL"],
        color="steelblue",
        linewidth=2,
        label="Predicted RUL"
    )

    plt.xlabel("Operating cycle")
    plt.ylabel("Remaining Useful Life")
    plt.title("Engine 1 - Empirical RUL Prediction Intervals")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_engine1_prediction_intervals.png",
        dpi=300
    )

    plt.close()

    # 10. Final comparison
    columns = [
        "Method",
        "Nominal_Coverage",
        "Observations",
        "Empirical_Coverage",
        "Mean_Width",
        "Below_Lower",
        "Above_Upper",
        "Mean_Interval_Score"
    ]

    for name in evaluation_sets:

        print(
            f"\n========== {name.upper()} "
            "INTERVAL RESULTS =========="
        )

        print(
            results[
                results["Evaluation_Set"] == name
            ][columns]
            .round(4)
            .to_string(index=False)
        )

    # 11. Individual prediction example
    example = val[
        (val["engine_id"] == 1)
        & (val["cycle"] == 182)
    ]

    assert len(example) == 1

    print("\n========== INDIVIDUAL ENGINE INTERVAL ==========")

    print(
        example[[
            "engine_id",
            "cycle",
            "RUL",
            "Predicted_RUL",
            "Adaptive_Lower_80",
            "Adaptive_Upper_80",
            "Adaptive_Lower_90",
            "Adaptive_Upper_90",
            "Adaptive_Lower_95",
            "Adaptive_Upper_95"
        ]].round(4).to_string(index=False)
    )

    print("\n========== PREDICTION INTERVALS COMPLETED ==========")


if __name__ == "__main__":
    main()
