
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

FAILURE_HORIZON = 20
MIN_LEAD_TIME = 5
PERSISTENCE_VALUES = [1, 3, 5]


# 1. Causal persistent warning function
def persistent_warning(scores, cycles, threshold, persistence):

    scores = np.asarray(scores, dtype=float)
    cycles = np.asarray(cycles, dtype=int)

    warnings = np.zeros(len(scores), dtype=bool)

    streak = 0

    for i in range(len(scores)):

        # Reset if there is a gap in operating cycles
        if i > 0 and cycles[i] != cycles[i - 1] + 1:
            streak = 0

        if scores[i] >= threshold:
            streak += 1
        else:
            streak = 0

        # Confirm warning only after sufficient evidence
        warnings[i] = streak >= persistence

    return warnings


# 2. Evaluate an individual engine
def evaluate_engine(engine, threshold, persistence):

    engine = engine.sort_values("cycle")

    cycles = engine["cycle"].to_numpy(dtype=int)
    actual_rul = engine["RUL"].to_numpy(dtype=float)
    scores = engine["Failure_Score"].to_numpy(dtype=float)

    assert len(cycles) > 0
    assert np.isfinite(scores).all()

    warnings = persistent_warning(
        scores,
        cycles,
        threshold,
        persistence
    )

    critical = (
        (actual_rul > 0)
        & (actual_rul <= FAILURE_HORIZON)
    )

    timely_window = (
        (actual_rul >= MIN_LEAD_TIME)
        & (actual_rul <= FAILURE_HORIZON)
    )

    # First confirmed warning before failure
    warning_indices = np.flatnonzero(warnings)

    first_warning_cycle = np.nan
    first_warning_rul = np.nan

    if len(warning_indices) == 0:

        category = "Missed"

    else:

        i = warning_indices[0]

        first_warning_cycle = int(cycles[i])
        first_warning_rul = float(actual_rul[i])

        if first_warning_rul > FAILURE_HORIZON:

            category = "Premature"

        elif first_warning_rul >= MIN_LEAD_TIME:

            category = "Timely"

        else:

            category = "Late"

    # First active warning inside the critical window
    critical_indices = np.flatnonzero(
        warnings & critical
    )

    critical_lead = (
        float(actual_rul[critical_indices[0]])
        if len(critical_indices) > 0
        else np.nan
    )

    # Count separate warning episodes
    previous = np.r_[False, warnings[:-1]]

    gaps = np.r_[False, np.diff(cycles) != 1]

    episode_starts = warnings & (
        (~previous) | gaps
    )

    tp = int((warnings & critical).sum())
    fp = int((warnings & ~critical).sum())
    fn = int((~warnings & critical).sum())
    tn = int((~warnings & ~critical).sum())

    return {
        "engine_id": int(engine["engine_id"].iloc[0]),

        "Observations": len(engine),

        "First_Warning_Cycle": first_warning_cycle,

        "First_Warning_RUL": first_warning_rul,

        "First_Warning_Category": category,

        "Detected_Before_Failure": bool(
            warnings.any()
        ),

        "Detected_In_Horizon": bool(
            (warnings & critical).any()
        ),

        "Detected_With_Useful_Lead": bool(
            (warnings & timely_window).any()
        ),

        "Critical_Warning_Lead": critical_lead,

        "Warning_Episodes": int(
            episode_starts.sum()
        ),

        "Premature_Episodes": int(
            (episode_starts & ~critical).sum()
        ),

        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


# 3. Summarize results across engines
def summarize_engines(results):

    n = len(results)

    categories = results[
        "First_Warning_Category"
    ]

    tp = int(results["TP"].sum())
    fp = int(results["FP"].sum())
    fn = int(results["FN"].sum())
    tn = int(results["TN"].sum())

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    f2 = (
        5 * precision * recall
        / (4 * precision + recall)
        if 4 * precision + recall > 0
        else 0.0
    )

    return {
        "Engines": n,

        "Detected_Engines": int(
            results["Detected_Before_Failure"].sum()
        ),

        "Engine_Detection_Rate":
            results["Detected_Before_Failure"].mean(),

        "Horizon_Detection_Rate":
            results["Detected_In_Horizon"].mean(),

        "Useful_Lead_Rate":
            results["Detected_With_Useful_Lead"].mean(),

        "Premature_First": int(
            (categories == "Premature").sum()
        ),

        "Timely_First": int(
            (categories == "Timely").sum()
        ),

        "Late_First": int(
            (categories == "Late").sum()
        ),

        "Missed_Engines": int(
            (categories == "Missed").sum()
        ),

        "Mean_First_Lead":
            results["First_Warning_RUL"].mean(),

        "Median_First_Lead":
            results["First_Warning_RUL"].median(),

        "Median_Critical_Lead":
            results["Critical_Warning_Lead"].median(),

        "Warning_Episodes": int(
            results["Warning_Episodes"].sum()
        ),

        "Premature_Episodes": int(
            results["Premature_Episodes"].sum()
        ),

        "Precision": precision,
        "Recall": recall,
        "F2": f2,

        "False_Positive_Rate":
            fp / (fp + tn),

        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


# 4. Verify and prepare trajectories
def prepare_data(df):

    df = df[
        df["Failure_Mask"].astype(bool)
    ].copy()

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    assert not df.duplicated(
        ["engine_id", "cycle"]
    ).any()

    assert (df["RUL"] > 0).all()

    assert np.isfinite(
        df["Failure_Score"]
    ).all()

    assert df["Failure_Score"].between(
        0, 1
    ).all()

    # Verify complete pre-failure trajectories
    for engine_id, engine in df.groupby("engine_id"):

        cycles = engine["cycle"].to_numpy()

        assert cycles[0] == 1
        assert np.all(np.diff(cycles) == 1)
        assert engine["RUL"].iloc[-1] == 1

        assert (
            engine["RUL"] <= FAILURE_HORIZON
        ).sum() == FAILURE_HORIZON

    return df


# 5. Main early warning pipeline
def main():

    print("\n========== ENGINE EARLY WARNING ==========")

    oof = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_oof_predictions.csv"
    )

    val = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_interval_predictions.csv"
    )

    with open(
        ROOT / "configs/FD001_A6_calibration.json"
    ) as f:

        calibration = json.load(f)

    thresholds = {
        "Standard":
            calibration["thresholds"]["Default"],

        "High_Sensitivity":
            calibration["thresholds"]["High_Recall"]
    }

    assert set(oof["engine_id"]).isdisjoint(
        set(val["engine_id"])
    )

    oof = prepare_data(oof)
    val = prepare_data(val)

    assert oof["engine_id"].nunique() == 80
    assert val["engine_id"].nunique() == 20

    print("OOF engines:", oof["engine_id"].nunique())
    print("Validation engines:", val["engine_id"].nunique())
    print("Thresholds:", thresholds)
    print("Persistence values:", PERSISTENCE_VALUES)
    print("Minimum useful lead:", MIN_LEAD_TIME)

    engine_results = []
    summaries = []

    # 6. Evaluate all six warning policies
    for split, data in [
        ("OOF", oof),
        ("Validation", val)
    ]:

        for mode, threshold in thresholds.items():

            for persistence in PERSISTENCE_VALUES:

                policy = f"{mode}_K{persistence}"

                rows = []

                for engine_id, engine in data.groupby(
                    "engine_id", sort=True
                ):

                    result = evaluate_engine(
                        engine,
                        threshold,
                        persistence
                    )

                    rows.append({
                        "Split": split,
                        "Policy": policy,
                        "Mode": mode,
                        "Threshold": threshold,
                        "Persistence": persistence,
                        **result
                    })

                details = pd.DataFrame(rows)

                engine_results.append(details)

                summary = summarize_engines(details)

                summaries.append({
                    "Split": split,
                    "Policy": policy,
                    "Mode": mode,
                    "Threshold": threshold,
                    "Persistence": persistence,
                    **summary
                })

    # 7. Save results
    engine_results = pd.concat(
        engine_results,
        ignore_index=True
    )

    summary = pd.DataFrame(summaries)

    assert len(engine_results) == 600
    assert len(summary) == 12

    engine_results.to_csv(
        METRICS_DIR /
        "FD001_A6_early_warning_engine_results.csv",
        index=False
    )

    summary.to_csv(
        METRICS_DIR /
        "FD001_A6_early_warning_comparison.csv",
        index=False
    )

    # 8. Print engine-level comparison
    columns = [
        "Policy",
        "Engines",
        "Detected_Engines",
        "Horizon_Detection_Rate",
        "Useful_Lead_Rate",
        "Premature_First",
        "Timely_First",
        "Late_First",
        "Missed_Engines",
        "Median_First_Lead"
    ]

    for split in ["OOF", "Validation"]:

        print(
            f"\n========== {split.upper()} "
            "ENGINE-LEVEL RESULTS =========="
        )

        print(
            summary[
                summary["Split"] == split
            ][columns]
            .round(4)
            .to_string(index=False)
        )

    # 9. Cycle-level comparison
    columns = [
        "Policy",
        "Precision",
        "Recall",
        "F2",
        "FP",
        "FN",
        "Warning_Episodes",
        "Premature_Episodes"
    ]

    for split in ["OOF", "Validation"]:

        print(
            f"\n========== {split.upper()} "
            "CYCLE-LEVEL RESULTS =========="
        )

        print(
            summary[
                summary["Split"] == split
            ][columns]
            .round(4)
            .to_string(index=False)
        )

    # Verify default single-cycle baseline
    baseline = summary[
        (summary["Split"] == "Validation")
        & (summary["Policy"] == "Standard_K1")
    ].iloc[0]

    assert baseline["FP"] == 76
    assert baseline["FN"] == 8

    # 10. Warning lead-time visualization
    validation_results = engine_results[
        engine_results["Split"] == "Validation"
    ]

    policies = list(
        validation_results["Policy"].unique()
    )

    values = [
        validation_results.loc[
            validation_results["Policy"] == policy,
            "First_Warning_RUL"
        ].dropna().to_numpy()

        for policy in policies
    ]

    plt.figure(figsize=(13, 7))

    plt.boxplot(
        values,
        tick_labels=policies
    )

    plt.axhspan(
        MIN_LEAD_TIME,
        FAILURE_HORIZON,
        color="green",
        alpha=0.12,
        label="Target warning window"
    )

    plt.ylabel("First warning lead time (cycles)")
    plt.title("Engine-Level Warning Lead Time")
    plt.xticks(rotation=20)
    plt.legend()
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_warning_lead_time.png",
        dpi=300
    )

    plt.close()

    # 11. Detection versus false-alarm trade-off
    validation_summary = summary[
        summary["Split"] == "Validation"
    ]

    plt.figure(figsize=(10, 7))

    for _, row in validation_summary.iterrows():

        plt.scatter(
            row["FP"],
            row["Useful_Lead_Rate"],
            s=90
        )

        plt.annotate(
            row["Policy"],
            (row["FP"], row["Useful_Lead_Rate"]),
            xytext=(5, -10),
            textcoords="offset points",
            fontsize=9
        )

    plt.xlabel("False-positive operating cycles")
    plt.ylabel("Engine detection with useful lead time")
    plt.title("Early Warning Trade-off")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_warning_tradeoff.png",
        dpi=300
    )

    plt.close()

    # 12. Individual engine warning visualization
    engine = val[
        val["engine_id"] == 1
    ].sort_values("cycle")

    cycles = engine["cycle"].to_numpy()
    scores = engine["Failure_Score"].to_numpy()

    fig, axes = plt.subplots(
        2, 1,
        figsize=(14, 9),
        sharex=True
    )

    critical_start = engine.loc[
        engine["RUL"] <= FAILURE_HORIZON,
        "cycle"
    ].min()

    for ax, (mode, threshold) in zip(
        axes, thresholds.items()
    ):

        ax.plot(
            cycles,
            scores,
            color="steelblue",
            label="Failure score"
        )

        ax.axhline(
            threshold,
            color="darkorange",
            linestyle="--",
            label="Threshold"
        )

        ax.axvspan(
            critical_start,
            cycles[-1] + 1,
            color="red",
            alpha=0.08,
            label="Critical window"
        )

        for persistence, color in [
            (1, "gray"),
            (3, "green"),
            (5, "purple")
        ]:

            warnings = persistent_warning(
                scores,
                cycles,
                threshold,
                persistence
            )

            indices = np.flatnonzero(warnings)

            if len(indices) > 0:

                first_cycle = cycles[indices[0]]

                ax.axvline(
                    first_cycle,
                    color=color,
                    linestyle=":",
                    label=f"K={persistence} first warning"
                )

        ax.set_title(mode)
        ax.set_ylabel("Failure score")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Operating cycle")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        "FD001_A6_engine1_early_warning.png",
        dpi=300
    )

    plt.close(fig)

    # 13. Individual engine results
    print("\n========== ENGINE 1 WARNING RESULTS ==========")

    print(
        validation_results[
            validation_results["engine_id"] == 1
        ][[
            "Policy",
            "First_Warning_Cycle",
            "First_Warning_RUL",
            "First_Warning_Category",
            "FP",
            "FN",
            "Warning_Episodes"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # 14. Save experimental configuration
    config = {
        "subset": "FD001",
        "model": "PredictAI-Net A6 Ensemble",
        "failure_horizon": FAILURE_HORIZON,
        "minimum_useful_lead": MIN_LEAD_TIME,
        "threshold_input": "raw_ensemble_score",
        "thresholds": thresholds,
        "persistence_values": PERSISTENCE_VALUES,
        "warning_confirmation": "causal_consecutive_cycles",
        "failure_cycle_excluded": True,
        "selected_policy": None
    }

    with open(
        ROOT / "configs/FD001_A6_early_warning.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)

    print("\n========== EARLY WARNING COMPLETED ==========")


if __name__ == "__main__":
    main()
