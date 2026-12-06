
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from src.uncertainty.early_warning import persistent_warning
from src.uncertainty.prediction_intervals import predict_intervals
from src.uncertainty.probability_calibration import score_to_logit


ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"
CONFIG_DIR = ROOT / "configs"


# 1. Hypothetical maintenance cost scenarios
SCENARIOS = {
    "Base": {
        "planned_cost": 1000,
        "failure_cost": 10000,
        "unused_life_cost": 50,
        "preparation_cycles": 5
    },

    "High_Failure_Cost": {
        "planned_cost": 1000,
        "failure_cost": 25000,
        "unused_life_cost": 50,
        "preparation_cycles": 5
    },

    "High_Unused_Life_Cost": {
        "planned_cost": 1000,
        "failure_cost": 10000,
        "unused_life_cost": 200,
        "preparation_cycles": 5
    },

    "Long_Preparation": {
        "planned_cost": 1000,
        "failure_cost": 10000,
        "unused_life_cost": 50,
        "preparation_cycles": 10
    }
}


# 2. Construct maintenance policies
def build_policies(thresholds):

    policies = {
        "Run_To_Failure": {
            "type": "none"
        },

        "Fixed_Age_150": {
            "type": "age",
            "age": 150
        }
    }

    for mode, threshold in thresholds.items():

        for k in [1, 3, 5]:

            policies[f"{mode}_K{k}"] = {
                "type": "score",
                "threshold": threshold,
                "persistence": k
            }

    policies["RUL_K3"] = {
        "type": "rul",
        "rul_threshold": 20,
        "persistence": 3
    }

    policies["Uncertainty_K3"] = {
        "type": "interval",
        "lower_threshold": 10,
        "persistence": 3
    }

    policies["Hybrid_RUL_K3"] = {
        "type": "hybrid_rul",
        "threshold": thresholds["High_Sensitivity"],
        "rul_threshold": 30,
        "persistence": 3
    }

    policies["Hybrid_Uncertainty_K3"] = {
        "type": "hybrid_interval",
        "threshold": thresholds["Standard"],
        "lower_threshold": 10,
        "persistence": 3
    }

    return policies


# 3. Prepare prediction data
def prepare_data(df, interval_config, calibrator):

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

    scores = df["Failure_Score"].to_numpy()

    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    lower, upper = predict_intervals(
        df["Predicted_RUL"].to_numpy(),
        interval_config,
        coverage=0.90,
        method="Adaptive"
    )

    df["Lower_RUL"] = lower
    df["Upper_RUL"] = upper

    df["Failure_Probability"] = (
        calibrator.predict_proba(
            score_to_logit(scores)
        )[:, 1]
    )

    # Verify complete pre-failure trajectories
    for _, engine in df.groupby("engine_id"):

        cycles = engine["cycle"].to_numpy()
        rul = engine["RUL"].to_numpy()

        assert cycles[0] == 1
        assert np.all(np.diff(cycles) == 1)
        assert rul[-1] == 1
        assert np.allclose(
            cycles + rul,
            cycles[-1] + 1
        )

    return df


# 4. Causal warning decisions
def get_warning_flags(engine, policy):

    cycles = engine["cycle"].to_numpy()

    scores = engine["Failure_Score"].to_numpy()

    rul = engine["Predicted_RUL"].to_numpy()

    lower = engine["Lower_RUL"].to_numpy()

    kind = policy["type"]

    if kind == "none":

        return np.zeros(len(engine), dtype=bool)

    if kind == "age":

        return cycles >= policy["age"]

    if kind == "score":

        condition = scores >= policy["threshold"]

    elif kind == "rul":

        condition = rul <= policy["rul_threshold"]

    elif kind == "interval":

        condition = lower <= policy["lower_threshold"]

    elif kind == "hybrid_rul":

        condition = (
            (scores >= policy["threshold"])
            & (rul <= policy["rul_threshold"])
        )

    elif kind == "hybrid_interval":

        condition = (
            (scores >= policy["threshold"])
            & (lower <= policy["lower_threshold"])
        )

    else:

        raise ValueError(f"Unknown policy: {kind}")

    return persistent_warning(
        condition.astype(float),
        cycles,
        threshold=0.5,
        persistence=policy["persistence"]
    )


# 5. Simulate one maintenance decision per engine
def simulate_engine(engine, policy, scenario):

    engine = engine.sort_values("cycle")

    cycles = engine["cycle"].to_numpy(dtype=int)

    actual_rul = engine["RUL"].to_numpy()

    # Ground truth used for evaluation only
    failure_cycle = int(
        cycles[-1] + actual_rul[-1]
    )

    flags = get_warning_flags(engine, policy)

    indices = np.flatnonzero(flags)

    warning_cycle = np.nan
    warning_lead = np.nan
    warning_probability = np.nan
    warning_rul_prediction = np.nan
    maintenance_due = np.nan

    if len(indices) > 0:

        i = indices[0]

        warning_cycle = int(cycles[i])

        warning_lead = float(actual_rul[i])

        warning_probability = float(
            engine["Failure_Probability"].iloc[i]
        )

        warning_rul_prediction = float(
            engine["Predicted_RUL"].iloc[i]
        )

        maintenance_due = (
            warning_cycle
            + scenario["preparation_cycles"]
        )

    prevented = (
        len(indices) > 0
        and maintenance_due < failure_cycle
    )

    if prevented:

        unused_life = (
            failure_cycle - maintenance_due
        )

        planned_cost = scenario["planned_cost"]

        failure_cost = 0

        unused_cost = (
            unused_life
            * scenario["unused_life_cost"]
        )

        outcome = "Planned"

    else:

        unused_life = 0
        planned_cost = 0
        failure_cost = scenario["failure_cost"]
        unused_cost = 0

        outcome = "Failure"

    total_cost = (
        planned_cost
        + failure_cost
        + unused_cost
    )

    return {
        "engine_id": int(engine["engine_id"].iloc[0]),

        "Failure_Cycle": failure_cycle,

        "Warning_Cycle": warning_cycle,

        "Warning_Lead": warning_lead,

        "Warning_Probability": warning_probability,

        "Warning_Predicted_RUL":
            warning_rul_prediction,

        "Maintenance_Due": maintenance_due,

        "Outcome": outcome,

        "Failure_Prevented": bool(prevented),

        "Unused_Life": unused_life,

        "Planned_Cost": planned_cost,

        "Failure_Cost": failure_cost,

        "Unused_Life_Cost": unused_cost,

        "Total_Cost": total_cost
    }


# 6. Summarize policy performance
def summarize(details, scenario):

    n = len(details)

    baseline = (
        n * scenario["failure_cost"]
    )

    total = details["Total_Cost"].sum()

    planned = details[
        details["Failure_Prevented"]
    ]

    return {
        "Engines": n,

        "Prevented_Failures":
            int(details["Failure_Prevented"].sum()),

        "Unplanned_Failures":
            int((~details["Failure_Prevented"]).sum()),

        "Prevention_Rate":
            details["Failure_Prevented"].mean(),

        "Mean_Warning_Lead":
            details["Warning_Lead"].mean(),

        "Mean_Unused_Life":
            planned["Unused_Life"].mean(),

        "Total_Planned_Cost":
            details["Planned_Cost"].sum(),

        "Total_Failure_Cost":
            details["Failure_Cost"].sum(),

        "Total_Unused_Life_Cost":
            details["Unused_Life_Cost"].sum(),

        "Total_Cost": total,

        "Mean_Cost":
            details["Total_Cost"].mean(),

        "Savings_Percent":
            100 * (baseline - total) / baseline
    }


# 7. Main optimization experiment
def main():

    print("\n========== MAINTENANCE COST OPTIMIZATION ==========")

    with open(
        CONFIG_DIR / "FD001_A6_calibration.json"
    ) as f:

        calibration_config = json.load(f)

    with open(
        CONFIG_DIR / "FD001_A6_intervals.json"
    ) as f:

        interval_config = json.load(f)

    calibration_artifact = joblib.load(
        ROOT / "models" / "calibration" /
        "FD001_A6_calibration.joblib"
    )

    calibrator = calibration_artifact["platt"]

    thresholds = {
        "Standard":
            calibration_config["thresholds"]["Default"],

        "High_Sensitivity":
            calibration_config["thresholds"]["High_Recall"]
    }

    policies = build_policies(thresholds)

    assert len(policies) == 12

    oof = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_oof_predictions.csv"
    )

    val = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_interval_predictions.csv"
    )

    assert set(oof["engine_id"]).isdisjoint(
        set(val["engine_id"])
    )

    oof = prepare_data(
        oof,
        interval_config,
        calibrator
    )

    val = prepare_data(
        val,
        interval_config,
        calibrator
    )

    assert oof["engine_id"].nunique() == 80
    assert val["engine_id"].nunique() == 20

    print("OOF engines:", oof["engine_id"].nunique())
    print("Validation engines:", val["engine_id"].nunique())
    print("Maintenance policies:", len(policies))
    print("Cost scenarios:", len(SCENARIOS))

    print("\nBase cost assumptions:")
    print(json.dumps(SCENARIOS["Base"], indent=4))

    details_list = []
    summary_list = []

    selected_policy = None

    # Process OOF before validation
    for split, data in [
        ("OOF", oof),
        ("Validation", val)
    ]:

        for scenario_name, scenario in SCENARIOS.items():

            for policy_name, policy in policies.items():

                rows = []

                for _, engine in data.groupby(
                    "engine_id",
                    sort=True
                ):

                    result = simulate_engine(
                        engine,
                        policy,
                        scenario
                    )

                    rows.append({
                        "Split": split,
                        "Scenario": scenario_name,
                        "Policy": policy_name,
                        **result
                    })

                details = pd.DataFrame(rows)

                details_list.append(details)

                metrics = summarize(
                    details,
                    scenario
                )

                summary_list.append({
                    "Split": split,
                    "Scenario": scenario_name,
                    "Policy": policy_name,
                    **metrics
                })

        # Select base policy using OOF only
        if split == "OOF":

            development = pd.DataFrame(summary_list)

            candidates = development[
                development["Scenario"] == "Base"
            ].sort_values([
                "Mean_Cost",
                "Unplanned_Failures",
                "Policy"
            ])

            selected_policy = candidates.iloc[0][
                "Policy"
            ]

            print(
                "\nOOF-selected base policy:",
                selected_policy
            )

    details = pd.concat(
        details_list,
        ignore_index=True
    )

    summary = pd.DataFrame(summary_list)

    assert len(details) == 4800
    assert len(summary) == 96

    # 8. Save detailed simulation results
    details.to_csv(
        METRICS_DIR /
        "FD001_maintenance_engine_results.csv",
        index=False
    )

    summary.to_csv(
        METRICS_DIR /
        "FD001_maintenance_comparison.csv",
        index=False
    )

    columns = [
        "Policy",
        "Prevented_Failures",
        "Unplanned_Failures",
        "Mean_Warning_Lead",
        "Mean_Unused_Life",
        "Total_Cost",
        "Mean_Cost",
        "Savings_Percent"
    ]

    # 9. Base cost comparison
    for split in ["OOF", "Validation"]:

        subset = summary[
            (summary["Split"] == split)
            & (summary["Scenario"] == "Base")
        ].sort_values("Mean_Cost")

        print(
            f"\n========== {split.upper()} "
            "BASE COST COMPARISON =========="
        )

        print(
            subset[columns]
            .round(4)
            .to_string(index=False)
        )

    # 10. Sensitivity of the frozen base policy
    selected = summary[
        summary["Policy"] == selected_policy
    ].copy()

    print("\n========== SELECTED POLICY SENSITIVITY ==========")

    print(
        selected[[
            "Split",
            "Scenario",
            "Policy",
            "Prevented_Failures",
            "Unplanned_Failures",
            "Mean_Cost",
            "Savings_Percent"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # Best OOF policy for each hypothetical scenario
    sensitivity = (
        summary[summary["Split"] == "OOF"]
        .sort_values([
            "Mean_Cost",
            "Unplanned_Failures",
            "Policy"
        ])
        .groupby("Scenario", sort=False)
        .head(1)
    )

    sensitivity.to_csv(
        METRICS_DIR /
        "FD001_maintenance_scenario_best.csv",
        index=False
    )

    print("\n========== BEST OOF POLICY BY SCENARIO ==========")

    print(
        sensitivity[[
            "Scenario",
            "Policy",
            "Mean_Cost",
            "Unplanned_Failures",
            "Savings_Percent"
        ]]
        .round(4)
        .to_string(index=False)
    )

    # 11. Cost comparison visualization
    validation = summary[
        (summary["Split"] == "Validation")
        & (summary["Scenario"] == "Base")
    ].sort_values(
        "Mean_Cost",
        ascending=False
    )

    plt.figure(figsize=(12, 8))

    colors = [
        "seagreen" if p == selected_policy
        else "steelblue"
        for p in validation["Policy"]
    ]

    plt.barh(
        validation["Policy"],
        validation["Mean_Cost"],
        color=colors
    )

    plt.xlabel("Mean cost per engine (simulated units)")
    plt.title("Validation Maintenance Cost Comparison")
    plt.grid(axis="x", alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_maintenance_cost_comparison.png",
        dpi=300
    )

    plt.close()

    # 12. Cost decomposition
    labels = validation["Policy"].to_numpy()

    planned = (
        validation["Total_Planned_Cost"]
        / validation["Engines"]
    )

    unused = (
        validation["Total_Unused_Life_Cost"]
        / validation["Engines"]
    )

    failure = (
        validation["Total_Failure_Cost"]
        / validation["Engines"]
    )

    plt.figure(figsize=(12, 8))

    plt.barh(
        labels, planned,
        label="Planned maintenance"
    )

    plt.barh(
        labels, unused,
        left=planned,
        label="Unused engine life"
    )

    plt.barh(
        labels, failure,
        left=planned + unused,
        label="Unplanned failure"
    )

    plt.xlabel("Mean cost per engine")
    plt.title("Maintenance Cost Components")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_maintenance_cost_breakdown.png",
        dpi=300
    )

    plt.close()

    # 13. Scenario sensitivity visualization
    sensitivity_val = selected[
        selected["Split"] == "Validation"
    ].set_index("Scenario").reindex(
        list(SCENARIOS)
    )

    plt.figure(figsize=(11, 6))

    plt.bar(
        sensitivity_val.index,
        sensitivity_val["Savings_Percent"],
        color="steelblue"
    )

    plt.axhline(0, color="black", linewidth=1)

    plt.ylabel("Savings versus run-to-failure (%)")
    plt.title(
        f"Cost Sensitivity - {selected_policy}"
    )

    plt.xticks(rotation=15)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_maintenance_sensitivity.png",
        dpi=300
    )

    plt.close()

    # 14. Save selected policy configuration
    config = {
        "subset": "FD001",

        "model": "PredictAI-Net A6 Ensemble",

        "costs_are_hypothetical": True,

        "selection_data": "grouped_training_oof",

        "selection_objective":
            "minimum_mean_cost_base_scenario",

        "selected_policy": selected_policy,

        "selected_policy_parameters":
            policies[selected_policy],

        "primary_calibrator": "Platt",

        "interval_method": "Adaptive",

        "interval_coverage": 0.90,

        "anomaly_detector": "IsolationForest",

        "anomaly_used_for_decision": False,

        "policies": policies,

        "scenarios": SCENARIOS
    }

    with open(
        CONFIG_DIR /
        "FD001_maintenance.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)

    # 15. Report selected policy
    final = summary[
        (summary["Split"] == "Validation")
        & (summary["Scenario"] == "Base")
        & (summary["Policy"] == selected_policy)
    ].iloc[0]

    print("\n========== SELECTED POLICY VALIDATION ==========")

    print(final.to_string())

    example = details[
        (details["Split"] == "Validation")
        & (details["Scenario"] == "Base")
        & (details["Policy"] == selected_policy)
        & (details["engine_id"] == 1)
    ]

    print("\n========== ENGINE 1 MAINTENANCE SIMULATION ==========")

    print(example.T.to_string(header=False))

    print("\n========== DATA VERIFICATION ==========")

    print("Policies evaluated:", len(policies))
    print("Cost scenarios:", len(SCENARIOS))
    print("Individual simulation records:", len(details))
    print("Policy comparison records:", len(summary))
    print("Official test accessed: False")

    print("\n========== MAINTENANCE OPTIMIZATION COMPLETED ==========")


if __name__ == "__main__":
    main()
