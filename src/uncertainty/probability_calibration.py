
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score
)

from src.models.train_classifiers import (
    evaluate as classification_metrics
)


ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "models" / "calibration"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

N_BINS = 10
EPS = 1e-6
TARGET_RECALL = 0.99


# 1. Convert scores into logits
def score_to_logit(scores):

    scores = np.clip(
        np.asarray(scores, dtype=float),
        EPS,
        1 - EPS
    )

    return np.log(
        scores / (1 - scores)
    ).reshape(-1, 1)


# 2. Expected Calibration Error
def expected_calibration_error(
    y_true, probabilities, n_bins=N_BINS
):

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    edges = np.linspace(0, 1, n_bins + 1)

    bin_ids = np.digitize(
        probabilities,
        edges[1:-1],
        right=True
    )

    ece = 0.0

    for i in range(n_bins):

        mask = bin_ids == i

        if not mask.any():
            continue

        observed = y_true[mask].mean()
        predicted = probabilities[mask].mean()
        weight = mask.mean()

        ece += weight * abs(
            observed - predicted
        )

    return float(ece)


# 3. Calibration evaluation
def evaluate_calibration(y_true, probabilities):

    probabilities = np.asarray(
        probabilities, dtype=float
    )

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    return {
        "Brier_Score": brier_score_loss(
            y_true, probabilities
        ),

        "Log_Loss": log_loss(
            y_true,
            np.clip(
                probabilities, EPS, 1 - EPS
            ),
            labels=[0, 1]
        ),

        "ECE": expected_calibration_error(
            y_true, probabilities
        ),

        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),

        "Average_Precision": average_precision_score(
            y_true, probabilities
        )
    }


# 4. Threshold optimization
def optimize_thresholds(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true, scores
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = 4 * precision + recall

    f2 = np.divide(
        5 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0
    )

    # Maximum F2 threshold
    best_f2 = np.flatnonzero(
        f2 == f2.max()
    )[-1]

    # Maximize precision while maintaining
    # at least 99% recall on OOF data
    candidates = np.flatnonzero(
        recall >= TARGET_RECALL
    )

    assert len(candidates) > 0

    best_precision = precision[candidates].max()

    high_recall = candidates[
        precision[candidates] == best_precision
    ][-1]

    return {
        "Default": 0.5,
        "Maximum_F2": float(
            thresholds[best_f2]
        ),
        "High_Recall": float(
            thresholds[high_recall]
        )
    }


# 5. Main pipeline
def main():

    print("\n========== PROBABILITY CALIBRATION ==========")

    oof = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_oof_predictions.csv"
    )

    val = pd.read_csv(
        METRICS_DIR /
        "FD001_A6_ensemble_predictions.csv"
    )

    # Verify engine separation
    assert set(oof["engine_id"]).isdisjoint(
        set(val["engine_id"])
    )

    # Exclude actual failure cycles
    oof_valid = oof[
        oof["Failure_Mask"].astype(bool)
    ].copy()

    val_valid = val[
        val["Failure_Mask"].astype(bool)
    ].copy()

    y_oof = oof_valid[
        "Actual_Failure"
    ].to_numpy(dtype=int)

    s_oof = oof_valid[
        "Failure_Score"
    ].to_numpy()

    y_val = val_valid[
        "Actual_Failure"
    ].to_numpy(dtype=int)

    s_val = val_valid[
        "Failure_Score"
    ].to_numpy()

    assert len(y_oof) == 16481
    assert len(y_val) == 4050

    print("OOF observations:", len(y_oof))
    print("Validation observations:", len(y_val))
    print("OOF positive observations:", y_oof.sum())
    print("Validation positive observations:", y_val.sum())

    # 6. Platt scaling
    platt = LogisticRegression(
        C=1e6,
        solver="lbfgs",
        max_iter=2000,
        random_state=42
    )

    platt.fit(
        score_to_logit(s_oof),
        y_oof
    )

    assert platt.coef_[0, 0] > 0

    platt_val = platt.predict_proba(
        score_to_logit(s_val)
    )[:, 1]

    # 7. Isotonic regression
    isotonic = IsotonicRegression(
        y_min=0,
        y_max=1,
        increasing=True,
        out_of_bounds="clip"
    )

    isotonic.fit(s_oof, y_oof)

    isotonic_val = isotonic.predict(s_val)

    methods = {
        "Uncalibrated": s_val,
        "Platt": platt_val,
        "Isotonic": isotonic_val
    }

    # 8. Compare calibration performance
    rows = []

    for name, probabilities in methods.items():

        rows.append({
            "Method": name,
            **evaluate_calibration(
                y_val, probabilities
            )
        })

    calibration_results = pd.DataFrame(rows)

    calibration_results.to_csv(
        METRICS_DIR /
        "FD001_A6_calibration_comparison.csv",
        index=False
    )

    print("\n========== CALIBRATION COMPARISON ==========")

    print(
        calibration_results.round(6)
        .to_string(index=False)
    )

    # 9. Reliability diagram
    plt.figure(figsize=(9, 7))

    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="black",
        label="Perfect calibration"
    )

    for name, probabilities in methods.items():

        observed, predicted = calibration_curve(
            y_val,
            probabilities,
            n_bins=N_BINS,
            strategy="uniform"
        )

        plt.plot(
            predicted,
            observed,
            marker="o",
            label=name
        )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed failure frequency")
    plt.title("PredictAI-Net - Reliability Diagram")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_reliability_diagram.png",
        dpi=300
    )

    plt.close()

    # 10. Probability distributions
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5)
    )

    bins = np.linspace(0, 1, 21)

    for ax, (name, probabilities) in zip(
        axes, methods.items()
    ):

        for label, title in [
            (0, "Non-critical"),
            (1, "Critical")
        ]:

            ax.hist(
                probabilities[y_val == label],
                bins=bins,
                alpha=0.6,
                label=title
            )

        ax.set_title(name)
        ax.set_xlabel("Failure probability / score")
        ax.set_ylabel("Count")
        ax.set_yscale("log")
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        "FD001_A6_probability_distributions.png",
        dpi=300
    )

    plt.close(fig)

    # 11. Threshold optimization using OOF only
    thresholds = optimize_thresholds(
        y_oof, s_oof
    )

    threshold_rows = []

    for policy, threshold in thresholds.items():

        calibrated_threshold = float(
            platt.predict_proba(
                score_to_logit([threshold])
            )[0, 1]
        )

        for split, labels, scores in [
            ("OOF", y_oof, s_oof),
            ("Validation", y_val, s_val)
        ]:

            metrics = classification_metrics(
                labels, scores, threshold
            )

            threshold_rows.append({
                "Split": split,
                "Policy": policy,
                "Raw_Threshold": threshold,
                "Platt_Threshold":
                    calibrated_threshold,
                **metrics
            })

    threshold_results = pd.DataFrame(
        threshold_rows
    )

    threshold_results.to_csv(
        METRICS_DIR /
        "FD001_A6_threshold_comparison.csv",
        index=False
    )

    columns = [
        "Split",
        "Policy",
        "Raw_Threshold",
        "Platt_Threshold",
        "Precision",
        "Recall",
        "F1",
        "F2",
        "FN",
        "FP"
    ]

    print("\n========== THRESHOLD COMPARISON ==========")

    print(
        threshold_results[columns]
        .round(6)
        .to_string(index=False)
    )

    # 12. Precision-recall trade-off
    precision, recall, _ = precision_recall_curve(
        y_oof, s_oof
    )

    plt.figure(figsize=(9, 7))

    plt.plot(
        recall,
        precision,
        label="OOF precision-recall curve"
    )

    for policy in thresholds:

        row = threshold_results[
            (threshold_results["Split"] == "OOF")
            & (threshold_results["Policy"] == policy)
        ].iloc[0]

        plt.scatter(
            row["Recall"],
            row["Precision"],
            s=70,
            label=policy
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("OOF Failure Threshold Optimization")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_threshold_optimization.png",
        dpi=300
    )

    plt.close()

    # 13. Save calibrated predictions
    all_scores = val["Failure_Score"].to_numpy()

    val["Platt_Probability"] = (
        platt.predict_proba(
            score_to_logit(all_scores)
        )[:, 1]
    )

    val["Isotonic_Probability"] = (
        isotonic.predict(all_scores)
    )

    for policy, threshold in thresholds.items():

        val[f"Warning_{policy}"] = (
            all_scores >= threshold
        ).astype(int)

    val.to_csv(
        METRICS_DIR /
        "FD001_A6_calibrated_predictions.csv",
        index=False
    )

    # 14. Save calibration artifacts
    artifact = {
        "platt": platt,
        "isotonic": isotonic,
        "epsilon": EPS,
        "thresholds": thresholds,
        "primary_calibrator": "Platt",
        "target_recall": TARGET_RECALL
    }

    joblib.dump(
        artifact,
        MODEL_DIR / "FD001_A6_calibration.joblib"
    )

    config = {
        "subset": "FD001",
        "experiment": "A6_lambda030",
        "fit_data": "grouped_training_oof",
        "primary_calibrator": "Platt",
        "threshold_input": "raw_ensemble_score",
        "thresholds": thresholds,
        "target_recall": TARGET_RECALL,
        "ece_bins": N_BINS,
        "epsilon": EPS
    }

    with open(
        ROOT / "configs/FD001_A6_calibration.json",
        "w"
    ) as f:

        json.dump(config, f, indent=4)

    print("\n========== CALIBRATION CONFIGURATION ==========")

    print("Platt coefficient:", platt.coef_[0, 0])
    print("Platt intercept:", platt.intercept_[0])

    print("\nOOF-selected thresholds:")

    for policy, threshold in thresholds.items():

        print(f"{policy}: {threshold:.6f}")

    print("\n========== CALIBRATION COMPLETED ==========")


if __name__ == "__main__":
    main()
