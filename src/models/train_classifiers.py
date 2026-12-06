
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.models.train_baselines import load_data
from src.models.feature_ablation import get_feature_sets


# Project paths
ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "classification"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "failure_within_20"
RANDOM_STATE = 42

MODEL_NAMES = [
    "LogisticRegression",
    "RandomForest",
    "XGBoost",
    "LightGBM"
]


# 1. Build classification models
def build_model(name, y_train):

    negatives = (y_train == 0).sum()
    positives = (y_train == 1).sum()

    ratio = negatives / positives

    if name == "LogisticRegression":

        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ])

    if name == "RandomForest":

        return RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=2
        )

    if name == "XGBoost":

        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=ratio,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2
        )

    if name == "LightGBM":

        return LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=8,
            num_leaves=31,
            class_weight="balanced",
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbosity=-1
        )

    raise ValueError(f"Unknown model: {name}")


# 2. Generate out-of-fold predictions
def get_oof_predictions(name, train, features):

    splitter = GroupKFold(n_splits=3)

    oof = np.zeros(len(train))

    for fold, (tr_idx, va_idx) in enumerate(
        splitter.split(
            train,
            groups=train["engine_id"]
        ),
        start=1
    ):

        fold_train = train.iloc[tr_idx]
        fold_val = train.iloc[va_idx]

        assert set(
            fold_train["engine_id"]
        ).isdisjoint(
            set(fold_val["engine_id"])
        )

        model = build_model(
            name,
            fold_train[TARGET]
        )

        model.fit(
            fold_train[features],
            fold_train[TARGET]
        )

        probabilities = model.predict_proba(
            fold_val[features]
        )[:, 1]

        oof[va_idx] = probabilities

        ap = average_precision_score(
            fold_val[TARGET],
            probabilities
        )

        print(f"Fold {fold} AP: {ap:.4f}")

    return oof


# 3. Optimize threshold using F2-score
def optimize_threshold(y_true, probabilities):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            probabilities
        )
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f2 = (
        5 * precision * recall
        / (4 * precision + recall + 1e-12)
    )

    best_index = np.argmax(f2)

    return (
        float(thresholds[best_index]),
        float(f2[best_index])
    )


# 4. Classification evaluation
def evaluate(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),

        "Precision": precision_score(
            y_true, predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true, predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_true, predictions,
            zero_division=0
        ),

        "F2": fbeta_score(
            y_true, predictions,
            beta=2,
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),

        "Average_Precision": average_precision_score(
            y_true, probabilities
        ),

        "False_Negative_Rate": fn / max(fn + tp, 1),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# 5. Main training pipeline
def main():

    train, val, config = load_data()

    feature_sets = get_feature_sets(config)

    features = feature_sets["F2_rolling"]

    # Exclude the actual failure cycle
    train = train[train["RUL"] > 0].reset_index(drop=True)
    val = val[val["RUL"] > 0].reset_index(drop=True)

    X_train = train[features]
    y_train = train[TARGET]

    X_val = val[features]
    y_val = val[TARGET]

    results = []
    predictions = []

    print("\n========== FAILURE CLASSIFICATION ==========")

    print("Training observations:", len(train))
    print("Validation observations:", len(val))
    print("Input features:", len(features))

    print("\nTraining class distribution:")
    print(y_train.value_counts())

    print("\nValidation class distribution:")
    print(y_val.value_counts())

    # Precision-recall figure
    fig, ax = plt.subplots(figsize=(10, 7))

    for name in MODEL_NAMES:

        print(f"\n========== {name} ==========")

        start = time.perf_counter()

        # Grouped cross-validation
        oof = get_oof_predictions(
            name, train, features
        )

        oof_ap = average_precision_score(
            y_train, oof
        )

        # Threshold selection using training engines
        threshold, oof_f2 = optimize_threshold(
            y_train, oof
        )

        cv_time = time.perf_counter() - start

        print(f"OOF AP: {oof_ap:.4f}")
        print(f"Optimal threshold: {threshold:.4f}")
        print(f"OOF F2: {oof_f2:.4f}")

        # Train final model
        model = build_model(name, y_train)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start

        probabilities = model.predict_proba(
            X_val
        )[:, 1]

        default_metrics = evaluate(
            y_val, probabilities, 0.5
        )

        metrics = evaluate(
            y_val, probabilities, threshold
        )

        results.append({
            "Model": name,
            "Features": len(features),
            "Threshold": threshold,

            "OOF_AP": oof_ap,
            "OOF_F2": oof_f2,

            **metrics,

            "Default_Recall": default_metrics["Recall"],
            "Default_F2": default_metrics["F2"],

            "CV_Time": cv_time,
            "Training_Time": training_time
        })

        # Save model and threshold
        joblib.dump({
            "model": model,
            "features": features,
            "threshold": threshold,
            "target": TARGET,
            "failure_horizon": 20,
            "subset": "FD001",
            "failure_cycle_excluded": True

        }, MODEL_DIR /
            f"FD001_{name}_classifier.joblib"
        )

        # Save validation predictions
        pred_df = val[
            ["engine_id", "cycle", "RUL", TARGET]
        ].copy()

        pred_df["Model"] = name
        pred_df["Failure_Score"] = probabilities

        pred_df["Predicted_Class"] = (
            probabilities >= threshold
        ).astype(int)

        predictions.append(pred_df)

        # Precision-recall curve
        precision, recall, _ = precision_recall_curve(
            y_val,
            probabilities
        )

        ax.plot(
            recall,
            precision,
            label=(
                f"{name} "
                f"(AP={metrics['Average_Precision']:.3f})"
            )
        )

        print(f"Accuracy: {metrics['Accuracy']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall: {metrics['Recall']:.4f}")
        print(f"F1: {metrics['F1']:.4f}")
        print(f"F2: {metrics['F2']:.4f}")
        print(f"ROC AUC: {metrics['ROC_AUC']:.4f}")
        print(f"Average Precision: {metrics['Average_Precision']:.4f}")

        print(f"False negatives: {metrics['FN']}")
        print(f"False positives: {metrics['FP']}")

        # Confusion matrix
        matrix = np.array([
            [metrics["TN"], metrics["FP"]],
            [metrics["FN"], metrics["TP"]]
        ])

        plt.figure(figsize=(7, 6))

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Non-critical", "Near failure"],
            yticklabels=["Non-critical", "Near failure"]
        )

        plt.title(f"{name} - Confusion Matrix")
        plt.xlabel("Predicted Class")
        plt.ylabel("Actual Class")
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR /
            f"FD001_{name}_confusion_matrix.png",
            dpi=300
        )

        plt.close()

    # Save precision-recall comparison
    ax.axhline(
        y_val.mean(),
        linestyle="--",
        color="gray",
        label="Random baseline"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Failure Prediction - Precision Recall Curves")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "FD001_precision_recall_comparison.png",
        dpi=300
    )

    plt.close(fig)

    # Save all results
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "OOF_AP",
        ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        METRICS_DIR / "FD001_classification_results.csv",
        index=False
    )

    pd.concat(
        predictions,
        ignore_index=True
    ).to_csv(
        METRICS_DIR / "FD001_classification_predictions.csv",
        index=False
    )

    columns = [
        "Model",
        "Threshold",
        "OOF_AP",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "F2",
        "ROC_AUC",
        "Average_Precision",
        "FN",
        "FP"
    ]

    print("\n========== FINAL CLASSIFICATION COMPARISON ==========")

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== BEST OOF CLASSIFIER ==========")

    print(results_df.iloc[0].to_string())

    print("\n========== CLASSIFICATION COMPLETED ==========")


if __name__ == "__main__":
    main()
