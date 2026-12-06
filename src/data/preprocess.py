
import json
import pandas as pd

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

from src.data.load_data import load_dataset
from src.data.create_targets import create_rul_target


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_DIR.mkdir(parents=True, exist_ok=True)


# Configuration
SUBSET = "FD001"
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
RUL_CAP = 125


def preprocess_data():

    # 1. Load dataset
    train_df, test_df, rul_df = load_dataset(SUBSET)

    # 2. Sort observations chronologically
    train_df = train_df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    test_df = test_df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    # 3. Create training targets
    train_df = create_rul_target(
        train_df,
        rul_cap=RUL_CAP
    )

    # 4. Engine-wise train-validation split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE
    )

    train_idx, val_idx = next(
        splitter.split(
            train_df,
            groups=train_df["engine_id"]
        )
    )

    train = train_df.iloc[train_idx].copy()
    val = train_df.iloc[val_idx].copy()

    # 5. Verify no engine-level data leakage
    train_engines = set(train["engine_id"])
    val_engines = set(val["engine_id"])

    overlap = train_engines.intersection(val_engines)

    assert len(overlap) == 0, "Data leakage detected!"

    # 6. Identify candidate features
    candidate_features = (
        [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    # 7. Identify constant features using training only
    constant_features = [
        col for col in candidate_features
        if train[col].nunique() <= 1
    ]

    selected_features = [
        col for col in candidate_features
        if col not in constant_features
    ]

    # Keep cycle as an additional predictive feature
    feature_columns = ["cycle"] + selected_features

    # 8. Remove constant features
    train = train.drop(columns=constant_features)
    val = val.drop(columns=constant_features)
    test = test_df.drop(columns=constant_features)

    # 9. Save processed datasets
    train.to_csv(
        PROCESSED_DIR / f"{SUBSET}_train.csv",
        index=False
    )

    val.to_csv(
        PROCESSED_DIR / f"{SUBSET}_val.csv",
        index=False
    )

    test.to_csv(
        PROCESSED_DIR / f"{SUBSET}_test.csv",
        index=False
    )

    # Save official test RUL separately
    rul_df.to_csv(
        PROCESSED_DIR / f"{SUBSET}_test_rul.csv",
        index=False
    )

    # 10. Save preprocessing configuration
    config = {
        "subset": SUBSET,
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
        "rul_cap": RUL_CAP,
        "failure_horizon": 20,
        "constant_features": constant_features,
        "feature_columns": feature_columns,
        "train_engine_ids": sorted(
            int(i) for i in train_engines
        ),
        "val_engine_ids": sorted(
            int(i) for i in val_engines
        )
    }

    with open(
        CONFIG_DIR / f"{SUBSET}_preprocessing.json",
        "w"
    ) as f:
        json.dump(config, f, indent=4)

    # 11. Display results
    print("\n========== DATA PREPROCESSING ==========")

    print("\nTraining shape:", train.shape)
    print("Validation shape:", val.shape)
    print("Testing shape:", test.shape)

    print("\nTraining engines:", len(train_engines))
    print("Validation engines:", len(val_engines))
    print("Testing engines:", test["engine_id"].nunique())

    print("\nOverlapping engines:", len(overlap))

    print("\nRemoved constant features:")
    print(constant_features)

    print("\nNumber of removed features:",
          len(constant_features))

    print("\nSelected features:")
    print(feature_columns)

    print("\nNumber of selected features:",
          len(feature_columns))

    print("\nTraining failure class distribution:")
    print(
        train["failure_within_20"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\nValidation failure class distribution:")
    print(
        val["failure_within_20"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n========== PREPROCESSING COMPLETED ==========")
    print("Processed data saved in:", PROCESSED_DIR)
    print("Configuration saved in:", CONFIG_DIR)

    return train, val, test, config


if __name__ == "__main__":
    preprocess_data()
