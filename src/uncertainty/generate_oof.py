
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    average_precision_score
)

from torch.utils.data import Dataset, DataLoader

from src.data.prepare_sequences import create_sequences

from src.models.train_baselines import (
    validation_endpoints
)

from src.models.tune_models import (
    get_cutoff_indices
)

from src.models.deep_learning.predictai_ablation import (
    AblationNet
)

from src.models.deep_learning.train_ablation import (
    train_epoch
)

from src.models.deep_learning.train import set_seed


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

METRICS_DIR = ROOT / "results" / "metrics"

SEEDS = [42, 123, 2026]

RUL_CAP = 125
CLASSIFICATION_WEIGHT = 0.30
BATCH_SIZE = 128
N_SPLITS = 3


# 1. Dataset for fold-specific sequences
class FoldDataset(Dataset):

    def __init__(self, data):

        self.data = {
            key: torch.from_numpy(value)
            for key, value in data.items()
        }

    def __len__(self):

        return len(self.data["X"])

    def __getitem__(self, index):

        return {
            key: value[index]
            for key, value in self.data.items()
        }


# 2. Create DataLoader
def make_loader(dataset, shuffle, seed=42):

    generator = torch.Generator()

    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        generator=generator
    )


# 3. Model prediction
@torch.no_grad()
def predict(model, loader, device):

    model.eval()

    rul_parts = []
    failure_parts = []

    for batch in loader:

        x = batch["X"].to(device)

        rul, logits, _ = model(x)

        rul_parts.append(
            rul.cpu().numpy() * RUL_CAP
        )

        failure_parts.append(
            torch.sigmoid(logits).cpu().numpy()
        )

    rul = np.maximum(
        np.concatenate(rul_parts), 0
    )

    failure = np.concatenate(failure_parts)

    assert np.isfinite(rul).all()
    assert np.isfinite(failure).all()

    return rul, failure


# 4. Train a fold-specific model
def fit_model(
    train_dataset,
    holdout_dataset,
    config,
    epochs,
    seed,
    device
):

    set_seed(seed)

    train_loader = make_loader(
        train_dataset,
        shuffle=True,
        seed=seed
    )

    holdout_loader = make_loader(
        holdout_dataset,
        shuffle=False
    )

    model = AblationNet(
        num_features=config["num_features"],
        seq_len=config["sequence_length"],
        variant="full"
    ).to(device)

    # Class weight from current training fold only
    labels = train_dataset.data["y_failure"][
        train_dataset.data["failure_mask"]
    ]

    pos = int((labels == 1).sum().item())

    neg = int((labels == 0).sum().item())

    assert pos > 0 and neg > 0

    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            neg / pos,
            dtype=torch.float32,
            device=device
        ),
        reduction="none"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    # Fixed training budget:
    # held-out fold is never used for model selection
    for epoch in range(1, epochs + 1):

        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            bce,
            CLASSIFICATION_WEIGHT,
            device
        )

        print(
            f"Seed {seed} | "
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {loss:.6f}",
            flush=True
        )

    rul, failure = predict(
        model,
        holdout_loader,
        device
    )

    del model, optimizer

    return rul, failure


# 5. Main grouped OOF pipeline
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    args = parser.parse_args()

    assert args.epochs >= 1

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA unavailable")

    device = torch.device(args.device)

    torch.set_num_threads(2)

    with open(
        ROOT / "configs/FD001_sequences.json"
    ) as f:

        config = json.load(f)

    features = config["features"]

    assert config["rul_cap"] == RUL_CAP

    # Read only the original 80 training engines
    data = pd.read_csv(
        DATA_DIR / "FD001_train.csv"
    )

    data = data.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    # Define evaluation cutoffs once
    data["Is_Endpoint"] = data.index.isin(
        validation_endpoints(data)
    )

    data["Is_Multi_Endpoint"] = data.index.isin(
        get_cutoff_indices(data)
    )

    groups = data["engine_id"].to_numpy()

    splitter = GroupKFold(n_splits=N_SPLITS)

    fold_results = []

    start = time.perf_counter()

    print("\n========== GROUPED OOF GENERATION ==========")

    print("Device:", device)
    print("Training observations:", len(data))
    print("Independent engines:", data["engine_id"].nunique())
    print("Folds:", N_SPLITS)
    print("Seeds:", SEEDS)
    print("Epochs per model:", args.epochs)

    # 6. Grouped cross-validation
    for fold, (train_idx, holdout_idx) in enumerate(
        splitter.split(data, groups=groups),
        start=1
    ):

        train_df = data.iloc[train_idx].copy()

        holdout_df = data.iloc[holdout_idx].copy()

        train_engines = set(train_df["engine_id"])

        holdout_engines = set(holdout_df["engine_id"])

        assert train_engines.isdisjoint(
            holdout_engines
        )

        print(f"\n========== FOLD {fold} ==========")

        print("Training engines:", len(train_engines))

        print("Held-out engines:", len(holdout_engines))

        # IMPORTANT:
        # Fit the scaler on current training engines only
        scaler = StandardScaler()

        scaler.fit(train_df[features])

        train_sequences = create_sequences(
            train_df,
            features,
            scaler
        )

        holdout_sequences = create_sequences(
            holdout_df,
            features,
            scaler
        )

        train_dataset = FoldDataset(
            train_sequences
        )

        holdout_dataset = FoldDataset(
            holdout_sequences
        )

        rul_predictions = []
        failure_predictions = []

        # Train three independent ensemble members
        for seed in SEEDS:

            print(f"\n----- Fold {fold}, Seed {seed} -----")

            rul, failure = fit_model(
                train_dataset,
                holdout_dataset,
                config,
                args.epochs,
                seed,
                device
            )

            rul_predictions.append(rul)

            failure_predictions.append(failure)

        # Fold-specific ensemble
        rul_stack = np.stack(rul_predictions)

        failure_stack = np.stack(
            failure_predictions
        )

        result = pd.DataFrame({
            "engine_id":
                holdout_sequences["engine_id"],

            "cycle":
                holdout_sequences["cycle"],

            "RUL":
                holdout_sequences["y_rul"],

            "Actual_Failure":
                holdout_sequences["y_failure"],

            "Failure_Mask":
                holdout_sequences["failure_mask"],

            "Is_Endpoint":
                holdout_sequences["is_endpoint"],

            "Is_Multi_Endpoint":
                holdout_sequences["is_multi_endpoint"],

            "Fold": fold,

            "Predicted_RUL":
                rul_stack.mean(axis=0),

            "RUL_Disagreement":
                rul_stack.std(axis=0, ddof=1),

            "Failure_Score":
                failure_stack.mean(axis=0),

            "Failure_Disagreement":
                failure_stack.std(axis=0, ddof=1)
        })

        for i, seed in enumerate(SEEDS):

            result[f"RUL_Seed_{seed}"] = rul_stack[i]

            result[f"Failure_Seed_{seed}"] = (
                failure_stack[i]
            )

        result["Absolute_Error"] = np.abs(
            result["RUL"] - result["Predicted_RUL"]
        )

        # Save each completed fold
        result.to_csv(
            METRICS_DIR /
            f"FD001_A6_oof_fold{fold}.csv",
            index=False
        )

        fold_results.append(result)

        endpoints = result[result["Is_Endpoint"]]

        valid = result[result["Failure_Mask"]]

        rmse = np.sqrt(
            mean_squared_error(
                endpoints["RUL"],
                endpoints["Predicted_RUL"]
            )
        )

        ap = average_precision_score(
            valid["Actual_Failure"],
            valid["Failure_Score"]
        )

        print(f"\nFold {fold} completed.")

        print("Held-out observations:", len(result))

        print("Endpoint RMSE:", round(rmse, 4))

        print("Average Precision:", round(ap, 4))

    # 7. Combine all OOF predictions
    oof = pd.concat(
        fold_results,
        ignore_index=True
    )

    oof = oof.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    # 8. Data integrity checks
    assert len(oof) == len(data)

    assert not oof.duplicated(
        ["engine_id", "cycle"]
    ).any()

    assert oof.groupby(
        "engine_id"
    )["Fold"].nunique().eq(1).all()

    pd.testing.assert_frame_equal(
        oof[["engine_id", "cycle"]],
        data[["engine_id", "cycle"]],
        check_dtype=False
    )

    assert oof["Is_Endpoint"].sum() == 80

    assert oof["Is_Multi_Endpoint"].sum() == 240

    assert np.isfinite(
        oof.select_dtypes(include="number")
        .to_numpy()
    ).all()

    oof.to_csv(
        METRICS_DIR /
        "FD001_A6_oof_predictions.csv",
        index=False
    )

    # 9. OOF performance diagnostics
    print("\n========== OOF REGRESSION ==========")

    rows = []

    for name, subset in [
        ("All", oof),
        ("Endpoints", oof[oof["Is_Endpoint"]]),
        ("Multi_Endpoints", oof[oof["Is_Multi_Endpoint"]]),
        ("Near_Failure", oof[oof["RUL"] <= 30])
    ]:

        actual = subset["RUL"]

        predicted = subset["Predicted_RUL"]

        rows.append({
            "Evaluation_Set": name,
            "Observations": len(subset),

            "MAE": mean_absolute_error(
                actual, predicted
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    actual, predicted
                )
            )
        })

    regression = pd.DataFrame(rows)

    regression.to_csv(
        METRICS_DIR /
        "FD001_A6_oof_regression.csv",
        index=False
    )

    print(
        regression.round(4).to_string(index=False)
    )

    # 10. Classification diagnostics
    valid = oof[oof["Failure_Mask"]]

    print("\n========== OOF CLASSIFICATION ==========")

    print("Valid observations:", len(valid))

    print(
        "Positive observations:",
        int(valid["Actual_Failure"].sum())
    )

    print(
        "Average Precision:",
        round(
            average_precision_score(
                valid["Actual_Failure"],
                valid["Failure_Score"]
            ),
            6
        )
    )

    elapsed = time.perf_counter() - start

    # Save experiment configuration
    oof_config = {
        "subset": "FD001",
        "experiment": "A6_lambda030",
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "learning_rate": 1e-3,
        "classification_weight": CLASSIFICATION_WEIGHT,
        "rul_cap": RUL_CAP,
        "scaling": "fold_specific",
        "group": "engine_id",
        "scheduler": None,
        "early_stopping": False,
        "training_time_seconds": elapsed
    }

    with open(
        ROOT / "configs/FD001_A6_oof.json",
        "w"
    ) as f:

        json.dump(oof_config, f, indent=4)

    print("\n========== OOF DATA VERIFICATION ==========")

    print("Total observations:", len(oof))

    print("Total engines:", oof["engine_id"].nunique())

    print("Endpoint observations:", oof["Is_Endpoint"].sum())

    print("Multiple endpoints:", oof["Is_Multi_Endpoint"].sum())

    print("Duplicate observations:", 0)

    print("Engine leakage within folds:", False)

    print("Total runtime (seconds):", round(elapsed, 2))

    print("\n========== OOF GENERATION COMPLETED ==========")


if __name__ == "__main__":
    main()
