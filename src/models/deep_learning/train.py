
import argparse
import random
import time
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from src.models.deep_learning.dataset import get_dataloaders

from src.models.deep_learning.architectures import (
    build_model,
    count_parameters
)

from src.evaluation.metrics import regression_metrics


ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = ROOT / "models" / "deep_learning"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
RUL_CAP = 125
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 8


def set_seed(seed=RANDOM_STATE):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 1. Train one epoch
def train_one_epoch(model, loader, optimizer, device):

    model.train()

    criterion = nn.MSELoss()

    total_loss = 0.0
    total_samples = 0

    for batch in loader:

        x = batch["X"].to(device)

        y = (
            batch["y_rul_capped"].to(device)
            / RUL_CAP
        )

        optimizer.zero_grad(set_to_none=True)

        predictions = model(x)

        loss = criterion(predictions, y)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * len(x)
        total_samples += len(x)

    return total_loss / total_samples


# 2. Validation evaluation
@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    criterion = nn.MSELoss(reduction="sum")

    predictions = []
    total_loss = 0.0

    for batch in loader:

        x = batch["X"].to(device)

        y = (
            batch["y_rul_capped"].to(device)
            / RUL_CAP
        )

        output = model(x)

        total_loss += criterion(output, y).item()

        predictions.append(
            output.cpu().numpy() * RUL_CAP
        )

    y_pred = np.maximum(
        np.concatenate(predictions), 0
    )

    if not np.isfinite(y_pred).all():
        raise RuntimeError("Non-finite predictions")

    dataset = loader.dataset

    y_true = dataset.y_rul.numpy()

    endpoints = dataset.is_endpoint.numpy()

    multi_endpoints = (
        dataset.is_multi_endpoint.numpy()
    )

    near_failure = y_true <= 30

    overall = regression_metrics(y_true, y_pred)

    endpoint = regression_metrics(
        y_true[endpoints],
        y_pred[endpoints]
    )

    multi = regression_metrics(
        y_true[multi_endpoints],
        y_pred[multi_endpoints]
    )

    critical = regression_metrics(
        y_true[near_failure],
        y_pred[near_failure]
    )

    metrics = {
        "MAE": overall["MAE"],
        "RMSE": overall["RMSE"],
        "R2": overall["R2"],

        "Endpoint_MAE": endpoint["MAE"],
        "Endpoint_RMSE": endpoint["RMSE"],
        "NASA_Score": endpoint["NASA_Score"],

        "Multi_Endpoint_RMSE": multi["RMSE"],
        "Near_Failure_RMSE": critical["RMSE"],

        "Val_Loss": total_loss / len(dataset)
    }

    return metrics, y_pred


# 3. Train an individual architecture
def train_model(name, epochs, batch_size, device):

    set_seed()

    train_loader, val_loader = get_dataloaders(
        batch_size=batch_size
    )

    with open(ROOT / "configs/FD001_sequences.json") as f:
        config = json.load(f)

    assert config["rul_cap"] == RUL_CAP

    model = build_model(
        name,
        num_features=config["num_features"],
        seq_len=config["sequence_length"]
    ).to(device)

    parameters = count_parameters(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    model_path = MODEL_DIR / f"FD001_{name}_best.pt"

    history = []

    best_score = float("inf")
    best_epoch = 0
    counter = 0

    print(f"\n========== TRAINING {name} ==========")
    print("Device:", device)
    print("Trainable parameters:", parameters)

    start = time.perf_counter()

    for epoch in range(1, epochs + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device
        )

        metrics, _ = evaluate(
            model,
            val_loader,
            device
        )

        # Checkpoint selection across 60 lifecycle cutoffs
        score = metrics["Multi_Endpoint_RMSE"]

        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(score)

        history.append({
            "Epoch": epoch,
            "Train_Loss": train_loss,
            "Learning_Rate": current_lr,
            **metrics
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {train_loss:.5f} | "
            f"Val Loss: {metrics['Val_Loss']:.5f} | "
            f"Endpoint RMSE: "
            f"{metrics['Endpoint_RMSE']:.4f} | "
            f"Multi RMSE: {score:.4f} | "
            f"NASA: {metrics['NASA_Score']:.2f}",
            flush=True
        )

        if score < best_score:

            best_score = score
            best_epoch = epoch
            counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": name,
                "num_features": config["num_features"],
                "features": config["features"],
                "sequence_length": config["sequence_length"],
                "rul_cap": RUL_CAP,
                "epoch": epoch,
                "selection_score": float(best_score)

            }, model_path)

        else:

            counter += 1

            if counter >= PATIENCE:

                print("Early stopping triggered.")
                break

        # Save training history after every epoch
        pd.DataFrame(history).to_csv(
            METRICS_DIR / f"FD001_{name}_history.csv",
            index=False
        )

    training_time = time.perf_counter() - start

    # Restore best checkpoint
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    metrics, y_pred = evaluate(
        model,
        val_loader,
        device
    )

    result = {
        "Model": name,
        "Parameters": parameters,
        "Features": config["num_features"],
        "Sequence_Length": config["sequence_length"],
        "RUL_Cap": RUL_CAP,
        "Best_Epoch": best_epoch,
        "Epochs_Trained": len(history),
        **metrics,
        "Training_Time": training_time,
        "Device": str(device)
    }

    pd.DataFrame([result]).to_csv(
        METRICS_DIR / f"FD001_DL_{name}_result.csv",
        index=False
    )

    # Save validation predictions
    dataset = val_loader.dataset

    pd.DataFrame({
        "engine_id": dataset.engine_id.numpy(),
        "cycle": dataset.cycle.numpy(),
        "RUL": dataset.y_rul.numpy(),
        "Predicted_RUL": y_pred,
        "Is_Endpoint": dataset.is_endpoint.numpy(),
        "Is_Multi_Endpoint":
            dataset.is_multi_endpoint.numpy()

    }).to_csv(
        METRICS_DIR / f"FD001_DL_{name}_predictions.csv",
        index=False
    )

    # Save final history
    history_df = pd.DataFrame(history)

    history_df.to_csv(
        METRICS_DIR / f"FD001_{name}_history.csv",
        index=False
    )

    # Training curves
    fig, axes = plt.subplots(
        1, 2, figsize=(14, 5)
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["Train_Loss"],
        label="Training"
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["Val_Loss"],
        label="Validation"
    )

    axes[0].set_title("Normalized MSE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        history_df["Epoch"],
        history_df["Endpoint_RMSE"],
        label="Endpoint RMSE"
    )

    axes[1].plot(
        history_df["Epoch"],
        history_df["Multi_Endpoint_RMSE"],
        label="Multiple Endpoint RMSE"
    )

    axes[1].axvline(
        best_epoch,
        linestyle="--",
        label="Best checkpoint"
    )

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (cycles)")
    axes[1].legend()

    fig.suptitle(f"FD001 - {name} Training")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"FD001_{name}_training_curves.png",
        dpi=300
    )

    plt.close(fig)

    print(f"\n========== {name} BEST RESULTS ==========")

    print(
        pd.Series(result)
        .to_string()
    )

    return result


# 4. Main pipeline
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        choices=["ANN", "CNN1D", "LSTM", "GRU",  "CNNLSTM", "Transformer"],
        default=["ANN", "CNN1D", "LSTM", "GRU"]
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device(args.device)

    # Limit CPU usage on the shared SPC server
    torch.set_num_threads(2)

    print("\n========== DEEP LEARNING TRAINING ==========")

    print("Device:", device)
    print("Models:", args.models)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)

    for name in args.models:

        train_model(
            name,
            args.epochs,
            args.batch_size,
            device
        )

    # Combine all completed DL model experiments
    result_files = sorted(
        METRICS_DIR.glob("FD001_DL_*_result.csv")
    )

    comparison = pd.concat(
        [pd.read_csv(path) for path in result_files],
        ignore_index=True
    )

    comparison = comparison.sort_values(
        "Multi_Endpoint_RMSE"
    ).reset_index(drop=True)

    comparison.to_csv(
        METRICS_DIR / "FD001_DL_comparison.csv",
        index=False
    )

    columns = [
        "Model",
        "Parameters",
        "Best_Epoch",
        "MAE",
        "RMSE",
        "R2",
        "Endpoint_RMSE",
        "NASA_Score",
        "Multi_Endpoint_RMSE",
        "Near_Failure_RMSE"
    ]

    print("\n========== FINAL DL COMPARISON ==========")

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
