
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.models.deep_learning.predictai_net import PredictAINet
from src.models.deep_learning.dataset import get_dataloaders

from src.models.deep_learning.train import (
    set_seed,
    ROOT,
    MODEL_DIR,
    METRICS_DIR,
    FIGURE_DIR
)

from src.evaluation.metrics import regression_metrics

from src.models.train_classifiers import (
    evaluate as classification_metrics
)


RUL_CAP = 125
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 8

CLASSIFICATION_WEIGHT = 0.15
THRESHOLD = 0.5


# 1. Training
def train_epoch(
    model, loader, optimizer,
    bce, device
):

    model.train()

    total = np.zeros(3)
    samples = 0

    for batch in loader:

        x = batch["X"].to(device)

        y_rul = (
            batch["y_rul_capped"].to(device)
            / RUL_CAP
        )

        y_failure = batch["y_failure"].to(device)

        mask = batch["failure_mask"].to(device)

        optimizer.zero_grad(set_to_none=True)

        rul, logits, _ = model(x)

        rul_loss = nn.functional.mse_loss(
            rul, y_rul
        )

        # Exclude actual failure cycle
        failure_losses = bce(
            logits, y_failure
        )

        failure_loss = (
            (failure_losses * mask).sum()
            / mask.sum().clamp_min(1)
        )

        loss = (
            rul_loss
            + CLASSIFICATION_WEIGHT * failure_loss
        )

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        total += np.array([
            loss.item(),
            rul_loss.item(),
            failure_loss.item()
        ]) * len(x)

        samples += len(x)

    return total / samples


# 2. Validation
@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    rul_predictions = []
    failure_scores = []
    attention_weights = []

    for batch in loader:

        x = batch["X"].to(device)

        rul, logits, attention = model(x)

        rul_predictions.append(
            rul.cpu().numpy() * RUL_CAP
        )

        failure_scores.append(
            torch.sigmoid(logits).cpu().numpy()
        )

        attention_weights.append(
            attention.cpu().numpy()
        )

    rul_pred = np.maximum(
        np.concatenate(rul_predictions), 0
    )

    failure_pred = np.concatenate(
        failure_scores
    )

    attention = np.concatenate(
        attention_weights
    )

    assert np.isfinite(rul_pred).all()
    assert np.isfinite(failure_pred).all()

    ds = loader.dataset

    true_rul = ds.y_rul.numpy()

    endpoints = ds.is_endpoint.numpy()

    multi = ds.is_multi_endpoint.numpy()

    near_failure = true_rul <= 30

    overall = regression_metrics(
        true_rul, rul_pred
    )

    endpoint = regression_metrics(
        true_rul[endpoints],
        rul_pred[endpoints]
    )

    multi_metrics = regression_metrics(
        true_rul[multi],
        rul_pred[multi]
    )

    critical = regression_metrics(
        true_rul[near_failure],
        rul_pred[near_failure]
    )

    # Classification evaluation
    mask = ds.failure_mask.numpy()

    cls = classification_metrics(
        ds.y_failure.numpy()[mask].astype(int),
        failure_pred[mask],
        THRESHOLD
    )

    metrics = {
        "MAE": overall["MAE"],
        "RMSE": overall["RMSE"],
        "R2": overall["R2"],

        "Endpoint_MAE": endpoint["MAE"],
        "Endpoint_RMSE": endpoint["RMSE"],
        "NASA_Score": endpoint["NASA_Score"],

        "Multi_Endpoint_RMSE":
            multi_metrics["RMSE"],

        "Near_Failure_RMSE": critical["RMSE"],

        **cls
    }

    return (
        metrics,
        rul_pred,
        failure_pred,
        attention
    )


# 3. Main training pipeline
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=40
    )

    parser.add_argument(
        "--batch-size", type=int, default=128
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    args = parser.parse_args()

    set_seed(42)

    torch.set_num_threads(2)

    if (
        args.device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA unavailable")

    device = torch.device(args.device)

    train_loader, val_loader = get_dataloaders(
        batch_size=args.batch_size
    )

    with open(
        ROOT / "configs/FD001_sequences.json"
    ) as f:
        config = json.load(f)

    assert config["rul_cap"] == RUL_CAP

    model = PredictAINet(
        num_features=config["num_features"],
        seq_len=config["sequence_length"]
    ).to(device)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # Positive class weight from training data
    ds = train_loader.dataset

    labels = ds.y_failure[ds.failure_mask]

    pos = int((labels == 1).sum().item())
    neg = int((labels == 0).sum().item())

    pos_weight = neg / pos

    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            pos_weight,
            dtype=torch.float32,
            device=device
        ),
        reduction="none"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3
        )
    )

    checkpoint_path = (
        MODEL_DIR / "FD001_PredictAINet_best.pt"
    )

    history = []

    best_score = float("inf")
    best_epoch = 0
    counter = 0

    print("\n========== PREDICTAI-NET TRAINING ==========")
    print("Device:", device)
    print("Parameters:", parameters)
    print("Positive class weight:", pos_weight)
    print("Classification loss weight:", CLASSIFICATION_WEIGHT)
    print("Classification threshold:", THRESHOLD)

    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        loss, rul_loss, failure_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            bce,
            device
        )

        metrics, _, _, _ = evaluate(
            model, val_loader, device
        )

        # Same checkpoint criterion as previous DL models
        score = float(
            metrics["Multi_Endpoint_RMSE"]
        )

        scheduler.step(score)

        history.append({
            "Epoch": epoch,
            "Train_Loss": loss,
            "RUL_Loss": rul_loss,
            "Failure_Loss": failure_loss,
            **metrics
        })

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Loss: {loss:.5f} | "
            f"Endpoint RMSE: "
            f"{metrics['Endpoint_RMSE']:.4f} | "
            f"Multi RMSE: {score:.4f} | "
            f"Recall: {metrics['Recall']:.4f} | "
            f"F2: {metrics['F2']:.4f} | "
            f"AP: {metrics['Average_Precision']:.4f}",
            flush=True
        )

        if score < best_score:

            best_score = float(score)
            best_epoch = epoch
            counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "PredictAINet",
                "num_features": config["num_features"],
                "sequence_length": config["sequence_length"],
                "features": config["features"],
                "rul_cap": RUL_CAP,
                "epoch": epoch,
                "selection_score": best_score,
                "classification_weight":
                    CLASSIFICATION_WEIGHT,
                "pos_weight": float(pos_weight),
                "threshold": THRESHOLD

            }, checkpoint_path)

        else:

            counter += 1

        # Preserve history before early stopping
        pd.DataFrame(history).to_csv(
            METRICS_DIR /
            "FD001_PredictAINet_history.csv",
            index=False
        )

        if counter >= PATIENCE:

            print("Early stopping triggered.")
            break

    training_time = time.perf_counter() - start

    # 4. Restore best model
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    metrics, rul, failure, attention = evaluate(
        model, val_loader, device
    )

    result = {
        "Model": "PredictAINet",
        "Parameters": parameters,
        "Best_Epoch": best_epoch,
        "Epochs_Trained": len(history),
        "RUL_Cap": RUL_CAP,
        "Threshold": THRESHOLD,
        "Classification_Weight":
            CLASSIFICATION_WEIGHT,

        **metrics,

        "Training_Time": training_time,
        "Device": str(device)
    }

    pd.DataFrame([result]).to_csv(
        METRICS_DIR /
        "FD001_PredictAINet_result.csv",
        index=False
    )

    # 5. Save predictions
    ds = val_loader.dataset

    predictions = pd.DataFrame({
        "engine_id": ds.engine_id.numpy(),
        "cycle": ds.cycle.numpy(),
        "RUL": ds.y_rul.numpy(),
        "Predicted_RUL": rul,
        "Actual_Failure": ds.y_failure.numpy(),
        "Failure_Score": failure,

        "Predicted_Failure":
            (failure >= THRESHOLD).astype(int),

        "Failure_Mask": ds.failure_mask.numpy(),
        "Is_Endpoint": ds.is_endpoint.numpy(),
        "Is_Multi_Endpoint":
            ds.is_multi_endpoint.numpy()
    })

    predictions.to_csv(
        METRICS_DIR /
        "FD001_PredictAINet_predictions.csv",
        index=False
    )

    # Save attention weights for later analysis
    np.savez_compressed(
        METRICS_DIR /
        "FD001_PredictAINet_attention.npz",

        attention=attention,
        engine_id=ds.engine_id.numpy(),
        cycle=ds.cycle.numpy()
    )

    # 6. Training curves
    history_df = pd.DataFrame(history)

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5)
    )

    axes[0].plot(
        history_df["Epoch"],
        history_df["Train_Loss"],
        label="Total loss"
    )
    axes[0].plot(
        history_df["Epoch"],
        history_df["RUL_Loss"],
        label="RUL loss"
    )
    axes[0].plot(
        history_df["Epoch"],
        history_df["Failure_Loss"],
        label="Failure loss"
    )
    axes[0].set_title("Multi-task training losses")
    axes[0].legend()

    axes[1].plot(
        history_df["Epoch"],
        history_df["Endpoint_RMSE"],
        label="Endpoint RMSE"
    )
    axes[1].plot(
        history_df["Epoch"],
        history_df["Multi_Endpoint_RMSE"],
        label="Multi-endpoint RMSE"
    )
    axes[1].set_title("RUL performance")
    axes[1].legend()

    for metric in [
        "Precision", "Recall",
        "F2", "Average_Precision"
    ]:
        axes[2].plot(
            history_df["Epoch"],
            history_df[metric],
            label=metric
        )

    axes[2].set_title("Classification performance")
    axes[2].legend()

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.axvline(
            best_epoch,
            linestyle="--",
            color="gray"
        )
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        "FD001_PredictAINet_training_curves.png",
        dpi=300
    )

    plt.close(fig)

    print("\n========== PREDICTAI-NET FINAL RESULTS ==========")

    print(pd.Series(result).to_string())

    print("\n========== TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
