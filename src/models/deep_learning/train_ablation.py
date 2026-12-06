
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.models.deep_learning.predictai_ablation import (
    AblationNet
)

from src.models.deep_learning.dataset import (
    get_dataloaders
)

from src.models.deep_learning.train import (
    set_seed,
    ROOT,
    MODEL_DIR,
    METRICS_DIR,
    FIGURE_DIR
)

from src.models.deep_learning.train_multitask import (
    evaluate
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUL_CAP = 125
PATIENCE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

ABLATION_DIR = MODEL_DIR / "ablation"
ABLATION_DIR.mkdir(parents=True, exist_ok=True)

EXPERIMENTS = {

    "A1_full": ("full", 0.15),

    "A2_no_attention": ("no_attention", 0.15),

    "A3_no_ann": ("no_ann", 0.15),

    "A4_rul_only": ("full", 0.0),

    "A5_lambda005": ("full", 0.05),

    "A6_lambda030": ("full", 0.30)
}

RUL_METRICS = [
    "MAE",
    "RMSE",
    "R2",
    "Endpoint_MAE",
    "Endpoint_RMSE",
    "NASA_Score",
    "Multi_Endpoint_RMSE",
    "Near_Failure_RMSE"
]


# 1. Multi-task training
def train_epoch(
    model,
    loader,
    optimizer,
    bce,
    loss_weight,
    device
):

    model.train()

    total_loss = 0.0
    samples = 0

    for batch in loader:

        x = batch["X"].to(device)

        target_rul = (
            batch["y_rul_capped"].to(device)
            / RUL_CAP
        )

        optimizer.zero_grad(set_to_none=True)

        rul, logits, _ = model(x)

        rul_loss = nn.functional.mse_loss(
            rul, target_rul
        )

        if loss_weight > 0:

            labels = batch["y_failure"].to(device)
            mask = batch["failure_mask"].to(device)

            losses = bce(logits, labels)

            failure_loss = (
                (losses * mask).sum()
                / mask.sum().clamp_min(1)
            )

            loss = rul_loss + loss_weight * failure_loss

        else:

            # Regression-only training
            loss = rul_loss

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        total_loss += loss.item() * len(x)
        samples += len(x)

    return total_loss / samples


# 2. Train one configuration
def run_experiment(
    name, variant, weight,
    epochs, device, seed
):

    set_seed(seed)

    train_loader, val_loader = get_dataloaders(
        batch_size=128, seed=seed
    )

    with open(ROOT / "configs/FD001_sequences.json") as f:
        config = json.load(f)

    assert config["rul_cap"] == RUL_CAP

    model = AblationNet(
        num_features=config["num_features"],
        seq_len=config["sequence_length"],
        variant=variant
    ).to(device)

    # Disable the unused classifier for single-task learning
    if weight == 0:

        for param in model.failure_head.parameters():
            param.requires_grad = False

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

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

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    prefix = f"FD001_{name}_seed{seed}"

    path = ABLATION_DIR / f"{prefix}_best.pt"

    history = []
    best_score = float("inf")
    best_epoch = 0
    counter = 0

    print(f"\n========== {name} ==========")
    print("Variant:", variant)
    print("Loss weight:", weight)
    print("Trainable parameters:", parameters)

    start = time.perf_counter()

    for epoch in range(1, epochs + 1):

        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            bce,
            weight,
            device
        )

        metrics, _, _, _ = evaluate(
            model, val_loader, device
        )

        # Ignore the untrained classifier in A4
        if weight == 0:

            metrics = {
                k: metrics[k]
                for k in RUL_METRICS
            }

        score = float(
            metrics["Multi_Endpoint_RMSE"]
        )

        scheduler.step(score)

        history.append({
            "Epoch": epoch,
            "Train_Loss": loss,
            **metrics
        })

        message = (
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {loss:.5f} | "
            f"Endpoint RMSE: "
            f"{metrics['Endpoint_RMSE']:.4f} | "
            f"Multi RMSE: {score:.4f} | "
            f"NASA: {metrics['NASA_Score']:.2f}"
        )

        if weight > 0:
            message += (
                f" | F1: {metrics['F1']:.4f}"
                f" | AP: "
                f"{metrics['Average_Precision']:.4f}"
            )

        print(message, flush=True)

        if score < best_score:

            best_score = float(score)
            best_epoch = epoch
            counter = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "AblationNet",
                "variant": variant,
                "experiment": name,
                "num_features": config["num_features"],
                "features": config["features"],
                "sequence_length": config["sequence_length"],
                "rul_cap": RUL_CAP,
                "classification_weight": float(weight),
                "pos_weight": float(pos_weight),
                "threshold": 0.5 if weight > 0 else None,
                "epoch": epoch,
                "seed": seed,
                "selection_score": best_score

            }, path)

        else:
            counter += 1

        pd.DataFrame(history).to_csv(
            METRICS_DIR / f"{prefix}_history.csv",
            index=False
        )

        if counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    elapsed = time.perf_counter() - start

    # Restore best checkpoint
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    metrics, rul, failure, attention = evaluate(
        model, val_loader, device
    )

    if weight == 0:

        metrics = {
            k: metrics[k]
            for k in RUL_METRICS
        }

    result = {
        "Experiment": name,
        "Variant": variant,
        "Seed": seed,
        "Classification_Weight": weight,
        "Parameters": parameters,
        "Best_Epoch": best_epoch,
        "Epochs_Trained": len(history),
        **metrics,
        "Training_Time": elapsed
    }

    # Save predictions
    ds = val_loader.dataset

    predictions = pd.DataFrame({
        "engine_id": ds.engine_id.numpy(),
        "cycle": ds.cycle.numpy(),
        "RUL": ds.y_rul.numpy(),
        "Predicted_RUL": rul,
        "Is_Endpoint": ds.is_endpoint.numpy(),
        "Is_Multi_Endpoint":
            ds.is_multi_endpoint.numpy()
    })

    if weight > 0:

        predictions["Actual_Failure"] = (
            ds.y_failure.numpy()
        )

        predictions["Failure_Score"] = failure

        predictions["Predicted_Failure"] = (
            failure >= 0.5
        ).astype(int)

        predictions["Failure_Mask"] = (
            ds.failure_mask.numpy()
        )

    predictions.to_csv(
        METRICS_DIR / f"{prefix}_predictions.csv",
        index=False
    )

    # Save genuine learned attention only
    if variant != "no_attention":

        np.savez_compressed(
            METRICS_DIR / f"{prefix}_attention.npz",
            attention=attention,
            engine_id=ds.engine_id.numpy(),
            cycle=ds.cycle.numpy()
        )

    pd.DataFrame([result]).to_csv(
        METRICS_DIR / f"{prefix}_ablation_result.csv",
        index=False
    )

    print(f"\n========== {name} BEST RESULTS ==========")

    print(pd.Series(result).to_string())

    return result


# 3. Main experiment
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=40
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(EXPERIMENTS),
        default=list(EXPERIMENTS)
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    device = torch.device(args.device)

    print("\n========== PREDICTAI-NET ABLATION ==========")
    print("Device:", device)
    print("Experiments:", args.experiments)
    print("Seed:", args.seed)

    for name in args.experiments:

        variant, weight = EXPERIMENTS[name]

        run_experiment(
            name,
            variant,
            weight,
            args.epochs,
            device,
            args.seed
        )

    # Combine completed experiments for this seed
    files = sorted(
        METRICS_DIR.glob(
            f"FD001_A*_seed{args.seed}_ablation_result.csv"
        )
    )

    results = pd.concat(
        [pd.read_csv(f) for f in files],
        ignore_index=True
    )

    results = results.sort_values(
        "Multi_Endpoint_RMSE"
    ).reset_index(drop=True)

    results.to_csv(
        METRICS_DIR /
        f"FD001_PredictAINet_ablation_seed{args.seed}.csv",
        index=False
    )

    # Performance visualization
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6)
    )

    for ax, metric in zip(
        axes,
        ["Endpoint_RMSE", "Multi_Endpoint_RMSE"]
    ):

        ax.barh(
            results["Experiment"],
            results[metric],
            color="steelblue"
        )

        ax.invert_yaxis()
        ax.set_xlabel("RMSE (cycles)")
        ax.set_title(metric)
        ax.grid(axis="x", alpha=0.2)

    fig.suptitle("PredictAI-Net - Ablation Study")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR /
        f"FD001_PredictAINet_ablation_seed{args.seed}.png",
        dpi=300
    )

    plt.close(fig)

    columns = [
        "Experiment",
        "Parameters",
        "Classification_Weight",
        "Best_Epoch",
        "Endpoint_RMSE",
        "Multi_Endpoint_RMSE",
        "NASA_Score",
        "Near_Failure_RMSE",
        "Precision",
        "Recall",
        "F1",
        "F2",
        "Average_Precision"
    ]

    print("\n========== FINAL PREDICTAI ABLATION COMPARISON ==========")

    print(
        results.reindex(columns=columns)
        .round(4)
        .to_string(index=False)
    )

    print("\n========== BEST RUL CONFIGURATION ==========")

    print(results.iloc[0].to_string())

    print("\n========== ABLATION COMPLETED ==========")


if __name__ == "__main__":
    main()
