
import argparse
import json

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from src.models.deep_learning.dataset import EngineDataset
from src.models.deep_learning.predictai_ablation import AblationNet


ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT / "models" / "deep_learning" / "ablation"
METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

SEEDS = [42, 123, 2026]
EXPERIMENT = "A6_lambda030"
RUL_CAP = 125


# 1. Load a trained model
def load_model(seed):

    path = (
        MODEL_DIR /
        f"FD001_{EXPERIMENT}_seed{seed}_best.pt"
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = AblationNet(
        num_features=checkpoint["num_features"],
        seq_len=checkpoint["sequence_length"],
        variant=checkpoint["variant"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # We only need gradients with respect to inputs
    model.requires_grad_(False)

    return model


# 2. Integrated Gradients for both prediction heads
def integrated_gradients(model, x, steps=64):

    baseline = torch.zeros_like(x)

    difference = x - baseline

    alpha = torch.linspace(
        0, 1, steps + 1
    ).view(-1, 1, 1, 1)

    # Shape: (steps + 1, batch, time, features)
    interpolated = (
        baseline.unsqueeze(0)
        + alpha * difference.unsqueeze(0)
    )

    batch_size, seq_len, num_features = x.shape

    inputs = interpolated.reshape(
        -1, seq_len, num_features
    ).detach().requires_grad_(True)

    rul, logits, _ = model(inputs)

    # Explain raw RUL output in operating cycles
    rul = rul * RUL_CAP

    rul_gradients = torch.autograd.grad(
        outputs=rul.sum(),
        inputs=inputs,
        retain_graph=True
    )[0]

    # Explain failure logits before sigmoid
    failure_gradients = torch.autograd.grad(
        outputs=logits.sum(),
        inputs=inputs
    )[0]

    def integrate(gradients):

        gradients = gradients.reshape(
            steps + 1,
            batch_size,
            seq_len,
            num_features
        )

        # Trapezoidal approximation
        average_gradients = (
            gradients[:-1] + gradients[1:]
        ).mean(dim=0) / 2

        return (
            difference * average_gradients
        ).detach()

    rul_ig = integrate(rul_gradients)
    failure_ig = integrate(failure_gradients)

    # Completeness verification
    with torch.no_grad():

        rul_x, logit_x, _ = model(x)

        rul_b, logit_b, _ = model(baseline)

        rul_delta = (
            rul_x - rul_b
        ) * RUL_CAP

        failure_delta = logit_x - logit_b

        rul_error = (
            rul_ig.sum(dim=(1, 2))
            - rul_delta
        ).abs()

        failure_error = (
            failure_ig.sum(dim=(1, 2))
            - failure_delta
        ).abs()

    return (
        rul_ig.numpy(),
        failure_ig.numpy(),
        rul_error.numpy(),
        failure_error.numpy()
    )


# 3. Global feature attribution plot
def plot_importance(df, column, filename, title):

    top = df.nlargest(15, column)

    plt.figure(figsize=(11, 8))

    sns.barplot(
        data=top,
        x=column,
        y="Feature",
        color="steelblue"
    )

    plt.title(title)
    plt.xlabel("Mean absolute attribution")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300
    )

    plt.close()


# 4. Main analysis
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps", type=int, default=64
    )

    args = parser.parse_args()

    assert args.steps >= 2

    torch.set_num_threads(2)

    with open(
        ROOT / "configs/FD001_sequences.json"
    ) as f:
        config = json.load(f)

    features = config["features"]

    dataset = EngineDataset("val")

    # Explain the same lifecycle cutoffs as SHAP
    valid = (
        dataset.is_multi_endpoint
        & (dataset.cycle >= 30)
        & dataset.failure_mask
    )

    indices = torch.where(valid)[0]

    X = dataset.X[indices]

    assert len(X) > 0

    # Individual engine used in attention analysis
    local_indices = torch.where(
        (dataset.engine_id == 1)
        & (dataset.cycle == 182)
    )[0]

    assert len(local_indices) == 1

    local_x = dataset.X[local_indices]

    global_rul = []
    global_failure = []

    local_rul = []
    local_failure = []

    diagnostics = []

    print("\n========== INTEGRATED GRADIENTS ==========")

    print("Global samples:", len(X))
    print("Input shape:", tuple(X.shape))
    print("Integration steps:", args.steps)
    print("Seeds:", SEEDS)

    for seed in SEEDS:

        print(f"\n========== SEED {seed} ==========")

        model = load_model(seed)

        rul_parts = []
        failure_parts = []

        rul_errors = []
        failure_errors = []

        # Small batches to limit memory usage
        for start in range(0, len(X), 4):

            batch = X[start:start + 4]

            r, f, re, fe = integrated_gradients(
                model,
                batch,
                steps=args.steps
            )

            rul_parts.append(r)
            failure_parts.append(f)

            rul_errors.extend(re)
            failure_errors.extend(fe)

        rul_attr = np.concatenate(rul_parts)

        failure_attr = np.concatenate(failure_parts)

        assert np.isfinite(rul_attr).all()
        assert np.isfinite(failure_attr).all()

        global_rul.append(rul_attr)
        global_failure.append(failure_attr)

        r, f, _, _ = integrated_gradients(
            model,
            local_x,
            steps=args.steps
        )

        local_rul.append(r[0])
        local_failure.append(f[0])

        diagnostics.append({
            "Seed": seed,
            "Steps": args.steps,
            "RUL_Mean_Error": np.mean(rul_errors),
            "RUL_Max_Error": np.max(rul_errors),
            "Failure_Mean_Error": np.mean(failure_errors),
            "Failure_Max_Error": np.max(failure_errors)
        })

        print("Attribution shape:", rul_attr.shape)

        print(
            "RUL mean completeness error:",
            round(float(np.mean(rul_errors)), 6)
        )

        print(
            "Failure mean completeness error:",
            round(float(np.mean(failure_errors)), 6)
        )

    # Shape: (seeds, samples, time, features)
    global_rul = np.stack(global_rul)

    global_failure = np.stack(global_failure)

    # 5. Global sensor importance
    # Sum absolute contributions over time,
    # then average across samples and seeds
    rul_importance = (
        np.abs(global_rul)
        .sum(axis=2)
        .mean(axis=(0, 1))
    )

    failure_importance = (
        np.abs(global_failure)
        .sum(axis=2)
        .mean(axis=(0, 1))
    )

    importance = pd.DataFrame({
        "Feature": features,
        "RUL_Importance": rul_importance,
        "Failure_Importance": failure_importance
    })

    importance["RUL_Rank"] = (
        importance["RUL_Importance"]
        .rank(ascending=False)
        .astype(int)
    )

    importance["Failure_Rank"] = (
        importance["Failure_Importance"]
        .rank(ascending=False)
        .astype(int)
    )

    importance.to_csv(
        METRICS_DIR / "FD001_A6_IG_importance.csv",
        index=False
    )

    print("\n========== TOP RUL FEATURES ==========")

    print(
        importance.nlargest(10, "RUL_Importance")
        .round(5).to_string(index=False)
    )

    print("\n========== TOP FAILURE FEATURES ==========")

    print(
        importance.nlargest(10, "Failure_Importance")
        .round(5).to_string(index=False)
    )

    # 6. Global feature importance plots
    plot_importance(
        importance,
        "RUL_Importance",
        "FD001_A6_IG_RUL_importance.png",
        "PredictAI-Net - RUL Feature Attribution"
    )

    plot_importance(
        importance,
        "Failure_Importance",
        "FD001_A6_IG_failure_importance.png",
        "PredictAI-Net - Failure Feature Attribution"
    )

    # 7. Temporal importance
    positions = np.arange(-29, 1)

    temporal_rul = (
        np.abs(global_rul)
        .sum(axis=3)
        .mean(axis=(0, 1))
    )

    temporal_failure = (
        np.abs(global_failure)
        .sum(axis=3)
        .mean(axis=(0, 1))
    )

    temporal_rul = temporal_rul / temporal_rul.sum()

    temporal_failure = (
        temporal_failure / temporal_failure.sum()
    )

    pd.DataFrame({
        "Relative_Cycle": positions,
        "RUL_Importance": temporal_rul,
        "Failure_Importance": temporal_failure
    }).to_csv(
        METRICS_DIR / "FD001_A6_IG_temporal.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        positions,
        temporal_rul,
        marker=".",
        label="RUL"
    )

    plt.plot(
        positions,
        temporal_failure,
        marker=".",
        label="Failure"
    )

    plt.axhline(
        1 / 30,
        color="gray",
        linestyle="--",
        label="Uniform reference"
    )

    plt.xlabel("Relative operating cycle")
    plt.ylabel("Normalized absolute attribution")
    plt.title("Integrated Gradients - Temporal Importance")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "FD001_A6_IG_temporal.png",
        dpi=300
    )

    plt.close()

    print("\n========== TEMPORAL IMPORTANCE ==========")

    print(
        "RUL final 5-cycle attribution:",
        round(float(temporal_rul[-5:].sum()), 5)
    )

    print(
        "Failure final 5-cycle attribution:",
        round(float(temporal_failure[-5:].sum()), 5)
    )

    # 8. Individual prediction explanation
    local_rul = np.mean(local_rul, axis=0)

    local_failure = np.mean(local_failure, axis=0)

    for name, attribution in [
        ("RUL", local_rul),
        ("Failure", local_failure)
    ]:

        plt.figure(figsize=(16, 8))

        sns.heatmap(
            attribution.T,
            cmap="RdBu",
            center=0,
            xticklabels=positions,
            yticklabels=features
        )

        plt.xlabel("Relative operating cycle")
        plt.ylabel("Input feature")

        plt.title(
            f"Engine 1, Cycle 182 - {name} Attribution"
        )

        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR /
            f"FD001_A6_IG_local_{name}.png",
            dpi=300
        )

        plt.close()

    # 9. Save attribution arrays
    np.savez_compressed(
        METRICS_DIR / "FD001_A6_IG_attributions.npz",
        rul_attributions=global_rul,
        failure_attributions=global_failure,
        local_rul=local_rul,
        local_failure=local_failure,
        features=np.asarray(features),
        seeds=np.asarray(SEEDS),
        engine_id=dataset.engine_id[indices].numpy(),
        cycle=dataset.cycle[indices].numpy()
    )

    # 10. Save numerical diagnostics
    diagnostics = pd.DataFrame(diagnostics)

    diagnostics.to_csv(
        METRICS_DIR / "FD001_A6_IG_diagnostics.csv",
        index=False
    )

    print("\n========== COMPLETENESS DIAGNOSTICS ==========")

    print(diagnostics.round(6).to_string(index=False))

    print("\n========== INTEGRATED GRADIENTS COMPLETED ==========")


if __name__ == "__main__":
    main()
