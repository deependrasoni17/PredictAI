
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

METRICS_DIR = ROOT / "results" / "metrics"
FIGURE_DIR = ROOT / "results" / "figures"

SEEDS = [42, 123, 2026]
EXPERIMENT = "A6_lambda030"

STAGES = ["Healthy", "Degrading", "Critical"]


def main():

    print("\n========== TEMPORAL ATTENTION ANALYSIS ==========")

    attention_list = []
    prediction_list = []
    metadata = None

    for seed in SEEDS:

        prefix = f"FD001_{EXPERIMENT}_seed{seed}"

        with np.load(
            METRICS_DIR / f"{prefix}_attention.npz"
        ) as data:

            attention = data["attention"]

            engine_ids = data["engine_id"]
            cycles = data["cycle"]

        pred = pd.read_csv(
            METRICS_DIR / f"{prefix}_predictions.csv"
        )

        # Verify correct sample alignment
        assert np.array_equal(
            engine_ids, pred["engine_id"].to_numpy()
        )

        assert np.array_equal(
            cycles, pred["cycle"].to_numpy()
        )

        assert attention.shape == (len(pred), 30)

        assert np.isfinite(attention).all()

        assert np.allclose(
            attention.sum(axis=1),
            1,
            atol=1e-5
        )

        if metadata is None:

            metadata = pred[
                ["engine_id", "cycle", "RUL"]
            ].copy()

        else:

            assert metadata.equals(
                pred[["engine_id", "cycle", "RUL"]]
            )

        attention_list.append(attention)
        prediction_list.append(pred)

        print(f"Seed {seed}:", attention.shape)

    # Average descriptive attention weights
    # across the three trained models
    all_attention = np.stack(attention_list)

    mean_attention = all_attention.mean(axis=0)

    positions = np.arange(-29, 1)

    attention_df = pd.DataFrame(
        mean_attention,
        columns=positions
    )

    data = pd.concat(
        [
            metadata.reset_index(drop=True),
            attention_df
        ],
        axis=1
    )

    # Exclude padded windows and actual failure cycle
    data = data[
        (data["cycle"] >= 30) &
        (data["RUL"] > 0)
    ].copy()

    data["Stage"] = np.select(
        [
            data["RUL"] >= 100,
            data["RUL"] > 20
        ],
        [
            "Healthy",
            "Degrading"
        ],
        default="Critical"
    )

    # 1. Equal weighting of engines within each stage
    profiles = []

    for stage in STAGES:

        group = data[data["Stage"] == stage]

        engine_profiles = (
            group.groupby("engine_id")[list(positions)]
            .mean()
        )

        profile = engine_profiles.mean(axis=0)

        profiles.append(profile)

        print(
            stage,
            "| Observations:", len(group),
            "| Engines:", len(engine_profiles),
            "| Final 5-cycle attention:",
            round(profile.iloc[-5:].sum(), 5)
        )

    profile_df = pd.DataFrame(
        profiles,
        index=STAGES
    )

    profile_df.to_csv(
        METRICS_DIR /
        "FD001_A6_attention_by_stage.csv"
    )

    # 2. Attention heatmap
    plt.figure(figsize=(15, 4))

    sns.heatmap(
        profile_df,
        cmap="Blues",
        cbar_kws={"label": "Attention weight"}
    )

    plt.title("PredictAI-Net - Attention by Health Stage")
    plt.xlabel("Cycles relative to current prediction")
    plt.ylabel("Health stage")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_attention_heatmap.png",
        dpi=300
    )

    plt.close()

    # 3. Average attention profiles
    plt.figure(figsize=(12, 6))

    for stage in STAGES:

        plt.plot(
            positions,
            profile_df.loc[stage].to_numpy(),
            marker=".",
            label=stage
        )

    plt.axhline(
        1 / 30,
        linestyle="--",
        color="gray",
        label="Uniform attention"
    )

    plt.xlabel("Relative operating cycle")
    plt.ylabel("Mean attention weight")
    plt.title("Attention Across Degradation Stages")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_attention_profiles.png",
        dpi=300
    )

    plt.close()

    # 4. Individual prediction at RUL = 10
    candidates = metadata.index[
        (metadata["RUL"] == 10) &
        (metadata["cycle"] >= 30)
    ]

    i = int(candidates[0])

    print("\n========== INDIVIDUAL ATTENTION ==========")

    print(metadata.iloc[i].to_string())

    plt.figure(figsize=(12, 6))

    for k, seed in enumerate(SEEDS):

        plt.plot(
            positions,
            all_attention[k, i],
            alpha=0.7,
            label=f"Seed {seed}"
        )

        print(
            f"Seed {seed} | "
            f"Predicted RUL: "
            f"{prediction_list[k].iloc[i]['Predicted_RUL']:.4f} | "
            f"Failure score: "
            f"{prediction_list[k].iloc[i]['Failure_Score']:.4f}"
        )

    plt.plot(
        positions,
        mean_attention[i],
        linewidth=3,
        color="black",
        label="Mean attention"
    )

    plt.xlabel("Relative operating cycle")
    plt.ylabel("Attention weight")
    plt.title("Individual Engine - Temporal Attention")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR /
        "FD001_A6_individual_attention.png",
        dpi=300
    )

    plt.close()

    print("\n========== ATTENTION ANALYSIS COMPLETED ==========")


if __name__ == "__main__":
    main()
