
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler

from src.models.train_baselines import validation_endpoints
from src.models.tune_models import get_cutoff_indices


# Project paths
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
SEQUENCE_DIR = ROOT / "data" / "sequences"
MODEL_DIR = ROOT / "models" / "deep_learning"
CONFIG_DIR = ROOT / "configs"

SEQUENCE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SUBSET = "FD001"
SEQUENCE_LENGTH = 30
RUL_CAP = 125


def create_sequences(df, features, scaler):

    sequences = []
    raw_targets = []
    capped_targets = []
    failure_targets = []
    failure_masks = []

    engine_ids = []
    cycles = []
    endpoint_masks = []
    multi_endpoint_masks = []

    for engine_id, engine in df.groupby(
        "engine_id", sort=True
    ):

        engine = engine.sort_values("cycle")

        values = scaler.transform(
            engine[features]
        ).astype(np.float32)

        rul = engine["RUL"].to_numpy(
            dtype=np.float32
        )

        failure = engine[
            "failure_within_20"
        ].to_numpy(dtype=np.float32)

        # Create a historical window for every cycle
        for i in range(len(engine)):

            indices = np.arange(
                i - SEQUENCE_LENGTH + 1,
                i + 1
            )

            # Left-pad with first available observation
            indices = np.maximum(indices, 0)

            sequence = values[indices]

            sequences.append(sequence)

            raw_targets.append(rul[i])

            capped_targets.append(
                min(rul[i], RUL_CAP)
            )

            failure_targets.append(failure[i])

            # Exclude actual failure cycle from
            # classification loss and evaluation
            failure_masks.append(rul[i] > 0)

            engine_ids.append(engine_id)

            cycles.append(
                engine["cycle"].iloc[i]
            )

            endpoint_masks.append(
                engine["Is_Endpoint"].iloc[i]
            )

            multi_endpoint_masks.append(
                engine["Is_Multi_Endpoint"].iloc[i]
            )

    return {
        "X": np.asarray(
            sequences, dtype=np.float32
        ),

        "y_rul": np.asarray(
            raw_targets, dtype=np.float32
        ),

        "y_rul_capped": np.asarray(
            capped_targets, dtype=np.float32
        ),

        "y_failure": np.asarray(
            failure_targets, dtype=np.float32
        ),

        "failure_mask": np.asarray(
            failure_masks, dtype=bool
        ),

        "engine_id": np.asarray(
            engine_ids, dtype=np.int32
        ),

        "cycle": np.asarray(
            cycles, dtype=np.int32
        ),

        "is_endpoint": np.asarray(
            endpoint_masks, dtype=bool
        ),

        "is_multi_endpoint": np.asarray(
            multi_endpoint_masks, dtype=bool
        )
    }


def main():

    print("\n========== SEQUENCE PREPARATION ==========")

    train = pd.read_csv(
        DATA_DIR / f"{SUBSET}_train.csv"
    )

    val = pd.read_csv(
        DATA_DIR / f"{SUBSET}_val.csv"
    )

    with open(
        CONFIG_DIR / f"{SUBSET}_features.json"
    ) as f:

        config = json.load(f)

    features = config["base_features"]

    assert set(
        train["engine_id"]
    ).isdisjoint(
        set(val["engine_id"])
    )

    # Fit scaler only on training data
    scaler = StandardScaler()

    scaler.fit(train[features])

    joblib.dump(
        scaler,
        MODEL_DIR / f"{SUBSET}_sequence_scaler.joblib"
    )

    # Preserve previous evaluation endpoints
    train["Is_Endpoint"] = False
    train["Is_Multi_Endpoint"] = False

    val["Is_Endpoint"] = val.index.isin(
        validation_endpoints(val)
    )

    val["Is_Multi_Endpoint"] = val.index.isin(
        get_cutoff_indices(val)
    )

    print("Sequence length:", SEQUENCE_LENGTH)
    print("Input features:", len(features))
    print("RUL cap:", RUL_CAP)

    for name, df in [
        ("train", train),
        ("val", val)
    ]:

        print(f"\n========== {name.upper()} ==========")

        data = create_sequences(
            df, features, scaler
        )

        # Data quality checks
        assert len(data["X"]) == len(df)

        assert np.isfinite(
            data["X"]
        ).all()

        assert data["X"].shape[1:] == (
            SEQUENCE_LENGTH,
            len(features)
        )

        output_path = (
            SEQUENCE_DIR /
            f"{SUBSET}_{name}_sequences.npz"
        )

        np.savez_compressed(
            output_path,
            **data
        )

        print("Input shape:", data["X"].shape)

        print(
            "Raw RUL shape:",
            data["y_rul"].shape
        )

        print(
            "Capped RUL shape:",
            data["y_rul_capped"].shape
        )

        print(
            "Failure labels:",
            data["y_failure"].shape
        )

        print(
            "Classification observations:",
            data["failure_mask"].sum()
        )

        print(
            "Evaluation endpoints:",
            data["is_endpoint"].sum()
        )

        print(
            "Multiple endpoints:",
            data["is_multi_endpoint"].sum()
        )

        print(
            "Number of engines:",
            len(np.unique(data["engine_id"]))
        )

        print(
            "Missing values:",
            np.isnan(data["X"]).sum()
        )

        print("Saved:", output_path.name)

    # Save sequence configuration
    sequence_config = {
        "subset": SUBSET,
        "sequence_length": SEQUENCE_LENGTH,
        "features": features,
        "num_features": len(features),
        "rul_cap": RUL_CAP,
        "failure_horizon": 20,
        "padding": "repeat_first_observation",
        "scaler": "StandardScaler"
    }

    with open(
        CONFIG_DIR / f"{SUBSET}_sequences.json",
        "w"
    ) as f:

        json.dump(
            sequence_config,
            f,
            indent=4
        )

    print("\n========== SEQUENCE PREPARATION COMPLETED ==========")


if __name__ == "__main__":
    main()
