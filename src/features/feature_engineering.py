
import json
import numpy as np
import pandas as pd

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"

SUBSET = "FD001"
WINDOW_SIZES = [5, 20]
LAG_STEPS = [1, 5]
EMA_SPAN = 10


def generate_features(df, sensor_columns):
    """
    Generate historical sensor features independently
    for each engine without using future observations.
    """

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    groups = df.groupby("engine_id", sort=False)

    new_features = {}

    for sensor in sensor_columns:

        sensor_group = groups[sensor]

        # 1. Rolling statistics
        for window in WINDOW_SIZES:

            new_features[f"{sensor}_mean_{window}"] = (
                sensor_group.transform(
                    lambda x: x.rolling(
                        window=window,
                        min_periods=1
                    ).mean()
                )
            )

            new_features[f"{sensor}_std_{window}"] = (
                sensor_group.transform(
                    lambda x: x.rolling(
                        window=window,
                        min_periods=1
                    ).std(ddof=0)
                )
            )

        # First observation of each engine
        first_value = sensor_group.transform("first")

        # 2. Lag features
        for lag in LAG_STEPS:

            new_features[f"{sensor}_lag_{lag}"] = (
                sensor_group.shift(lag).fillna(first_value)
            )

        # 3. Sensor degradation rate
        elapsed = (
            groups.cumcount()
            .clip(lower=1, upper=5)
        )

        new_features[f"{sensor}_rate_5"] = (
            df[sensor] - new_features[f"{sensor}_lag_5"]
        ) / elapsed

        # 4. Exponential moving average
        new_features[f"{sensor}_ema_10"] = (
            sensor_group.transform(
                lambda x: x.ewm(
                    span=EMA_SPAN,
                    adjust=False
                ).mean()
            )
        )

    feature_df = pd.DataFrame(
        new_features,
        index=df.index
    )

    df = pd.concat(
        [df, feature_df],
        axis=1
    )

    return df, list(new_features.keys())


def main():

    # Load preprocessing configuration
    with open(
        CONFIG_DIR / f"{SUBSET}_preprocessing.json"
    ) as f:
        config = json.load(f)

    base_features = config["feature_columns"]

    sensor_columns = [
        col for col in base_features
        if col.startswith("sensor_")
    ]

    print("\n========== FEATURE ENGINEERING ==========")

    print("\nOriginal features:", len(base_features))
    print("Selected sensors:", len(sensor_columns))

    all_features = None

    for split in ["train", "val", "test"]:

        df = pd.read_csv(
            PROCESSED_DIR / f"{SUBSET}_{split}.csv"
        )

        original_rows = len(df)

        print(f"\n========== {split.upper()} ==========")
        print("Original shape:", df.shape)

        df, engineered_features = generate_features(
            df,
            sensor_columns
        )

        all_features = (
            base_features + engineered_features
        )

        # Data quality verification
        missing = df[all_features].isna().sum().sum()

        infinite = np.isinf(
            df[all_features].to_numpy()
        ).sum()

        assert len(df) == original_rows
        assert missing == 0, "Missing features detected!"
        assert infinite == 0, "Infinite features detected!"

        print("Engineered shape:", df.shape)
        print("Engineered features:", len(engineered_features))
        print("Total input features:", len(all_features))
        print("Missing feature values:", missing)
        print("Infinite feature values:", infinite)

        output_path = (
            PROCESSED_DIR /
            f"{SUBSET}_{split}_features.csv"
        )

        df.to_csv(output_path, index=False)

        print("Saved:", output_path.name)

    # Save feature configuration
    feature_config = {
        "subset": SUBSET,
        "base_features": base_features,
        "sensor_columns": sensor_columns,
        "window_sizes": WINDOW_SIZES,
        "lag_steps": LAG_STEPS,
        "ema_span": EMA_SPAN,
        "engineered_features": engineered_features,
        "all_features": all_features,
        "total_features": len(all_features)
    }

    with open(
        CONFIG_DIR / f"{SUBSET}_features.json",
        "w"
    ) as f:
        json.dump(feature_config, f, indent=4)

    print("\n========== FEATURE ENGINEERING COMPLETED ==========")

    print("Original features:", len(base_features))
    print("New features:", len(engineered_features))
    print("Final features:", len(all_features))


if __name__ == "__main__":
    main()

