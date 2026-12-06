
from pathlib import Path
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"


# Dataset column names
COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_dataset(subset="FD001"):
    """
    Load NASA C-MAPSS training, testing,
    and ground truth RUL datasets.
    """

    train_path = next(DATA_DIR.rglob(f"train_{subset}.txt"))
    test_path = next(DATA_DIR.rglob(f"test_{subset}.txt"))
    rul_path = next(DATA_DIR.rglob(f"RUL_{subset}.txt"))

    train_df = pd.read_csv(
        train_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    test_df = pd.read_csv(
        test_path,
        sep=r"\s+",
        header=None,
        names=COLUMNS
    )

    rul_df = pd.read_csv(
        rul_path,
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    return train_df, test_df, rul_df


if __name__ == "__main__":

    train_df, test_df, rul_df = load_dataset("FD001")

    print("\n========== DATASET INFORMATION ==========")

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)
    print("RUL shape:", rul_df.shape)

    print("\nTraining engines:", train_df["engine_id"].nunique())
    print("Testing engines:", test_df["engine_id"].nunique())

    print("\n========== FIRST 5 RECORDS ==========\n")

    pd.set_option("display.max_columns", None)
    print(train_df.head())

    print("\nDataset loaded successfully!")
