import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from src.data.load_data import load_dataset


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", None)


# Load dataset
train_df, test_df, rul_df = load_dataset("FD001")


# 1. Dataset overview
print("\n========== DATASET OVERVIEW ==========")

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)
print("RUL shape:", rul_df.shape)

print("Training engines:", train_df["engine_id"].nunique())
print("Testing engines:", test_df["engine_id"].nunique())


# 2. Data quality checks
print("\n========== DATA QUALITY ==========")

for name, df in [("Training", train_df), ("Testing", test_df)]:

    print(f"\n{name} dataset:")
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())
    print("Duplicate engine-cycle pairs:",
          df.duplicated(["engine_id", "cycle"]).sum())

    print("Infinite values:", np.isinf(df.to_numpy()).sum())


# 3. Descriptive statistics
print("\n========== DESCRIPTIVE STATISTICS ==========")

statistics = train_df.describe().T

print(statistics.round(4))

statistics.to_csv(
    METRICS_DIR / "FD001_descriptive_statistics.csv"
)


# 4. Constant features
print("\n========== CONSTANT FEATURES ==========")

constant_columns = [
    col for col in train_df.columns
    if train_df[col].nunique() == 1
]

print("Constant columns:", constant_columns)
print("Number of constant columns:", len(constant_columns))


# 5. Engine lifetime analysis
print("\n========== ENGINE LIFETIME ANALYSIS ==========")

engine_lifetime = train_df.groupby("engine_id")["cycle"].max()

print(engine_lifetime.describe())

print("Shortest lifetime:", engine_lifetime.min())
print("Longest lifetime:", engine_lifetime.max())
print("Average lifetime:", round(engine_lifetime.mean(), 2))
print("Lifetime standard deviation:", round(engine_lifetime.std(), 2))

engine_lifetime.rename("lifetime").to_csv(
    METRICS_DIR / "FD001_engine_lifetimes.csv"
)


# 6. Engine lifetime distribution
plt.figure(figsize=(12, 6))

sns.histplot(
    engine_lifetime,
    bins=20,
    kde=True,
    color="steelblue"
)

plt.axvline(
    engine_lifetime.mean(),
    color="red",
    linestyle="--",
    label="Mean lifetime"
)

plt.title("FD001 - Distribution of Engine Lifetimes")
plt.xlabel("Operating Cycles")
plt.ylabel("Number of Engines")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "FD001_lifetime_distribution.png",
    dpi=300
)

plt.close()


# 7. Individual engine lifetimes
plt.figure(figsize=(16, 6))

plt.bar(
    engine_lifetime.index,
    engine_lifetime.values,
    color="steelblue"
)

plt.axhline(
    engine_lifetime.mean(),
    color="red",
    linestyle="--",
    label="Mean lifetime"
)

plt.title("FD001 - Lifetime of Individual Engines")
plt.xlabel("Engine ID")
plt.ylabel("Total Operating Cycles")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "FD001_individual_engine_lifetimes.png",
    dpi=300
)

plt.close()


# 8. Training vs testing observed cycles
test_lifetime = test_df.groupby("engine_id")["cycle"].max()

plt.figure(figsize=(12, 6))

sns.histplot(
    engine_lifetime,
    bins=20,
    label="Training (complete lifetimes)",
    color="blue",
    alpha=0.5
)

sns.histplot(
    test_lifetime,
    bins=20,
    label="Testing (observed cycles)",
    color="orange",
    alpha=0.5
)

plt.title("Training vs Testing Engine Observation Length")
plt.xlabel("Operating Cycles")
plt.ylabel("Number of Engines")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "FD001_train_test_distribution.png",
    dpi=300
)

plt.close()

print("\n========== ANALYSIS COMPLETED ==========")
print("Figures saved in:", FIGURE_DIR)
print("Statistics saved in:", METRICS_DIR)