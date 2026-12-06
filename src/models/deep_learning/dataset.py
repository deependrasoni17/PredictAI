
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[3]

SEQUENCE_DIR = ROOT / "data" / "sequences"

SUBSET = "FD001"
BATCH_SIZE = 128
RANDOM_STATE = 42


class EngineDataset(Dataset):

    def __init__(self, split="train"):

        path = (
            SEQUENCE_DIR /
            f"{SUBSET}_{split}_sequences.npz"
        )

        with np.load(path) as data:

            self.X = torch.from_numpy(data["X"])

            self.y_rul = torch.from_numpy(
                data["y_rul"]
            )

            self.y_rul_capped = torch.from_numpy(
                data["y_rul_capped"]
            )

            self.y_failure = torch.from_numpy(
                data["y_failure"]
            )

            self.failure_mask = torch.from_numpy(
                data["failure_mask"]
            )

            self.engine_id = torch.from_numpy(
                data["engine_id"]
            )

            self.cycle = torch.from_numpy(
                data["cycle"]
            )

            self.is_endpoint = torch.from_numpy(
                data["is_endpoint"]
            )

            self.is_multi_endpoint = torch.from_numpy(
                data["is_multi_endpoint"]
            )

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return {
            "X": self.X[index],
            "y_rul": self.y_rul[index],
            "y_rul_capped": self.y_rul_capped[index],
            "y_failure": self.y_failure[index],
            "failure_mask": self.failure_mask[index],
            "engine_id": self.engine_id[index],
            "cycle": self.cycle[index],
            "is_endpoint": self.is_endpoint[index],
            "is_multi_endpoint":
                self.is_multi_endpoint[index]
        }


def get_dataloaders(batch_size=BATCH_SIZE, seed=RANDOM_STATE):

    train_dataset = EngineDataset("train")
    val_dataset = EngineDataset("val")

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader


def main():

    train_loader, val_loader = get_dataloaders()

    print("\n========== PYTORCH DATASET ==========")

    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))

    print("Batch size:", BATCH_SIZE)

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    batch = next(iter(train_loader))

    print("\n========== SAMPLE BATCH ==========")

    for key, value in batch.items():

        print(
            f"{key}: "
            f"shape={tuple(value.shape)}, "
            f"dtype={value.dtype}"
        )

    print("\nMinimum input:", batch["X"].min().item())
    print("Maximum input:", batch["X"].max().item())

    print(
        "All input values finite:",
        torch.isfinite(batch["X"]).all().item()
    )

    print("\n========== DATALOADER READY ==========")


if __name__ == "__main__":

    main()
