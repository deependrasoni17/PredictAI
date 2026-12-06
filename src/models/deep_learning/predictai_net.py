
import torch
import torch.nn as nn


class PredictAINet(nn.Module):

    def __init__(
        self,
        num_features=18,
        seq_len=30,
        hidden_size=48,
        dropout=0.25
    ):
        super().__init__()

        # Branch 1: CNN feature extraction
        self.cnn = nn.Sequential(
            nn.Conv1d(
                num_features, 32,
                kernel_size=5, padding=2
            ),
            nn.BatchNorm1d(32),
            nn.GELU(),

            nn.Conv1d(
                32, 64,
                kernel_size=3, padding=1
            ),
            nn.BatchNorm1d(64),
            nn.GELU(),

            nn.Dropout(dropout)
        )

        # Temporal learning
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        # Learnable temporal attention
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        # Branch 2: Direct ANN representation
        self.direct_branch = nn.Sequential(
            nn.Flatten(),

            nn.Linear(
                num_features * seq_len, 128
            ),

            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.GELU()
        )

        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Linear(
                hidden_size * 2 + 64, 128
            ),

            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.GELU()
        )

        # Task 1: RUL regression
        self.rul_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

        # Task 2: Failure classification
        self.failure_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        # ANN branch
        direct = self.direct_branch(x)

        # CNN branch
        temporal = self.cnn(
            x.transpose(1, 2)
        ).transpose(1, 2)

        # Recurrent learning
        temporal, _ = self.lstm(temporal)

        # Attention scores
        scores = self.attention(
            temporal
        ).squeeze(-1)

        weights = torch.softmax(
            scores, dim=1
        )

        # Weighted temporal representation
        context = torch.sum(
            temporal * weights.unsqueeze(-1),
            dim=1
        )

        last = temporal[:, -1, :]

        # Combine both branches
        combined = torch.cat(
            [context, last, direct],
            dim=1
        )

        shared = self.fusion(combined)

        rul = self.rul_head(
            shared
        ).squeeze(-1)

        failure_logits = self.failure_head(
            shared
        ).squeeze(-1)

        return rul, failure_logits, weights


def main():

    model = PredictAINet()

    model.eval()

    x = torch.randn(8, 30, 18)

    with torch.no_grad():

        rul, logits, attention = model(x)

    params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert rul.shape == (8,)
    assert logits.shape == (8,)
    assert attention.shape == (8, 30)

    assert torch.isfinite(rul).all()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(attention).all()

    assert torch.allclose(
        attention.sum(dim=1),
        torch.ones(8),
        atol=1e-6
    )

    print("\n========== PREDICTAI-NET ==========")

    print("Input shape:", tuple(x.shape))
    print("RUL output:", tuple(rul.shape))
    print("Failure output:", tuple(logits.shape))
    print("Attention shape:", tuple(attention.shape))
    print("Trainable parameters:", params)

    print(
        "Attention sums:",
        attention.sum(dim=1)
    )

    print("\n========== ARCHITECTURE VERIFIED ==========")


if __name__ == "__main__":
    main()
