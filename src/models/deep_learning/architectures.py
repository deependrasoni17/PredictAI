
import torch
import torch.nn as nn


# 1. Artificial Neural Network
class ANN(nn.Module):

    def __init__(self, num_features=18, seq_len=30):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(num_features * seq_len, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, x):

        return self.network(x).squeeze(-1)


# 2. One-dimensional CNN
class CNN1D(nn.Module):

    def __init__(self, num_features=18):
        super().__init__()

        self.encoder = nn.Sequential(

            nn.Conv1d(
                num_features, 32,
                kernel_size=5, padding=2
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(
                32, 64,
                kernel_size=3, padding=1
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Dropout(0.2)
        )

        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):

        # (B, T, F) -> (B, F, T)
        x = x.transpose(1, 2)

        x = self.encoder(x)

        # Global average and final time-step features
        pooled = x.mean(dim=2)
        last = x[:, :, -1]

        x = torch.cat([pooled, last], dim=1)

        return self.head(x).squeeze(-1)


# 3. LSTM
class LSTMModel(nn.Module):

    def __init__(self, num_features=18, hidden_size=64):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        x = output[:, -1, :]

        return self.head(x).squeeze(-1)


# 4. GRU
class GRUModel(nn.Module):

    def __init__(self, num_features=18, hidden_size=64):
        super().__init__()

        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        output, _ = self.gru(x)

        x = output[:, -1, :]

        return self.head(x).squeeze(-1)



# 5. CNN-LSTM Hybrid Model
class CNNLSTM(nn.Module):

    def __init__(self, num_features=18, hidden_size=64):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(
                num_features, 32,
                kernel_size=5, padding=2
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(
                32, 64,
                kernel_size=3, padding=1
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Dropout(0.2)
        )

        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        # (B, T, F) -> (B, F, T)
        x = x.transpose(1, 2)

        # Extract local features
        x = self.cnn(x)

        # (B, C, T) -> (B, T, C)
        x = x.transpose(1, 2)

        # Learn temporal dependencies
        output, _ = self.lstm(x)

        x = output[:, -1, :]

        return self.head(x).squeeze(-1)


# 6. Transformer Model
class TransformerModel(nn.Module):

    def __init__(
        self,
        num_features=18,
        seq_len=30,
        d_model=64,
        nhead=4,
        num_layers=2
    ):
        super().__init__()

        self.input_projection = nn.Linear(
            num_features, d_model
        )

        # Learnable positional embeddings
        self.position_embedding = nn.Parameter(
            torch.randn(1, seq_len, d_model) * 0.02
        )

        self.dropout = nn.Dropout(0.2)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=128,
            dropout=0.2,
            activation="gelu",
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.head = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        x = self.input_projection(x)

        x = x + self.position_embedding[
            :, :x.size(1), :
        ]

        x = self.dropout(x)

        x = self.encoder(x)

        # Global context
        mean_features = x.mean(dim=1)

        # Most recent operating condition
        last_features = x[:, -1, :]

        x = torch.cat(
            [mean_features, last_features],
            dim=1
        )

        return self.head(x).squeeze(-1)




def build_model(name, num_features=18, seq_len=30):

    if name == "ANN":
        return ANN(num_features, seq_len)

    if name == "CNN1D":
        return CNN1D(num_features)

    if name == "LSTM":
        return LSTMModel(num_features)

    if name == "GRU":
        return GRUModel(num_features)

    if name == "CNNLSTM":
        return CNNLSTM(num_features)

    if name == "Transformer":
        return TransformerModel(num_features, seq_len)

    raise ValueError(f"Unknown model: {name}")


# Count trainable parameters
def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def main():

    x = torch.randn(8, 30, 18)

    print("\n========== MODEL ARCHITECTURE TEST ==========")

    for name in ["ANN", "CNN1D", "LSTM", "GRU", "CNNLSTM", "Transformer"]:

        model = build_model(name)
        model.eval()

        with torch.no_grad():
            output = model(x)

        assert output.shape == (8,)
        assert torch.isfinite(output).all()

        print(f"\nModel: {name}")
        print("Input shape:", tuple(x.shape))
        print("Output shape:", tuple(output.shape))
        print("Parameters:", count_parameters(model))

    print("\n========== ALL MODELS VERIFIED ==========")


if __name__ == "__main__":
    main()
