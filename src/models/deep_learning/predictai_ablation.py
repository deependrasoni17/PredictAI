
import torch
import torch.nn as nn

from src.models.deep_learning.predictai_net import PredictAINet


class AblationNet(PredictAINet):

    def __init__(
        self,
        num_features=18,
        seq_len=30,
        hidden_size=48,
        dropout=0.25,
        variant="full"
    ):

        super().__init__(
            num_features=num_features,
            seq_len=seq_len,
            hidden_size=hidden_size,
            dropout=dropout
        )

        if variant not in [
            "full", "no_attention", "no_ann"
        ]:
            raise ValueError(variant)

        self.variant = variant

        if variant == "no_attention":
            del self.attention

        if variant == "no_ann":

            del self.direct_branch

            self.fusion[0] = nn.Linear(
                hidden_size * 2, 128
            )

    def forward(self, x):

        if self.variant == "full":
            return super().forward(x)

        # CNN feature extraction
        temporal = self.cnn(
            x.transpose(1, 2)
        ).transpose(1, 2)

        temporal, _ = self.lstm(temporal)

        # Attention or ordinary mean pooling
        if self.variant == "no_attention":

            weights = torch.ones_like(
                temporal[:, :, 0]
            ) / temporal.size(1)

        else:

            scores = self.attention(
                temporal
            ).squeeze(-1)

            weights = torch.softmax(
                scores, dim=1
            )

        context = torch.sum(
            temporal * weights.unsqueeze(-1),
            dim=1
        )

        last = temporal[:, -1, :]

        representations = [context, last]

        # Optional direct branch
        if self.variant != "no_ann":

            direct = self.direct_branch(x)

            representations.append(direct)

        combined = torch.cat(
            representations, dim=1
        )

        shared = self.fusion(combined)

        rul = self.rul_head(
            shared
        ).squeeze(-1)

        logits = self.failure_head(
            shared
        ).squeeze(-1)

        return rul, logits, weights


def main():

    x = torch.randn(8, 30, 18)

    print("\n========== ABLATION ARCHITECTURES ==========")

    for variant in [
        "full", "no_attention", "no_ann"
    ]:

        model = AblationNet(variant=variant)

        model.eval()

        with torch.no_grad():
            rul, logits, attention = model(x)

        assert rul.shape == (8,)
        assert logits.shape == (8,)
        assert attention.shape == (8, 30)

        assert torch.isfinite(rul).all()
        assert torch.isfinite(logits).all()

        params = sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

        print(f"\nVariant: {variant}")
        print("Parameters:", params)
        print("RUL shape:", tuple(rul.shape))
        print("Classification shape:", tuple(logits.shape))

    print("\n========== ALL VARIANTS VERIFIED ==========")


if __name__ == "__main__":
    main()
