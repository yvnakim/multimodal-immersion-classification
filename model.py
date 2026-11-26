from __future__ import annotations

import torch
import torch.nn as nn


def to_channels_first(x: torch.Tensor) -> torch.Tensor:
    """Convert common biosignal tensor shapes to [batch, channels, time]."""
    x = x.float()

    if x.dim() == 2:
        return x.unsqueeze(1)

    if x.dim() == 3:
        return x
    raise ValueError(
        f"Use [batch, time] or [batch, channels, time]; got {tuple(x.shape)}. "
        "Transpose or reshape preprocessed arrays explicitly before training."
    )


class EEGNetEncoder(nn.Module):
    """Compact EEG encoder inspired by EEGNet-style temporal/depthwise filtering."""

    def __init__(self, feature_dim: int = 128, dropout: float = 0.5) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.LazyConv1d(16, kernel_size=64, padding=32, bias=False),
            nn.BatchNorm1d(16),
            nn.ELU(),
            nn.AvgPool1d(kernel_size=4),
            nn.Dropout(dropout),
            nn.Conv1d(16, 32, kernel_size=16, padding=8, groups=16, bias=False),
            nn.BatchNorm1d(32),
            nn.ELU(),
            nn.AvgPool1d(kernel_size=4),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=8, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, feature_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = to_channels_first(x)
        return self.encoder(x)


class Conv1DEncoder(nn.Module):
    """1D CNN encoder for single- or multi-channel physiological signals."""

    def __init__(self, feature_dim: int = 128, dropout: float = 0.5) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.LazyConv1d(32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, feature_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = to_channels_first(x)
        return self.encoder(x)


class ModalityAttention(nn.Module):
    """Attention-based fusion over EEG, GSR, and PPG feature vectors."""

    def __init__(self, feature_dim: int = 128, hidden_dim: int = 64) -> None:
        super().__init__()

        self.score_layer = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score_layer(features)
        weights = torch.softmax(scores, dim=1)
        fused = torch.sum(features * weights, dim=1)
        return fused, weights


MODALITIES = ("eeg", "gsr", "ppg")


def parse_modalities(value) -> tuple[str, ...]:
    """Normalize a modality selection such as "eeg,gsr" into canonical order."""
    items = value.split(",") if isinstance(value, str) else list(value)
    names = [item.strip().lower() for item in items if item.strip()]
    unknown = sorted(set(names) - set(MODALITIES))
    if unknown:
        raise ValueError(f"Unknown modalities {unknown}; choose from {list(MODALITIES)}.")
    if not names:
        raise ValueError("Select at least one modality.")
    if len(names) != len(set(names)):
        raise ValueError("Each modality may be selected only once.")
    return tuple(name for name in MODALITIES if name in names)


class FusionModel(nn.Module):
    """Binary immersion classifier over a chosen subset of EEG, GSR, and PPG.

    All three modalities are used by default. Passing a subset builds encoders
    only for those inputs, so single- and two-modality ablations train the
    same architecture without the unused branches. Parameter names match the
    original three-modality model, so existing checkpoints still load.
    """

    def __init__(
        self,
        feature_dim: int = 128,
        dropout: float = 0.5,
        modalities=MODALITIES,
    ) -> None:
        super().__init__()

        self.modalities = parse_modalities(modalities)
        self.eeg_encoder = EEGNetEncoder(feature_dim=feature_dim, dropout=dropout) if "eeg" in self.modalities else None
        self.gsr_encoder = Conv1DEncoder(feature_dim=feature_dim, dropout=dropout) if "gsr" in self.modalities else None
        self.ppg_encoder = Conv1DEncoder(feature_dim=feature_dim, dropout=dropout) if "ppg" in self.modalities else None
        self.fusion = ModalityAttention(feature_dim=feature_dim)

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        eeg: torch.Tensor,
        gsr: torch.Tensor,
        ppg: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = {"eeg": eeg, "gsr": gsr, "ppg": ppg}
        encoders = {"eeg": self.eeg_encoder, "gsr": self.gsr_encoder, "ppg": self.ppg_encoder}

        # Attention weights follow the order of self.modalities.
        features = torch.stack([encoders[name](inputs[name]) for name in self.modalities], dim=1)
        fused_feature, attention_weights = self.fusion(features)
        logits = self.classifier(fused_feature)

        return logits, attention_weights
