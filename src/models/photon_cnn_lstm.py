from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhotonCNNLSTM(nn.Module):
    """
    CNN-BiLSTM heatmap predictor for single-photon timing histograms.

    Input:
      x: (batch, seq_len, input_dim)

    Output:
      logits: (batch, seq_len), one score for each time bin.

    The model learns target echo localization over time bins. Depth is obtained
    outside the model by soft-argmax/argmax over the probability distribution.
    """

    def __init__(
        self,
        input_dim: int = 3,
        cnn_channels: list[int] | tuple[int, ...] = (64, 128, 128),
        cnn_kernel_sizes: list[int] | tuple[int, ...] = (7, 5, 3),
        use_batch_norm: bool = True,
        pool_every: list[bool] | tuple[bool, ...] = (False, False, False),
        lstm_hidden_size: int = 128,
        lstm_num_layers: int = 2,
        lstm_dropout: float = 0.1,
        bidirectional: bool = True,
        fc_hidden_size: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if len(cnn_channels) != len(cnn_kernel_sizes):
            raise ValueError("cnn_channels and cnn_kernel_sizes must have the same length.")
        if len(pool_every) != len(cnn_channels):
            raise ValueError("pool_every and cnn_channels must have the same length.")

        layers: list[nn.Module] = []
        in_ch = int(input_dim)
        for out_ch, k, use_pool in zip(cnn_channels, cnn_kernel_sizes, pool_every):
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=int(k), padding=int(k) // 2))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            if use_pool:
                layers.append(nn.MaxPool1d(kernel_size=2))
            in_ch = out_ch

        self.cnn = nn.Sequential(*layers)
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=int(lstm_hidden_size),
            num_layers=int(lstm_num_layers),
            batch_first=True,
            dropout=float(lstm_dropout) if int(lstm_num_layers) > 1 else 0.0,
            bidirectional=bool(bidirectional),
        )
        lstm_out_dim = int(lstm_hidden_size) * (2 if bidirectional else 1)

        # Per-time-bin heatmap head.
        self.heatmap_head = nn.Sequential(
            nn.Conv1d(lstm_out_dim, int(fc_hidden_size), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Conv1d(int(fc_hidden_size), 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        original_len = x.shape[1]
        x = x.permute(0, 2, 1)          # (B, C, T)
        feat = self.cnn(x)              # (B, C2, T')
        feat = feat.permute(0, 2, 1)    # (B, T', C2)
        lstm_out, _ = self.lstm(feat)   # (B, T', H)
        h = lstm_out.permute(0, 2, 1)   # (B, H, T')
        logits = self.heatmap_head(h).squeeze(1)  # (B, T')

        # If pooling is enabled, interpolate back to original bin count.
        if logits.shape[-1] != original_len:
            logits = F.interpolate(
                logits.unsqueeze(1),
                size=original_len,
                mode="linear",
                align_corners=False,
            ).squeeze(1)
        return logits
