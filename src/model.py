"""
Neural Network Architectures for Channel Estimation

Two architectures:
  1. ChannelEstimatorNet  — FC network (raw pilots → full channel)
  2. ChannelEstimatorCNN  — Residual 1D-CNN (LS estimate → refined channel)

Input/output real/imag convention:
  FC  : flat vector [Re(p0),...,Re(pK), Im(p0),...,Im(pK)], shape (batch, 2*K)
  CNN : image tensor [real_ch, imag_ch],                   shape (batch, 2, N)
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Architecture 1: Fully-Connected Baseline
# ---------------------------------------------------------------------------

class ChannelEstimatorNet(nn.Module):
    """
    FC network mapping noisy pilot observations to full channel response.

    Input  : (batch, 2 * n_pilots)
    Output : (batch, 2 * n_subcarriers)

    Architecture:
        Linear(2K→256) → LayerNorm → ReLU → Dropout(0.1)
        Linear(256→512) → LayerNorm → ReLU → Dropout(0.1)  × 2
        Linear(512→256) → LayerNorm → ReLU → Dropout(0.1)
        Linear(256→2N)
    """

    def __init__(self, n_pilots: int, n_subcarriers: int, dropout: float = 0.1):
        super().__init__()
        inp = 2 * n_pilots
        out = 2 * n_subcarriers

        self.net = nn.Sequential(
            nn.Linear(inp, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, out),
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Architecture 2: Residual 1D-CNN (DnCNN-style)
# ---------------------------------------------------------------------------

class ChannelEstimatorCNN(nn.Module):
    """
    Residual 1D-CNN for channel estimation.

    Takes the DFT-interpolated channel estimate as input and learns a
    residual correction, exploiting the spatial correlation structure of
    the channel frequency response.

    Input  : DFT-interpolated LS estimate as (batch, 2, N)
             channel 0 = Re(H_ls), channel 1 = Im(H_ls)
    Output : refined channel estimate, same shape (batch, 2, N)
             via residual: output = input + CNN(input)

    Architecture (DnCNN-inspired):
        Conv1d(2, C, k) → ReLU                           layer 1
        Conv1d(C, C, k) → BatchNorm1d → ReLU             layers 2 … n_layers-1
        Conv1d(C, 2, k)                                  layer n_layers (residual)

    With C=64, k=9, n_layers=8 the receptive field = 9 + 7*8 = 65 ≥ N=64,
    so every output subcarrier sees the full band.

    Parameters: ~225 k  (vs 566 k for FC)
    """

    def __init__(self, n_subcarriers: int, n_filters: int = 64,
                 kernel_size: int = 9, n_layers: int = 8):
        super().__init__()
        pad = kernel_size // 2

        layers = []

        # Layer 1: no BN
        layers += [nn.Conv1d(2, n_filters, kernel_size, padding=pad), nn.ReLU()]

        # Middle layers: BN after conv
        for _ in range(n_layers - 2):
            layers += [
                nn.Conv1d(n_filters, n_filters, kernel_size, padding=pad),
                nn.BatchNorm1d(n_filters),
                nn.ReLU(),
            ]

        # Final layer: maps back to 2 channels, no activation (residual term)
        layers += [nn.Conv1d(n_filters, 2, kernel_size, padding=pad)]

        self.cnn = nn.Sequential(*layers)

        # He init
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : shape (batch, 2, N) — DFT-interpolated LS estimate

        Returns
        -------
        shape (batch, 2, N) — residually refined channel estimate
        """
        return x + self.cnn(x)   # residual learning
