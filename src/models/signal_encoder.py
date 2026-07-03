"""
models/signal_encoder.py - HTF-CNN Signal Encoder
Power-CLIP / CSS Measurement Paper

Implements:
- Hybrid Time-Frequency CNN architecture
- Time-domain branch (Conv1D)
- Frequency-domain branch (FFT + Conv1D)
- Fusion and projection to CLIP text space
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class TimeBlock(nn.Module):
    """Time-domain convolutional block"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        padding = kernel_size // 2
        
        self.conv = nn.Conv1d(
            in_channels, out_channels, 
            kernel_size=kernel_size, 
            stride=stride, 
            padding=padding
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class TimeBranch(nn.Module):
    """Time-domain feature extraction branch"""
    
    def __init__(
        self,
        input_dim: int = 60,  # window_size
        channels: list = [64, 128, 256],
        dropout: float = 0.1,
    ):
        super().__init__()
        
        layers = []
        in_ch = 1  # Single channel power signal
        
        for i, out_ch in enumerate(channels):
            kernel_size = 7 if i == 0 else (5 if i == 1 else 3)
            stride = 1 if i == 0 else 2
            layers.append(TimeBlock(in_ch, out_ch, kernel_size, stride, dropout))
            in_ch = out_ch
        
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_dim = channels[-1]
    
    def forward(self, x):
        # x: (B, window_size)
        x = x.unsqueeze(1)  # (B, 1, window_size)
        x = self.features(x)  # (B, C, L)
        x = self.pool(x)  # (B, C, 1)
        x = x.squeeze(-1)  # (B, C)
        return x


class FreqBranch(nn.Module):
    """Frequency-domain feature extraction branch"""
    
    def __init__(
        self,
        input_dim: int = 60,
        fft_size: int = 64,
        channels: list = [64, 128, 256],
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.fft_size = fft_size
        
        # Frequency-domain convolutions
        layers = []
        in_ch = 1
        
        for i, out_ch in enumerate(channels):
            kernel_size = 5 if i == 0 else 3
            stride = 1 if i == 0 else 2
            layers.append(TimeBlock(in_ch, out_ch, kernel_size, stride, dropout))
            in_ch = out_ch
        
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_dim = channels[-1]
    
    def forward(self, x):
        # x: (B, window_size)
        
        # Compute FFT magnitude
        # Pad to fft_size if needed
        B, L = x.shape
        if L < self.fft_size:
            x_padded = F.pad(x, (0, self.fft_size - L))
        else:
            x_padded = x[:, :self.fft_size]
        
        # FFT
        x_fft = torch.fft.rfft(x_padded, dim=-1)
        x_mag = torch.abs(x_fft)  # (B, fft_size//2 + 1)
        
        # Add channel dimension
        x_mag = x_mag.unsqueeze(1)  # (B, 1, freq_bins)
        
        x = self.features(x_mag)  # (B, C, L)
        x = self.pool(x)  # (B, C, 1)
        x = x.squeeze(-1)  # (B, C)
        return x


class HTFCNNEncoder(nn.Module):
    """
    Hybrid Time-Frequency CNN Signal Encoder
    
    Combines time and frequency domain features for power signal encoding.
    """
    
    def __init__(
        self,
        window_size: int = 60,
        time_channels: list = [64, 128, 256],
        freq_channels: list = [64, 128, 256],
        fft_size: int = 64,
        fusion_dim: int = 512,
        output_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        
        # Time branch
        self.time_branch = TimeBranch(
            input_dim=window_size,
            channels=time_channels,
            dropout=dropout,
        )
        
        # Frequency branch
        self.freq_branch = FreqBranch(
            input_dim=window_size,
            fft_size=fft_size,
            channels=freq_channels,
            dropout=dropout,
        )
        
        # Fusion
        fusion_input_dim = self.time_branch.output_dim + self.freq_branch.output_dim
        
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        # Projection to CLIP text space
        self.projection = nn.Sequential(
            nn.Linear(fusion_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
        )
        
        self.output_dim = output_dim
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        Args:
            x: Power signal (B, window_size)
        
        Returns:
            Signal embedding (B, output_dim)
        """
        # Extract features from both branches
        time_features = self.time_branch(x)  # (B, time_dim)
        freq_features = self.freq_branch(x)  # (B, freq_dim)
        
        combined = torch.cat([time_features, freq_features], dim=-1)  # (B, time+freq)
        
        fused = self.fusion(combined)  # (B, fusion_dim)
        
        output = self.projection(fused)  # (B, output_dim)
        
        # L2 normalize for cosine similarity
        output = F.normalize(output, p=2, dim=-1)
        
        return output


class PowerOnlyBaseline(nn.Module):
    """
    Power-only baseline (shortcut detector)
    Uses only statistical features of power signal.
    """
    
    def __init__(
        self,
        output_dim: int = 512,
        hidden_dims: list = [128, 64],
    ):
        super().__init__()
        
        # 5 statistical features: mean, std, max, p10, p90
        input_dim = 5
        
        layers = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
            ])
            in_dim = hidden_dim
        
        layers.append(nn.Linear(in_dim, output_dim))
        
        self.mlp = nn.Sequential(*layers)
        self.output_dim = output_dim
    
    def forward(self, x):
        """
        Args:
            x: Power signal (B, window_size)
        
        Returns:
            Embedding (B, output_dim)
        """
        # Compute statistical features
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        max_val = x.max(dim=-1, keepdim=True)[0]
        p10 = torch.quantile(x, 0.1, dim=-1, keepdim=True)
        p90 = torch.quantile(x, 0.9, dim=-1, keepdim=True)
        
        features = torch.cat([mean, std, max_val, p10, p90], dim=-1)  # (B, 5)
        
        output = self.mlp(features)  # (B, output_dim)
        output = F.normalize(output, p=2, dim=-1)
        
        return output


def create_signal_encoder(config) -> nn.Module:
    """Factory function to create signal encoder"""
    if config.model.signal_encoder_name == "HTF-CNN":
        return HTFCNNEncoder(
            window_size=config.data.window_size,
            time_channels=config.model.time_branch_channels,
            freq_channels=config.model.freq_branch_channels,
            fft_size=config.model.fft_size,
            fusion_dim=config.model.projection_dim,
            output_dim=config.model.projection_dim,
            dropout=config.model.dropout,
        )
    elif config.model.signal_encoder_name == "PowerOnly":
        return PowerOnlyBaseline(
            output_dim=config.model.projection_dim,
        )
    else:
        raise ValueError(f"Unknown encoder: {config.model.signal_encoder_name}")
