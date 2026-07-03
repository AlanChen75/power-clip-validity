"""
models/loss.py - Loss Functions
Power-CLIP / CSS Measurement Paper

Implements:
- Symmetric InfoNCE loss for contrastive learning
- Multi-label BCE loss for baseline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SymmetricInfoNCE(nn.Module):
    """
    Symmetric InfoNCE Loss for CLIP-style training
    
    Computes bidirectional contrastive loss:
    - Signal -> Text: Which text matches this signal?
    - Text -> Signal: Which signal matches this text?
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.temperature = temperature
        self.label_smoothing = label_smoothing
    
    def forward(
        self,
        signal_features: torch.Tensor,
        text_features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute symmetric InfoNCE loss
        
        Args:
            signal_features: (B, D) normalized signal embeddings
            text_features: (B, D) normalized text embeddings
            labels: Optional (B,) ground truth indices (default: diagonal matching)
        
        Returns:
            Scalar loss
        """
        B = signal_features.shape[0]
        device = signal_features.device
        
        # Compute similarity matrix
        logits = signal_features @ text_features.T / self.temperature  # (B, B)
        
        # Default labels: diagonal matching (i-th signal matches i-th text)
        if labels is None:
            labels = torch.arange(B, device=device)
        
        # Bidirectional cross-entropy
        loss_s2t = F.cross_entropy(logits, labels, label_smoothing=self.label_smoothing)
        loss_t2s = F.cross_entropy(logits.T, labels, label_smoothing=self.label_smoothing)
        
        loss = (loss_s2t + loss_t2s) / 2
        
        return loss


class MultiLabelBCELoss(nn.Module):
    """
    Multi-label Binary Cross-Entropy Loss
    
    For baseline supervised classifier.
    """
    
    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        reduction: str = 'mean',
    ):
        super().__init__()
        self.pos_weight = pos_weight
        self.reduction = reduction
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute multi-label BCE loss
        
        Args:
            logits: (B, num_classes) raw predictions
            labels: (B, num_classes) multi-hot labels
        
        Returns:
            Scalar loss
        """
        return F.binary_cross_entropy_with_logits(
            logits, labels,
            pos_weight=self.pos_weight,
            reduction=self.reduction,
        )


class ContrastiveLossWithLabels(nn.Module):
    """
    Contrastive loss that handles multiple positive pairs
    
    When multiple windows have the same attribute set,
    they should all be considered positive pairs.
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        signal_features: torch.Tensor,
        text_features: torch.Tensor,
        label_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute contrastive loss with label-based positive pairs
        
        Args:
            signal_features: (B, D) normalized signal embeddings
            text_features: (N, D) normalized text embeddings for all unique attribute sets
            label_indices: (B,) index into text_features for each signal
        
        Returns:
            Scalar loss
        """
        B = signal_features.shape[0]
        device = signal_features.device
        
        # Gather text features for each signal
        target_text_features = text_features[label_indices]  # (B, D)
        
        # Compute similarities
        # Signal to all texts
        logits_s2t = signal_features @ text_features.T / self.temperature  # (B, N)
        
        # Cross-entropy with label_indices as targets
        loss = F.cross_entropy(logits_s2t, label_indices)
        
        return loss


def create_loss_function(config) -> nn.Module:
    """Factory function to create loss function"""
    return SymmetricInfoNCE(
        temperature=config.training.temperature,
    )
