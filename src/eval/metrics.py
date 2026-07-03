"""
eval/metrics.py - Evaluation Metrics
Power-CLIP / CSS Measurement Paper

Implements:
- micro-F1 for multi-label classification
- Jaccard similarity for set overlap
- macro-F1 for per-attribute performance
- Top-K prediction strategy
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.metrics import f1_score, precision_score, recall_score
import torch


@dataclass
class EvalResults:
    """Evaluation results container"""
    micro_f1: float
    macro_f1: float
    jaccard: float
    precision: float
    recall: float
    n_samples: int
    per_attribute: Optional[Dict[str, float]] = None


def compute_multilabel_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    attributes: List[str] = None,
) -> EvalResults:
    """
    Compute multi-label evaluation metrics
    
    Args:
        predictions: (N, num_attrs) binary predictions
        labels: (N, num_attrs) binary ground truth
        attributes: List of attribute names for per-attribute metrics
    
    Returns:
        EvalResults with all metrics
    """
    # Flatten for sklearn
    pred_flat = predictions.ravel()
    label_flat = labels.ravel()
    
    # Micro-F1 (treats all instances equally)
    micro_f1 = f1_score(label_flat, pred_flat, average='binary', zero_division=0)
    
    # Per-sample metrics
    n_samples = len(predictions)
    sample_jaccard = []
    sample_f1 = []
    
    for i in range(n_samples):
        pred_set = set(np.where(predictions[i] > 0)[0])
        label_set = set(np.where(labels[i] > 0)[0])
        
        # Jaccard
        if len(pred_set | label_set) > 0:
            jaccard = len(pred_set & label_set) / len(pred_set | label_set)
        else:
            jaccard = 1.0  # Both empty
        sample_jaccard.append(jaccard)
        
        # Sample F1
        if len(pred_set) + len(label_set) > 0:
            precision = len(pred_set & label_set) / len(pred_set) if len(pred_set) > 0 else 0
            recall = len(pred_set & label_set) / len(label_set) if len(label_set) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            f1 = 1.0
        sample_f1.append(f1)
    
    # Macro-F1 per attribute
    if predictions.shape[1] > 0:
        macro_f1 = f1_score(labels, predictions, average='macro', zero_division=0)
    else:
        macro_f1 = 0.0
    
    # Overall precision/recall
    precision = precision_score(label_flat, pred_flat, average='binary', zero_division=0)
    recall = recall_score(label_flat, pred_flat, average='binary', zero_division=0)
    
    # Per-attribute metrics
    per_attribute = None
    if attributes is not None:
        per_attribute = {}
        for i, attr in enumerate(attributes):
            attr_f1 = f1_score(labels[:, i], predictions[:, i], average='binary', zero_division=0)
            per_attribute[attr] = attr_f1
    
    return EvalResults(
        micro_f1=np.mean(sample_f1),  # Sample-averaged F1
        macro_f1=macro_f1,
        jaccard=np.mean(sample_jaccard),
        precision=precision,
        recall=recall,
        n_samples=n_samples,
        per_attribute=per_attribute,
    )


def top_k_predictions(
    similarities: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Convert similarity scores to top-K binary predictions
    
    Args:
        similarities: (N, num_attrs) similarity scores
        k: Number of top attributes to select
    
    Returns:
        (N, num_attrs) binary predictions
    """
    n_samples, n_attrs = similarities.shape
    predictions = np.zeros_like(similarities)
    
    for i in range(n_samples):
        top_indices = np.argsort(similarities[i])[-k:]
        predictions[i, top_indices] = 1
    
    return predictions


def top_y_predictions(
    similarities: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """
    Top-|Y| prediction: select top K attributes where K = |Y_w| (ground truth size)
    
    This is an oracle-style metric that removes threshold selection bias.
    
    Args:
        similarities: (N, num_attrs) similarity scores
        labels: (N, num_attrs) binary ground truth
    
    Returns:
        (N, num_attrs) binary predictions
    """
    n_samples, n_attrs = similarities.shape
    predictions = np.zeros_like(similarities)
    
    for i in range(n_samples):
        k = int(labels[i].sum())  # Ground truth set size
        if k > 0:
            top_indices = np.argsort(similarities[i])[-k:]
            predictions[i, top_indices] = 1
    
    return predictions


def compute_similarity_matrix(
    signal_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
) -> torch.Tensor:
    """
    Compute cosine similarity between signal and text embeddings
    
    Args:
        signal_embeddings: (N, D) normalized signal embeddings
        text_embeddings: (M, D) normalized text embeddings
    
    Returns:
        (N, M) similarity matrix
    """
    # Ensure normalized
    signal_norm = signal_embeddings / signal_embeddings.norm(dim=-1, keepdim=True)
    text_norm = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
    
    return signal_norm @ text_norm.T


def evaluate_fold(
    signal_embeddings: np.ndarray,
    text_embeddings: np.ndarray,
    labels: np.ndarray,
    k_fixed: int = 8,
    attributes: List[str] = None,
) -> Dict[str, EvalResults]:
    """
    Evaluate a single fold with multiple prediction strategies
    
    Args:
        signal_embeddings: (N, D) signal embeddings
        text_embeddings: (num_attrs, D) per-attribute text embeddings
        labels: (N, num_attrs) multi-hot labels
        k_fixed: Fixed K for top-K prediction
        attributes: Attribute names
    
    Returns:
        Dict with results for each strategy: 'top_k', 'top_y'
    """
    # Compute similarities
    similarities = signal_embeddings @ text_embeddings.T  # (N, num_attrs)
    
    results = {}
    
    # Top-K prediction
    pred_top_k = top_k_predictions(similarities, k_fixed)
    results['top_k'] = compute_multilabel_metrics(pred_top_k, labels, attributes)
    
    # Top-|Y| prediction (oracle)
    pred_top_y = top_y_predictions(similarities, labels)
    results['top_y'] = compute_multilabel_metrics(pred_top_y, labels, attributes)
    
    return results


def aggregate_fold_results(
    fold_results: List[Dict[str, EvalResults]],
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Aggregate results across folds (mean ± std)
    
    Args:
        fold_results: List of per-fold results
    
    Returns:
        Aggregated results with mean and std for each metric
    """
    aggregated = {}
    
    for strategy in ['top_k', 'top_y']:
        metrics = {}
        
        for metric in ['micro_f1', 'macro_f1', 'jaccard', 'precision', 'recall']:
            values = [fr[strategy].__dict__[metric] for fr in fold_results if strategy in fr]
            metrics[metric] = (np.mean(values), np.std(values))
        
        aggregated[strategy] = metrics
    
    return aggregated
