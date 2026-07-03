"""
contracts/validation.py - Validation Functions
Power-CLIP / CSS Measurement Paper

Validation checks for data flow checkpoints.
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from collections import Counter

from .data import WindowSample, DatasetStats


class ValidationError(Exception):
    """Validation failure exception."""
    pass


def _get_window_size(w) -> int:
    """Helper to get window size from either contract or loader WindowSample"""
    if hasattr(w, 'window_size'):
        return w.window_size
    return len(w.power)


def _get_n_active_devices(w) -> int:
    """Helper to get active device count"""
    if hasattr(w, 'n_active_devices'):
        return w.n_active_devices
    return len(w.active_devices)


def _get_n_attributes(w) -> int:
    """Helper to get attribute count"""
    if hasattr(w, 'n_attributes'):
        return w.n_attributes
    return len(w.attribute_set)


def _is_pure(w) -> bool:
    """Helper to check if window is pure (single device)"""
    if hasattr(w, 'is_pure'):
        return w.is_pure
    return len(w.active_devices) == 1


def _is_dominant(w, k: float) -> bool:
    """Helper to check if window is DOM-k dominant"""
    if hasattr(w, 'is_dominant'):
        return w.is_dominant(k)
    if not w.on_fractions:
        return False
    return max(w.on_fractions.values()) >= k


def validate_windows(
    windows: List,
    expected_window_size: int = 60,
    require_attributes: bool = True,
) -> Tuple[bool, List[str]]:
    """
    Window-data validation

    Args:
        windows: Window list (supports contract or loader WindowSample)
        expected_window_size: Expected window size (default 60 for 10-min @ 10s)
        require_attributes: Whether attribute sets must be non-empty

    Returns:
        (is_valid, issues)
    """
    issues = []

    if not windows:
        issues.append("Empty window list")
        return False, issues

    for i, w in enumerate(windows):
        # Window-size check
        win_size = _get_window_size(w)
        if win_size != expected_window_size:
            issues.append(f"Window {i}: size {win_size} != expected {expected_window_size}")

        # NaN check
        if np.any(np.isnan(w.power)):
            issues.append(f"Window {i}: contains NaN values")

        # Inf check
        if np.any(np.isinf(w.power)):
            issues.append(f"Window {i}: contains Inf values")

        # Attribute check
        if require_attributes and len(w.attribute_set) == 0 and len(w.active_devices) > 0:
            issues.append(f"Window {i}: active devices but empty attributes")

        # Negative-value check (power should be non-negative)
        if np.any(w.power < 0):
            neg_count = np.sum(w.power < 0)
            issues.append(f"Window {i}: {neg_count} negative power values")

    is_valid = len(issues) == 0
    return is_valid, issues


def validate_coverage(
    windows: List[WindowSample],
    devices: List[str],
    min_coverage: int = 200,
) -> Tuple[bool, Dict[str, int], List[str]]:
    """
    Coverage validation

    Ensure each device has enough test samples.

    Args:
        windows: Window list
        devices: Device list
        min_coverage: Minimum coverage threshold

    Returns:
        (is_valid, coverage_dict, issues)
    """
    coverage = {d: 0 for d in devices}
    issues = []

    for w in windows:
        for device in w.active_devices:
            if device in coverage:
                coverage[device] += 1

    # Check coverage
    for device, count in coverage.items():
        if count < min_coverage:
            issues.append(f"{device}: {count} < {min_coverage}")

    is_valid = len(issues) == 0
    return is_valid, coverage, issues


def compute_dataset_stats(
    windows: List,
    dataset: str,
    all_attributes: List[str],
    dominance_ks: List[float] = None,
) -> DatasetStats:
    """
    Compute dataset statistics

    Used for data-flow reporting.

    Args:
        windows: Window list (supports contract or loader WindowSample)
        dataset: Dataset name
        all_attributes: List of all attributes
        dominance_ks: DOM-k threshold list

    Returns:
        DatasetStats
    """
    if dominance_ks is None:
        dominance_ks = [0.5, 0.6, 0.7, 0.8, 0.9]

    # Basic statistics
    n_windows = len(windows)
    n_pure = sum(1 for w in windows if _is_pure(w))
    n_mix = sum(1 for w in windows if _get_n_active_devices(w) >= 1)

    # House statistics
    houses = set(w.house_id for w in windows)

    # Device coverage
    device_coverage = Counter()
    for w in windows:
        for d in w.active_devices:
            device_coverage[d] += 1

    # Attribute frequency
    attr_counts = Counter()
    for w in windows:
        for attr in w.attribute_set:
            attr_counts[attr] += 1

    attr_frequency = {
        attr: attr_counts.get(attr, 0) / n_windows if n_windows > 0 else 0
        for attr in all_attributes
    }

    # |Y_w| distribution
    yw_sizes = [_get_n_attributes(w) for w in windows]
    yw_size_mean = np.mean(yw_sizes) if yw_sizes else 0
    yw_size_std = np.std(yw_sizes) if yw_sizes else 0
    yw_size_min = min(yw_sizes) if yw_sizes else 0
    yw_size_max = max(yw_sizes) if yw_sizes else 0

    # DOM-k distribution
    dom_k_distribution = {}
    for k in dominance_ks:
        dom_k_distribution[k] = sum(1 for w in windows if _is_dominant(w, k))

    return DatasetStats(
        dataset=dataset,
        n_houses=len(houses),
        n_windows_total=n_windows,
        n_windows_mix=n_mix,
        n_windows_pure=n_pure,
        device_coverage=dict(device_coverage),
        attribute_frequency=attr_frequency,
        yw_size_mean=float(yw_size_mean),
        yw_size_std=float(yw_size_std),
        yw_size_min=int(yw_size_min),
        yw_size_max=int(yw_size_max),
        dom_k_distribution=dom_k_distribution,
    )


def validate_training_batch(
    power: np.ndarray,
    labels: np.ndarray,
) -> Tuple[bool, List[str]]:
    """
    Training-batch validation

    Args:
        power: (batch_size, window_size)
        labels: (batch_size, num_attrs)

    Returns:
        (is_valid, issues)
    """
    issues = []

    # Shape check
    if power.ndim != 2:
        issues.append(f"power should be 2D, got {power.ndim}D")
    if labels.ndim != 2:
        issues.append(f"labels should be 2D, got {labels.ndim}D")

    if power.ndim == 2 and labels.ndim == 2:
        if power.shape[0] != labels.shape[0]:
            issues.append(f"Batch size mismatch: power {power.shape[0]} vs labels {labels.shape[0]}")

    # NaN/Inf check
    if np.any(np.isnan(power)):
        issues.append("power contains NaN")
    if np.any(np.isinf(power)):
        issues.append("power contains Inf")
    if np.any(np.isnan(labels)):
        issues.append("labels contains NaN")

    # Labels should be 0/1
    unique_labels = np.unique(labels)
    if not all(l in [0, 1] for l in unique_labels):
        issues.append(f"labels should be binary, got values: {unique_labels}")

    is_valid = len(issues) == 0
    return is_valid, issues


def validate_embeddings(
    embeddings: np.ndarray,
    expected_dim: int = 512,
    check_normalized: bool = True,
) -> Tuple[bool, List[str]]:
    """
    Embedding validation

    Args:
        embeddings: (N, dim)
        expected_dim: Expected dimension
        check_normalized: Whether to check L2 normalization

    Returns:
        (is_valid, issues)
    """
    issues = []

    if embeddings.ndim != 2:
        issues.append(f"embeddings should be 2D, got {embeddings.ndim}D")
        return False, issues

    if embeddings.shape[1] != expected_dim:
        issues.append(f"embedding dim {embeddings.shape[1]} != expected {expected_dim}")

    # NaN/Inf check
    if np.any(np.isnan(embeddings)):
        issues.append("embeddings contains NaN")
    if np.any(np.isinf(embeddings)):
        issues.append("embeddings contains Inf")

    # L2 normalization check
    if check_normalized:
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            mean_norm = np.mean(norms)
            issues.append(f"embeddings not normalized, mean norm: {mean_norm:.4f}")

    is_valid = len(issues) == 0
    return is_valid, issues


def validate_metrics(
    metrics: Dict[str, float],
    required_keys: List[str] = None,
) -> Tuple[bool, List[str]]:
    """
    Evaluation-metric validation

    Args:
        metrics: Metric dictionary
        required_keys: Required keys

    Returns:
        (is_valid, issues)
    """
    if required_keys is None:
        required_keys = ['micro_f1', 'jaccard']

    issues = []

    # Required-key check
    for key in required_keys:
        if key not in metrics:
            issues.append(f"Missing required metric: {key}")

    # Range check
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            if not 0.0 <= value <= 1.0:
                issues.append(f"{key} = {value} out of range [0, 1]")
            if np.isnan(value):
                issues.append(f"{key} is NaN")

    is_valid = len(issues) == 0
    return is_valid, issues
