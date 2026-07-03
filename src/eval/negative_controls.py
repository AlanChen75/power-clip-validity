"""
eval/negative_controls.py - Negative Control Tests (E6)
Power-CLIP / CSS Measurement Paper

Implements:
- NC-Label Permutation: Shuffle window labels
- NC-Power Matched Decoy: Match power distribution but wrong semantics
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp


@dataclass
class NCResults:
    """Negative control results"""
    correct_micro_f1: float
    correct_jaccard: float
    nc_micro_f1: float
    nc_jaccard: float
    delta_micro_f1: float
    delta_jaccard: float
    relative_drop_f1: float
    relative_drop_jaccard: float
    pass_threshold: bool  # Δ >= 0.15 AND relative >= 25%


def nc_label_permutation(
    labels: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """
    NC-Label Permutation: Randomly shuffle labels
    
    Breaks the correspondence between windows and their attribute sets.
    
    Args:
        labels: (N, num_attrs) multi-hot labels
        seed: Random seed for reproducibility
    
    Returns:
        Shuffled labels (N, num_attrs)
    """
    np.random.seed(seed)
    shuffled_indices = np.random.permutation(len(labels))
    return labels[shuffled_indices]


def compute_power_features(
    power_windows: np.ndarray,
) -> np.ndarray:
    """
    Compute power summary features for matching
    
    Features: mean, std, max, min, p10, p90, plus histogram
    
    Args:
        power_windows: (N, window_size) power signals
    
    Returns:
        (N, feature_dim) feature vectors
    """
    features = []
    
    for power in power_windows:
        # Basic stats
        mean_p = np.mean(power)
        std_p = np.std(power)
        max_p = np.max(power)
        min_p = np.min(power)
        p10 = np.percentile(power, 10)
        p90 = np.percentile(power, 90)
        
        # Log1p histogram (10 bins)
        log_power = np.log1p(np.abs(power))
        hist, _ = np.histogram(log_power, bins=10, range=(0, 10))
        hist = hist / (hist.sum() + 1e-8)  # Normalize
        
        feature = np.concatenate([
            [mean_p, std_p, max_p, min_p, p10, p90],
            hist
        ])
        features.append(feature)
    
    return np.array(features)


def nc_power_matched_decoy(
    power_windows: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    exclude_same_house: bool = True,
    house_ids: np.ndarray = None,
) -> Tuple[np.ndarray, Dict]:
    """
    NC-Power Matched Decoy: Match power distribution but wrong semantics
    
    For each window, find another window with:
    - Different attribute set (semantics mismatch)
    - Similar power distribution (power-matched)
    
    Args:
        power_windows: (N, window_size) power signals
        labels: (N, num_attrs) multi-hot labels
        seed: Random seed
        exclude_same_house: If True, exclude matches from same house
        house_ids: (N,) house IDs for each window
    
    Returns:
        Matched labels (N, num_attrs)
        Match statistics dict
    """
    np.random.seed(seed)

    N = len(power_windows)

    # Compute power features
    features = compute_power_features(power_windows)

    # Chunked BLAS matmul for memory safety on 32 GB RAM machines.
    # Naive `1 - X @ X.T` peaks at ~2*N^2*8 bytes (40 GB for N=50000) due to
    # numpy creating an intermediate then a separate `1 - ...` result, which
    # triggers OOM on 31 GB hosts. We compute row-chunks of size CHUNK and
    # reduce to argmin per row, never holding more than CHUNK*N*8 bytes
    # (~0.8 GB for CHUNK=2000).
    _features_n = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)

    # Convert labels to integer hashes for fast equality comparison
    label_hashes = np.array(
        [hash(frozenset(np.where(l > 0)[0])) for l in labels]
    )
    if house_ids is not None:
        house_ids_arr = np.asarray(house_ids)

    matched_labels = np.zeros_like(labels)
    match_distances = []
    unmatched_count = 0

    CHUNK = 2000  # rows per chunk; ~CHUNK*N*8 bytes per iteration

    for chunk_start in range(0, N, CHUNK):
        chunk_end = min(chunk_start + CHUNK, N)
        # Cosine similarity for chunk_size rows × N cols (multi-core BLAS)
        chunk_sim = _features_n[chunk_start:chunk_end] @ _features_n.T
        # In-place transform to cosine distance
        np.negative(chunk_sim, out=chunk_sim)
        chunk_sim += 1.0
        np.clip(chunk_sim, 0.0, 2.0, out=chunk_sim)
        chunk_dist = chunk_sim

        for local_i, i in enumerate(range(chunk_start, chunk_end)):
            valid = (label_hashes != label_hashes[i])
            valid[i] = False
            if exclude_same_house and house_ids is not None:
                valid &= (house_ids_arr != house_ids_arr[i])

            valid_idx = np.where(valid)[0]
            if valid_idx.size == 0:
                random_idx = np.random.randint(N)
                while random_idx == i:
                    random_idx = np.random.randint(N)
                matched_labels[i] = labels[random_idx]
                unmatched_count += 1
                continue

            local_dists = chunk_dist[local_i, valid_idx]
            local_best = int(np.argmin(local_dists))
            best_match_idx = int(valid_idx[local_best])
            matched_labels[i] = labels[best_match_idx]
            match_distances.append(float(local_dists[local_best]))

        del chunk_sim, chunk_dist  # release before next chunk
    
    # Statistics
    stats = {
        'mean_match_distance': np.mean(match_distances) if match_distances else 0,
        'std_match_distance': np.std(match_distances) if match_distances else 0,
        'unmatched_ratio': unmatched_count / N,
        'n_samples': N,
    }
    
    return matched_labels, stats


def evaluate_negative_control(
    correct_results: Dict,
    nc_results: Dict,
    delta_threshold: float = 0.15,
    relative_threshold: float = 0.25,
) -> NCResults:
    """
    Evaluate negative control against correct results
    
    E6 pass criteria:
    - Δ = Correct - NC >= 0.15 (absolute drop)
    - Relative drop >= 25%
    
    Args:
        correct_results: Results with correct labels
        nc_results: Results with negative control labels
        delta_threshold: Absolute drop threshold (default 0.15)
        relative_threshold: Relative drop threshold (default 0.25)
    
    Returns:
        NCResults with comparison
    """
    # Get metrics
    correct_f1 = correct_results['top_k'].micro_f1
    correct_jaccard = correct_results['top_k'].jaccard
    nc_f1 = nc_results['top_k'].micro_f1
    nc_jaccard = nc_results['top_k'].jaccard
    
    # Compute deltas
    delta_f1 = correct_f1 - nc_f1
    delta_jaccard = correct_jaccard - nc_jaccard
    
    # Compute relative drops
    relative_f1 = delta_f1 / correct_f1 if correct_f1 > 0 else 0
    relative_jaccard = delta_jaccard / correct_jaccard if correct_jaccard > 0 else 0
    
    # Check pass criteria
    pass_threshold = (
        delta_f1 >= delta_threshold and 
        relative_f1 >= relative_threshold
    )
    
    return NCResults(
        correct_micro_f1=correct_f1,
        correct_jaccard=correct_jaccard,
        nc_micro_f1=nc_f1,
        nc_jaccard=nc_jaccard,
        delta_micro_f1=delta_f1,
        delta_jaccard=delta_jaccard,
        relative_drop_f1=relative_f1,
        relative_drop_jaccard=relative_jaccard,
        pass_threshold=pass_threshold,
    )


def compute_distribution_shift(
    train_power: np.ndarray,
    test_power: np.ndarray,
) -> Dict[str, float]:
    """
    Compute distribution shift metrics between train and test
    
    Uses the KS statistic for E9 shift measurement.
    
    Args:
        train_power: (N1,) flattened training power values
        test_power: (N2,) flattened test power values
    
    Returns:
        Dict with shift metrics
    """
    # KS statistic
    ks_stat, ks_pvalue = ks_2samp(train_power, test_power)
    
    # Basic stats comparison
    train_mean = np.mean(train_power)
    test_mean = np.mean(test_power)
    train_std = np.std(train_power)
    test_std = np.std(test_power)
    
    return {
        'ks_statistic': ks_stat,
        'ks_pvalue': ks_pvalue,
        'mean_shift': abs(train_mean - test_mean),
        'std_ratio': test_std / (train_std + 1e-8),
    }
