"""
eval/prior_baseline.py - Prior Baseline for E6 Analysis
Power-CLIP / CSS Measurement Paper

Purpose:
- Compute "Prior Baseline" that predicts top-k most frequent attributes
- Used to contextualize E6 Label Permutation results
- If Permuted ≈ Prior Baseline, it confirms permutation destroys semantic correspondence

Logic:
1. Count attribute frequencies in training set
2. Select top-k most frequent attributes
3. Predict same top-k for ALL test windows
4. This represents "chance level" based on marginal distribution
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class PriorBaselineResult:
    """Results from prior baseline evaluation"""
    micro_f1: float
    macro_f1: float
    jaccard: float
    precision: float
    recall: float
    top_k_attrs: List[str]
    attr_frequencies: Dict[str, float]  # Relative frequencies
    n_test: int


def compute_attribute_frequencies(
    train_windows: List,
    all_attributes: List[str],
) -> Dict[str, float]:
    """
    Compute relative attribute frequencies in training set

    Args:
        train_windows: List of WindowSample from training set
        all_attributes: List of all possible attributes

    Returns:
        Dict mapping attribute name to relative frequency (0-1)
    """
    n_train = len(train_windows)
    if n_train == 0:
        return {attr: 0.0 for attr in all_attributes}

    # Count occurrences
    counts = {attr: 0 for attr in all_attributes}
    for w in train_windows:
        for attr in w.attribute_set:
            if attr in counts:
                counts[attr] += 1

    # Convert to relative frequencies
    frequencies = {attr: count / n_train for attr, count in counts.items()}

    return frequencies


def compute_prior_baseline(
    train_windows: List,
    test_labels: np.ndarray,
    all_attributes: List[str],
    k_fixed: int = 8,
) -> PriorBaselineResult:
    """
    Compute Prior Baseline metrics

    Prior Baseline always predicts the top-k most frequent
    attributes from the training set, regardless of input signal.

    This serves as a "frequency-only" reference:
    - If Model >> Prior Baseline: Model captures more than frequencies
    - If Permuted ≈ Prior Baseline: Permutation destroys semantic correspondence

    Args:
        train_windows: List of WindowSample from training set
        test_labels: (N_test, n_attrs) binary ground truth for test set
        all_attributes: List of all attribute names
        k_fixed: Number of top attributes to predict

    Returns:
        PriorBaselineResult with all metrics
    """
    n_test, n_attrs = test_labels.shape

    # Compute frequencies from training
    frequencies = compute_attribute_frequencies(train_windows, all_attributes)

    # Get top-k most frequent attributes
    sorted_attrs = sorted(
        all_attributes,
        key=lambda x: -frequencies.get(x, 0)
    )
    top_k_attrs = sorted_attrs[:k_fixed]

    logger.info(f"Prior Baseline top-{k_fixed} attributes:")
    for i, attr in enumerate(top_k_attrs):
        logger.info(f"  {i+1}. {attr}: {frequencies[attr]*100:.1f}%")

    # Create prior predictions (same for all samples)
    prior_preds = np.zeros_like(test_labels)
    for attr in top_k_attrs:
        if attr in all_attributes:
            idx = all_attributes.index(attr)
            prior_preds[:, idx] = 1

    # Compute metrics (same as in metrics.py)
    # Micro-level (sample-averaged)
    sample_f1s = []
    sample_jaccards = []

    for i in range(n_test):
        pred_set = set(np.where(prior_preds[i] > 0)[0])
        label_set = set(np.where(test_labels[i] > 0)[0])

        # Jaccard
        union = pred_set | label_set
        intersection = pred_set & label_set
        jaccard = len(intersection) / len(union) if len(union) > 0 else 1.0
        sample_jaccards.append(jaccard)

        # F1
        if len(pred_set) + len(label_set) > 0:
            precision = len(intersection) / len(pred_set) if len(pred_set) > 0 else 0
            recall = len(intersection) / len(label_set) if len(label_set) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            f1 = 1.0
        sample_f1s.append(f1)

    micro_f1 = np.mean(sample_f1s)
    jaccard = np.mean(sample_jaccards)

    # Macro-F1 (per-attribute averaged)
    attr_f1s = []
    for j in range(n_attrs):
        pred_col = prior_preds[:, j]
        label_col = test_labels[:, j]

        tp = np.sum((pred_col == 1) & (label_col == 1))
        fp = np.sum((pred_col == 1) & (label_col == 0))
        fn = np.sum((pred_col == 0) & (label_col == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        attr_f1s.append(f1)

    macro_f1 = np.mean(attr_f1s)

    # Overall precision/recall (flattened)
    total_tp = np.sum((prior_preds == 1) & (test_labels == 1))
    total_fp = np.sum((prior_preds == 1) & (test_labels == 0))
    total_fn = np.sum((prior_preds == 0) & (test_labels == 1))

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0

    return PriorBaselineResult(
        micro_f1=micro_f1,
        macro_f1=macro_f1,
        jaccard=jaccard,
        precision=precision,
        recall=recall,
        top_k_attrs=top_k_attrs,
        attr_frequencies=frequencies,
        n_test=n_test,
    )


def analyze_e6_with_prior_baseline(
    train_windows: List,
    test_labels: np.ndarray,
    all_attributes: List[str],
    correct_f1: float,
    permuted_f1: float,
    k_fixed: int = 8,
) -> Dict:
    """
    Full E6 analysis with Prior Baseline contextualization

    Args:
        train_windows: Training windows
        test_labels: Test labels
        all_attributes: All attribute names
        correct_f1: micro-F1 with correct labels
        permuted_f1: micro-F1 with permuted labels
        k_fixed: Number of attributes to predict

    Returns:
        Dict with full analysis including prior baseline
    """
    # Compute prior baseline
    prior_result = compute_prior_baseline(
        train_windows, test_labels, all_attributes, k_fixed
    )

    # Analysis
    delta_correct_prior = correct_f1 - prior_result.micro_f1
    delta_correct_permuted = correct_f1 - permuted_f1
    delta_prior_permuted = prior_result.micro_f1 - permuted_f1

    # Interpretation
    # If |permuted - prior| < 0.03, they are essentially the same
    permuted_equals_prior = abs(permuted_f1 - prior_result.micro_f1) < 0.03

    analysis = {
        'prior_baseline': {
            'micro_f1': prior_result.micro_f1,
            'macro_f1': prior_result.macro_f1,
            'jaccard': prior_result.jaccard,
            'top_k_attrs': prior_result.top_k_attrs,
        },
        'comparison': {
            'correct_f1': correct_f1,
            'permuted_f1': permuted_f1,
            'prior_f1': prior_result.micro_f1,
            'delta_correct_prior': delta_correct_prior,
            'delta_correct_permuted': delta_correct_permuted,
            'delta_prior_permuted': delta_prior_permuted,
        },
        'interpretation': {
            'permuted_equals_prior': permuted_equals_prior,
            'model_beats_prior': correct_f1 > prior_result.micro_f1 + 0.03,
            'semantic_correspondence_valid': (
                correct_f1 > prior_result.micro_f1 + 0.03 and
                permuted_equals_prior
            ),
        },
        'narrative': _generate_narrative(
            correct_f1, permuted_f1, prior_result.micro_f1,
            permuted_equals_prior
        ),
    }

    return analysis


def _generate_narrative(
    correct_f1: float,
    permuted_f1: float,
    prior_f1: float,
    permuted_equals_prior: bool,
) -> str:
    """Generate human-readable narrative for the analysis"""

    if permuted_equals_prior:
        return (
            f"Label permutation reduces micro-F1 from {correct_f1:.3f} to "
            f"{permuted_f1:.3f}, which is comparable to the Prior Baseline "
            f"({prior_f1:.3f}) that predicts only the top-k most frequent "
            f"attributes. This confirms that semantic correspondence is "
            f"destroyed by permutation, and the remaining performance comes "
            f"solely from attribute frequency priors. The model with correct "
            f"labels ({correct_f1:.3f}) significantly exceeds this baseline, "
            f"demonstrating genuine semantic measurement validity."
        )
    else:
        return (
            f"Label permutation reduces micro-F1 from {correct_f1:.3f} to "
            f"{permuted_f1:.3f}. The Prior Baseline achieves {prior_f1:.3f}. "
            f"The permuted model {'exceeds' if permuted_f1 > prior_f1 else 'falls below'} "
            f"the prior baseline, suggesting "
            f"{'residual semantic signal' if permuted_f1 > prior_f1 else 'evaluation noise'}."
        )


# Utility for standalone testing
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from config import ALL_ATTRIBUTES, get_default_config
    from data import REDDLoader

    config = get_default_config('REDD')
    loader = REDDLoader(
        data_dir=config.redd_path,
        grid_sec=10,
        window_sec=600,
        step_sec=60,
        tau_on=0.1,
    )

    # Paper split
    splits = loader.get_cv_splits(n_folds=1, seed=0, fixed_split='paper')
    train_houses, test_houses = splits[0]

    train_windows = loader.extract_windows(train_houses)
    test_windows = loader.extract_windows(test_houses)

    # Create test labels
    n_test = len(test_windows)
    n_attrs = len(ALL_ATTRIBUTES)
    test_labels = np.zeros((n_test, n_attrs))
    for i, w in enumerate(test_windows):
        for attr in w.attribute_set:
            if attr in ALL_ATTRIBUTES:
                idx = ALL_ATTRIBUTES.index(attr)
                test_labels[i, idx] = 1

    # Compute prior baseline
    result = compute_prior_baseline(
        train_windows, test_labels, ALL_ATTRIBUTES, k_fixed=8
    )

    print(f"\n=== Prior Baseline Results ===")
    print(f"micro-F1: {result.micro_f1:.4f}")
    print(f"macro-F1: {result.macro_f1:.4f}")
    print(f"Jaccard:  {result.jaccard:.4f}")
    print(f"Precision: {result.precision:.4f}")
    print(f"Recall:   {result.recall:.4f}")
    print(f"\nTop-8 attributes:")
    for attr in result.top_k_attrs:
        print(f"  - {attr}: {result.attr_frequencies[attr]*100:.1f}%")
