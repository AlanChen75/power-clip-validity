"""
experiments/e9_shift.py - E9 Distributional Shift Analysis
Power-CLIP / CSS Measurement Paper

Implements experiment E9:
- Shift metric: KS statistic
- Validity metrics: micro-F1/Jaccard
- Output: scatter plot (shift magnitude vs performance drop)

Note: E9 can show only correlation; it must not claim causality.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ExperimentConfig, ALL_ATTRIBUTES
from contracts.eval import ExperimentResult, ShiftMetrics
from eval.negative_controls import compute_distribution_shift

logger = logging.getLogger(__name__)


def run_e9_shift_analysis(
    config: ExperimentConfig,
    dataset: str,
    result: ExperimentResult,
    output_dir: Path,
    fixed_split: str = None,
) -> ExperimentResult:
    """
    Run E9: Distributional Shift Analysis.

    Analyze the association between train/test distribution shift and performance degradation.

    Args:
        config: Experiment configuration
        dataset: Dataset name
        result: Result container
        output_dir: Output directory

    Returns:
        Updated ExperimentResult
    """
    from data import REDDLoader, REFITLoader

    logger.info("Running E9: Distributional Shift Analysis")

    # Load data
    if dataset == "REDD":
        loader = REDDLoader(
            data_dir=config.redd_path,
            grid_sec=config.data.grid_sec,
            window_sec=config.data.window_sec,
            step_sec=config.data.step_sec,
            tau_on=config.data.tau_on,
        )
    else:
        loader = REFITLoader(
            data_dir=config.refit_path,
            grid_sec=config.data.grid_sec,
            window_sec=config.data.window_sec,
            step_sec=config.data.step_sec,
            tau_on=config.data.tau_on,
            max_gap_sec=config.data.max_gap_sec,
        )

    # CV splits
    splits = loader.get_cv_splits(
        n_folds=config.cv.n_folds,
        seed=config.cv.split_seed,
        fixed_split=fixed_split,
    )

    shift_performance_pairs = []

    for fold_id, (train_houses, test_houses) in enumerate(splits):
        logger.info(f"\n--- Fold {fold_id} ---")

        # Extract windows
        if dataset == "REDD":
            train_windows = loader.extract_windows(train_houses)
            test_windows = loader.extract_windows(test_houses)
        else:
            train_windows, _ = loader.extract_windows(train_houses)
            test_windows, _ = loader.extract_windows(test_houses)

        # Compute power-distribution shift
        train_power = np.concatenate([w.power for w in train_windows])
        test_power = np.concatenate([w.power for w in test_windows])

        shift = compute_distribution_shift(train_power, test_power)

        shift_metrics = ShiftMetrics(
            ks_statistic=shift['ks_statistic'],
            ks_pvalue=shift['ks_pvalue'],
            mean_shift=shift['mean_shift'],
            std_ratio=shift['std_ratio'],
        )

        logger.info(f"  KS statistic: {shift_metrics.ks_statistic:.4f}")
        logger.info(f"  Mean shift: {shift_metrics.mean_shift:.2f}")

        # Get performance from existing fold results
        if fold_id < len(result.fold_results):
            fold_result = result.fold_results[fold_id]
            if fold_result.metrics_top_k:
                performance = fold_result.metrics_top_k.micro_f1
                shift_metrics.performance_drop = None  # Requires a baseline to compute drop

                shift_performance_pairs.append({
                    'fold': fold_id,
                    'ks_statistic': shift_metrics.ks_statistic,
                    'mean_shift': shift_metrics.mean_shift,
                    'micro_f1': performance,
                })

            fold_result.shift_metrics = shift_metrics

    # Compute correlation
    if len(shift_performance_pairs) >= 3:
        ks_values = [p['ks_statistic'] for p in shift_performance_pairs]
        f1_values = [p['micro_f1'] for p in shift_performance_pairs]

        # Pearson correlation
        correlation = np.corrcoef(ks_values, f1_values)[0, 1]

        result.aggregated['shift_analysis'] = {
            'n_folds': len(shift_performance_pairs),
            'ks_vs_f1_correlation': float(correlation) if not np.isnan(correlation) else 0,
            'shift_performance_pairs': shift_performance_pairs,
            'interpretation': 'Negative correlation suggests shift degrades performance',
        }

        logger.info(f"\nShift vs Performance Correlation: {correlation:.4f}")
    else:
        result.aggregated['shift_analysis'] = {
            'status': 'insufficient_data',
            'n_folds': len(shift_performance_pairs),
        }

    return result
