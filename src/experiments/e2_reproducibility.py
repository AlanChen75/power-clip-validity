"""
experiments/e2_reproducibility.py - E2 Reproducibility
Power-CLIP / CSS Measurement Paper

Implements experiment E2:
- Fix split_seed and scan model_seed
- seeds: model_seed ∈ {0,1,2}
- Output: table of mean ± std for each dataset (fold std vs seed std)
"""

import logging
from pathlib import Path
from typing import List
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ExperimentConfig, ALL_ATTRIBUTES
from contracts.eval import ExperimentResult, FoldResult

logger = logging.getLogger(__name__)


def run_e2_reproducibility(
    config: ExperimentConfig,
    dataset: str,
    seeds: List[int],
    result: ExperimentResult,
    output_dir: Path,
    fixed_split: str = None,
) -> ExperimentResult:
    """
    Run E2: Reproducibility.

    Args:
        config: Experiment configuration
        dataset: Dataset name
        seeds: model_seed list
        result: Result container
        output_dir: Output directory

    Returns:
        Updated ExperimentResult
    """
    from .e1_correspondence import run_e1_correspondence

    logger.info(f"Running E2 with seeds: {seeds}")

    # Collect results for each seed
    seed_results = {}

    for seed in seeds:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running with seed {seed}")
        logger.info(f"{'='*50}")

        # Modify configuration to use a specific seed
        seed_config = config
        seed_config.cv.model_seeds = [seed]

        # Create temporary result container
        seed_result = ExperimentResult(
            experiment_type=result.experiment_type,
            dataset=dataset,
            run_id=f"{result.run_id}_seed{seed}",
        )

        # Run E1
        seed_result = run_e1_correspondence(
            config=seed_config,
            dataset=dataset,
            result=seed_result,
            output_dir=output_dir,
            validate_data=True,
            fixed_split=fixed_split,
        )

        seed_result.compute_aggregated()
        seed_results[seed] = seed_result

        # Add fold results to the main result
        for fold_result in seed_result.fold_results:
            fold_result.seed = seed
            result.fold_results.append(fold_result)

    # Compute seed variability
    result.seed_variability = _compute_seed_variability(seed_results, seeds)

    logger.info("\nSeed Variability Summary:")
    for key, value in result.seed_variability.items():
        logger.info(f"  {key}: {value}")

    return result


def _compute_seed_variability(
    seed_results: dict,
    seeds: List[int],
) -> dict:
    """
    Compute seed variability.

    Distinguish:
    - fold_std: variation from CV splitting
    - seed_std: variation from model initialization
    """
    # Collect aggregated results for each seed
    f1_by_seed = []
    jaccard_by_seed = []

    for seed in seeds:
        if seed in seed_results:
            agg = seed_results[seed].aggregated
            if agg:
                f1_by_seed.append(agg.get('micro_f1_mean', 0))
                jaccard_by_seed.append(agg.get('jaccard_mean', 0))

    # Seed std (across seeds)
    seed_std_f1 = np.std(f1_by_seed) if len(f1_by_seed) > 1 else 0
    seed_std_jaccard = np.std(jaccard_by_seed) if len(jaccard_by_seed) > 1 else 0

    # Fold std (average of per-seed fold std)
    fold_stds_f1 = []
    fold_stds_jaccard = []

    for seed in seeds:
        if seed in seed_results:
            agg = seed_results[seed].aggregated
            if agg:
                fold_stds_f1.append(agg.get('micro_f1_std', 0))
                fold_stds_jaccard.append(agg.get('jaccard_std', 0))

    avg_fold_std_f1 = np.mean(fold_stds_f1) if fold_stds_f1 else 0
    avg_fold_std_jaccard = np.mean(fold_stds_jaccard) if fold_stds_jaccard else 0

    return {
        'seeds': seeds,
        'n_seeds': len(seeds),
        # Average performance
        'micro_f1_mean': float(np.mean(f1_by_seed)) if f1_by_seed else 0,
        'jaccard_mean': float(np.mean(jaccard_by_seed)) if jaccard_by_seed else 0,
        # Seed variability
        'seed_std_f1': float(seed_std_f1),
        'seed_std_jaccard': float(seed_std_jaccard),
        # Fold variability (average)
        'avg_fold_std_f1': float(avg_fold_std_f1),
        'avg_fold_std_jaccard': float(avg_fold_std_jaccard),
        # Variation-source comparison
        'seed_vs_fold_ratio_f1': float(seed_std_f1 / avg_fold_std_f1) if avg_fold_std_f1 > 0 else 0,
    }
