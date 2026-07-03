#!/usr/bin/env python3
"""
run_e9_analysis.py - E9 Distributional Shift Analysis

Run E1 + E9 to analyze the association between distribution shift and performance.
"""

import sys
import logging
from pathlib import Path
from datetime import datetime
import json
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import get_default_config
from contracts.eval import ExperimentResult
from experiments.e1_correspondence import run_e1_correspondence
from experiments.e9_shift import run_e9_shift_analysis

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_e9_with_correlation():
    """Run E1 + E9 and compute correlation analysis."""

    # Create configuration
    config = get_default_config("REDD")

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"../outputs_e9/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("E9 Distributional Shift Analysis")
    logger.info("=" * 60)

    # Create result container
    result = ExperimentResult(
        experiment_type="E9_shift_analysis",
        dataset="REDD",
        run_id=f"e9_{timestamp}",
    )

    # Step 1: Run E1 to obtain baseline performance
    logger.info("\n[Step 1] Running E1 for baseline performance...")
    result = run_e1_correspondence(
        config=config,
        dataset="REDD",
        result=result,
        output_dir=output_dir,
        validate_data=True,
        fixed_split="paper",  # Paper Split: H1-2 train, H3-6 test
    )

    # Compute aggregates
    result.compute_aggregated()

    logger.info(f"\nE1 Results:")
    logger.info(f"  micro_f1: {result.aggregated.get('micro_f1_mean', 0):.4f}")
    logger.info(f"  jaccard: {result.aggregated.get('jaccard_mean', 0):.4f}")

    # Step 2: Run E9 analysis
    logger.info("\n[Step 2] Running E9 Shift Analysis...")
    result = run_e9_shift_analysis(
        config=config,
        dataset="REDD",
        result=result,
        output_dir=output_dir,
        fixed_split="paper",
    )

    # Step 3: Extended correlation analysis
    logger.info("\n[Step 3] Extended Correlation Analysis...")

    shift_analysis = result.aggregated.get('shift_analysis', {})

    if shift_analysis.get('shift_performance_pairs'):
        pairs = shift_analysis['shift_performance_pairs']

        # Compute Spearman correlation
        from scipy.stats import spearmanr, pearsonr

        ks_values = [p['ks_statistic'] for p in pairs]
        f1_values = [p['micro_f1'] for p in pairs]
        mean_shifts = [p['mean_shift'] for p in pairs]

        # Pearson (linear)
        pearson_r, pearson_p = pearsonr(ks_values, f1_values)

        # Spearman (monotonic)
        spearman_r, spearman_p = spearmanr(ks_values, f1_values)

        # Extended analysis results
        extended_analysis = {
            'pearson_correlation': float(pearson_r),
            'pearson_pvalue': float(pearson_p),
            'spearman_correlation': float(spearman_r),
            'spearman_pvalue': float(spearman_p),
            'ks_mean': float(np.mean(ks_values)),
            'ks_std': float(np.std(ks_values)),
            'f1_mean': float(np.mean(f1_values)),
            'f1_std': float(np.std(f1_values)),
            'mean_shift_mean': float(np.mean(mean_shifts)),
            'mean_shift_std': float(np.std(mean_shifts)),
        }

        # Decision rule analysis
        # If KS > threshold, predict a validity failure
        ks_threshold = 0.3  # Tunable

        extended_analysis['decision_rule'] = {
            'ks_threshold': ks_threshold,
            'interpretation': 'If KS > threshold, distributional validity may be compromised',
        }

        result.aggregated['extended_shift_analysis'] = extended_analysis

        # Print results
        logger.info("\n" + "=" * 50)
        logger.info("EXTENDED SHIFT ANALYSIS")
        logger.info("=" * 50)
        logger.info(f"Pearson r (KS vs F1): {pearson_r:.4f} (p={pearson_p:.4f})")
        logger.info(f"Spearman ρ (KS vs F1): {spearman_r:.4f} (p={spearman_p:.4f})")
        logger.info(f"KS statistic: {np.mean(ks_values):.4f} ± {np.std(ks_values):.4f}")
        logger.info(f"Mean shift: {np.mean(mean_shifts):.2f} ± {np.std(mean_shifts):.2f}")

        # Interpretation
        if spearman_r < -0.5:
            interpretation = "Strong negative correlation: Higher shift → Lower performance"
        elif spearman_r < -0.3:
            interpretation = "Moderate negative correlation: Shift tends to degrade performance"
        elif spearman_r < 0.3:
            interpretation = "Weak/no correlation: Shift magnitude alone doesn't predict performance"
        else:
            interpretation = "Positive correlation: Unexpected, may indicate confounding"

        logger.info(f"\nInterpretation: {interpretation}")
        result.aggregated['shift_interpretation'] = interpretation

    # Save results
    result_dict = {
        'experiment_type': result.experiment_type,
        'dataset': result.dataset,
        'run_id': result.run_id,
        'aggregated': result.aggregated,
        'fold_results': [
            {
                'fold_id': fr.fold_id,
                'metrics_top_k': {
                    'micro_f1': fr.metrics_top_k.micro_f1,
                    'jaccard': fr.metrics_top_k.jaccard,
                } if fr.metrics_top_k else None,
                'shift_metrics': {
                    'ks_statistic': fr.shift_metrics.ks_statistic,
                    'mean_shift': fr.shift_metrics.mean_shift,
                } if fr.shift_metrics else None,
            }
            for fr in result.fold_results
        ],
    }

    # Convert numpy types to Python native for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    result_dict = convert_numpy(result_dict)

    result_file = output_dir / "e9_results.json"
    with open(result_file, 'w') as f:
        json.dump(result_dict, f, indent=2)

    logger.info(f"\nResults saved to: {result_file}")

    return result


if __name__ == "__main__":
    result = run_e9_with_correlation()
