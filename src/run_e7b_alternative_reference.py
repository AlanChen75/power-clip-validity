#!/usr/bin/env python3
"""
run_e7b_alternative_reference.py - E7b Alternative Reference Standard Test

Use ViT-B/16 as an alternative text encoder and verify:
1. E1 correspondence-validity trends are consistent
2. E6 negative-control trends are consistent

Purpose: show that conclusions do not depend on one encoder choice.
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
from experiments.e6_negative_controls import run_e6_negative_controls

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_e7b():
    """Run E7b: Alternative Reference Standard Test."""

    # Create configuration with ViT-B/16 as the alternative
    config = get_default_config("REDD")

    # Key change: replace the text encoder
    config.model.text_encoder_name = "ViT-B-16"  # Alternative to ViT-B-32
    config.model.text_encoder_pretrained = "openai"

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"../outputs_e7b/{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("E7b: Alternative Reference Standard Test")
    logger.info("=" * 60)
    logger.info(f"Text Encoder: {config.model.text_encoder_name}")
    logger.info(f"Pretrained: {config.model.text_encoder_pretrained}")

    # Create result container
    result = ExperimentResult(
        experiment_type="E7b_alternative_reference",
        dataset="REDD",
        run_id=f"e7b_vit_b_16_{timestamp}",
    )

    # Step 1: Run E1 Correspondence
    logger.info("\n[Step 1] Running E1 with ViT-B/16...")
    result = run_e1_correspondence(
        config=config,
        dataset="REDD",
        result=result,
        output_dir=output_dir,
        validate_data=True,
        fixed_split="paper",  # Paper Split: H1-2 train, H3-6 test
    )

    result.compute_aggregated()

    e1_f1 = result.aggregated.get('micro_f1_mean', 0)
    e1_jaccard = result.aggregated.get('jaccard_mean', 0)

    logger.info(f"\nE1 Results (ViT-B/16):")
    logger.info(f"  micro_f1: {e1_f1:.4f}")
    logger.info(f"  jaccard: {e1_jaccard:.4f}")

    # Step 2: Run E6 Negative Controls (power_matched only)
    logger.info("\n[Step 2] Running E6 with ViT-B/16...")
    result = run_e6_negative_controls(
        config=config,
        dataset="REDD",
        nc_types=['power_matched'],  # Only power matched is needed for the stricter test
        result=result,
        output_dir=output_dir,
        fixed_split="paper",
    )

    # Extract NC results
    nc_summary = result.nc_summary.get('power_matched', {})
    nc_delta = nc_summary.get('delta_f1_mean', 0)
    nc_status = nc_summary.get('overall_status', 'UNKNOWN')

    logger.info(f"\nE6 Results (ViT-B/16):")
    logger.info(f"  Power Matched Δ_F1: {nc_delta:.4f}")
    logger.info(f"  Status: {nc_status}")

    # Step 3: Compare with main results
    logger.info("\n" + "=" * 60)
    logger.info("COMPARISON WITH MAIN RESULTS (ViT-B/32)")
    logger.info("=" * 60)

    # Main results from previous experiments
    main_e1_f1 = 0.6456
    main_nc_delta = 0.4367

    comparison = {
        'main_encoder': 'ViT-B-32',
        'alt_encoder': 'ViT-B-16',
        'main_e1_f1': main_e1_f1,
        'alt_e1_f1': e1_f1,
        'e1_diff': abs(e1_f1 - main_e1_f1),
        'main_nc_delta': main_nc_delta,
        'alt_nc_delta': nc_delta,
        'nc_diff': abs(nc_delta - main_nc_delta),
    }

    # Determine trend consistency
    e1_consistent = e1_f1 > 0.5  # Same pass threshold
    nc_consistent = nc_delta > 0.15  # Same pass threshold

    comparison['e1_trend_consistent'] = e1_consistent
    comparison['nc_trend_consistent'] = nc_consistent
    comparison['overall_consistent'] = e1_consistent and nc_consistent

    logger.info(f"\n{'Metric':<20} | {'ViT-B/32':<12} | {'ViT-B/16':<12} | {'Diff':<10} | {'Consistent':<10}")
    logger.info("-" * 70)
    logger.info(f"{'E1 micro_f1':<20} | {main_e1_f1:<12.4f} | {e1_f1:<12.4f} | {comparison['e1_diff']:<10.4f} | {'yes' if e1_consistent else 'no'}")
    logger.info(f"{'E6 NC Δ_F1':<20} | {main_nc_delta:<12.4f} | {nc_delta:<12.4f} | {comparison['nc_diff']:<10.4f} | {'yes' if nc_consistent else 'no'}")

    if comparison['overall_consistent']:
        logger.info("\nCONCLUSION: Results are consistent across text encoders.")
        logger.info("   The validity conclusions do not depend on the specific encoder choice.")
    else:
        logger.info("\nWARNING: Some inconsistencies detected. Review needed.")

    # Save results
    result_dict = {
        'experiment_type': 'E7b_alternative_reference',
        'text_encoder': config.model.text_encoder_name,
        'dataset': result.dataset,
        'run_id': result.run_id,
        'e1_results': {
            'micro_f1': e1_f1,
            'jaccard': e1_jaccard,
        },
        'e6_results': {
            'nc_type': 'power_matched',
            'delta_f1': nc_delta,
            'status': nc_status,
        },
        'comparison': comparison,
        'aggregated': result.aggregated,
        'nc_summary': result.nc_summary,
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

    result_file = output_dir / "e7b_results.json"
    with open(result_file, 'w') as f:
        json.dump(result_dict, f, indent=2)

    logger.info(f"\nResults saved to: {result_file}")

    return result, comparison


if __name__ == "__main__":
    result, comparison = run_e7b()
