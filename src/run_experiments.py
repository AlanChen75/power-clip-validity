#!/usr/bin/env python3
"""
run_experiments.py - Experiment runner CLI
Power-CLIP / CSS Measurement Paper

Provides:
- Unified entry point
- Standardized output format
- Error handling and recovery

Usage:
    python run_experiments.py --experiment E1 --dataset REDD
    python run_experiments.py --experiment E6 --dataset REDD --nc-types label_permutation power_matched
    python run_experiments.py --experiment E10 --dataset REDD --dom-ks 0.5 0.6 0.7 0.8 0.9
    python run_experiments.py --pilot  # Quick validation
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

# Setup path
sys.path.insert(0, str(Path(__file__).parent))

from config import ExperimentConfig, get_default_config
from experiments.orchestrator import ExperimentOrchestrator, OrchestratorConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_pilot():
    """Run quick pilot validation."""
    logger.info("="*60)
    logger.info("PILOT EXPERIMENT")
    logger.info("="*60)

    config = get_default_config()

    # Run only 1 fold and 10 epochs for quick validation
    config.cv.n_folds = 1
    config.training.epochs = 10

    orch_config = OrchestratorConfig(
        output_dir="outputs/pilot",
        validate_data=True,
        min_coverage=50,  # Lower threshold
    )

    orchestrator = ExperimentOrchestrator(config, orch_config)
    result = orchestrator.run("E1", "REDD")

    logger.info("\nPilot completed!")
    logger.info(f"Validation: {'PASSED' if result.validation_passed else 'FAILED'}")

    if result.aggregated:
        logger.info(f"Micro-F1: {result.aggregated.get('micro_f1_mean', 'N/A')}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Power-CLIP Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run E1 Correspondence on REDD
  python run_experiments.py --experiment E1 --dataset REDD

  # Run E2 Reproducibility with multiple seeds
  python run_experiments.py --experiment E2 --dataset REDD --seeds 0 1 2

  # Run E6 Negative Controls
  python run_experiments.py --experiment E6 --dataset REDD

  # Run E10 Purity Boundary
  python run_experiments.py --experiment E10 --dataset REDD --dom-ks 0.5 0.6 0.7 0.8 0.9

  # Quick pilot validation
  python run_experiments.py --pilot

Experiments:
  E1  - Correspondence validity (MIX)
  E2  - Reproducibility (seed stability)
  E4  - Granularity validity (L0/L1/L2)
  E6  - Negative controls (NC-Label, NC-Power)
  E9  - Distributional shift analysis
  E10 - Purity boundary curve (DOM-k)
        """
    )

    # Basic parameters
    parser.add_argument("--experiment", "-e", type=str,
                       choices=["E1", "E2", "E4", "E6", "E9", "E10"],
                       help="Experiment type")
    parser.add_argument("--dataset", "-d", type=str, default="REDD",
                       choices=["REDD", "REFIT"],
                       help="Dataset")
    parser.add_argument("--output", "-o", type=str, default="outputs",
                       help="Output directory")

    # Pilot mode
    parser.add_argument("--pilot", action="store_true",
                       help="Run quick pilot validation")

    # Experiment-specific parameters
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                       help="Random seeds for E2")
    parser.add_argument("--nc-types", nargs="+", type=str,
                       default=["label_permutation", "power_matched"],
                       help="NC types for E6")
    parser.add_argument("--dom-ks", nargs="+", type=float,
                       default=[0.5, 0.6, 0.7, 0.8, 0.9],
                       help="DOM-k thresholds for E10")
    parser.add_argument("--granularities", nargs="+", type=str,
                       default=["L1", "L2", "L1+L2"],
                       help="Granularity levels for E4")

    # Configuration overrides
    parser.add_argument("--epochs", type=int, default=None,
                       help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Override batch size")
    parser.add_argument("--n-folds", type=int, default=None,
                       help="Override number of CV folds")
    parser.add_argument("--fixed-split", type=str, default=None,
                       choices=["paper"],
                       help="Use fixed split: 'paper' = H1-2 train, H3-6 test")

    # Validation settings
    parser.add_argument("--no-validate", action="store_true",
                       help="Skip data validation")
    parser.add_argument("--min-coverage", type=int, default=200,
                       help="Minimum coverage threshold")

    args = parser.parse_args()

    # Pilot mode
    if args.pilot:
        return run_pilot()

    # Check required parameters
    if not args.experiment:
        parser.error("--experiment is required (or use --pilot)")

    # Load configuration
    config = get_default_config()

    # Apply overrides
    if args.epochs:
        config.training.epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.n_folds:
        config.cv.n_folds = args.n_folds

    # Create orchestrator configuration
    orch_config = OrchestratorConfig(
        output_dir=args.output,
        validate_data=not args.no_validate,
        min_coverage=args.min_coverage,
    )

    # Create orchestrator
    orchestrator = ExperimentOrchestrator(config, orch_config)

    # Prepare experiment-specific parameters
    kwargs = {}

    # Common parameters
    if args.fixed_split:
        kwargs['fixed_split'] = args.fixed_split

    if args.experiment == "E2":
        kwargs['seeds'] = args.seeds
    elif args.experiment == "E4":
        kwargs['granularities'] = args.granularities
    elif args.experiment == "E6":
        kwargs['nc_types'] = args.nc_types
    elif args.experiment == "E10":
        kwargs['dom_ks'] = args.dom_ks

    # Run experiment
    logger.info("="*60)
    logger.info(f"RUNNING EXPERIMENT: {args.experiment}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Output: {args.output}")
    logger.info("="*60)

    result = orchestrator.run(
        experiment=args.experiment,
        dataset=args.dataset,
        **kwargs
    )

    # Print result summary
    logger.info("\n" + "="*60)
    logger.info("FINAL SUMMARY")
    logger.info("="*60)
    logger.info(f"Experiment: {result.experiment_type.value}")
    logger.info(f"Dataset: {result.dataset}")
    logger.info(f"Run ID: {result.run_id}")
    logger.info(f"Validation: {'PASSED' if result.validation_passed else 'FAILED'}")

    if result.aggregated:
        logger.info("\nAggregated Results:")
        for key, value in result.aggregated.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")

    if result.validation_issues:
        logger.warning(f"\nIssues: {result.validation_issues}")

    logger.info(f"\nResults saved to: {args.output}/runs/{result.run_id}/")

    return result


if __name__ == "__main__":
    main()
