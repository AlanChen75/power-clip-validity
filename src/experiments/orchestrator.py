"""
experiments/orchestrator.py - Experiment Orchestrator
Power-CLIP / CSS Measurement Paper

Provides:
- Layered system architecture
- Data-flow checkpoints
- Failure modes and resilience
- Standard output format
"""

import os
import sys
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import traceback

import numpy as np
import torch

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ExperimentConfig, get_default_config, ALL_ATTRIBUTES, DEVICE_ATTRIBUTES
from contracts.eval import ExperimentType, ExperimentResult, FoldResult, EvalMetrics, NCResult, NCType
from contracts.data import WindowSample, DatasetStats, CVSplit
from contracts.validation import (
    validate_windows, validate_coverage, compute_dataset_stats,
    validate_embeddings, ValidationError
)

logger = logging.getLogger(__name__)


@dataclass
class OrchestratorConfig:
    """Orchestrator configuration."""
    # Output settings
    output_dir: str = "outputs"
    save_checkpoints: bool = True
    save_intermediate: bool = True

    # Validation settings
    validate_data: bool = True
    validate_embeddings: bool = True
    min_coverage: int = 200

    # Failure handling
    fail_fast: bool = False             # Stop immediately on errors
    retry_on_oom: bool = True           # Halve batch_size automatically on OOM
    max_retries: int = 2


class ExperimentOrchestrator:
    """
    Experiment orchestrator.

    Responsibilities:
    1. Dispatch logic by experiment type (E1-E12)
    2. Manage data flow and checkpoints
    3. Handle errors and recovery
    4. Aggregate and report results
    """

    def __init__(
        self,
        config: ExperimentConfig,
        orchestrator_config: OrchestratorConfig = None,
    ):
        self.config = config
        self.orch_config = orchestrator_config or OrchestratorConfig()

        # Set output directory
        self.output_dir = Path(self.orch_config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set up logging
        self._setup_logging()

        # Environment information
        self.environment = self._collect_environment_info()

        # Runtime state
        self.current_experiment: Optional[ExperimentType] = None
        self.current_dataset: Optional[str] = None

        logger.info("ExperimentOrchestrator initialized")
        logger.info(f"Output directory: {self.output_dir}")

    def _setup_logging(self):
        """Set up structured logging."""
        log_dir = self.output_dir / "logs"
        log_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"experiment_{timestamp}.log"

        # File handler
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))

        # Add to root logger
        logging.getLogger().addHandler(fh)
        logging.getLogger().setLevel(logging.INFO)

    def _collect_environment_info(self) -> Dict[str, str]:
        """Collect environment information."""
        env = {
            'timestamp': datetime.now().isoformat(),
            'python_version': sys.version,
            'pytorch_version': torch.__version__,
            'cuda_available': str(torch.cuda.is_available()),
        }

        if torch.cuda.is_available():
            env['cuda_version'] = torch.version.cuda
            env['gpu_name'] = torch.cuda.get_device_name(0)
            env['gpu_memory_gb'] = f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}"

        return env

    def run(
        self,
        experiment: str,
        dataset: str = "REDD",
        **kwargs
    ) -> ExperimentResult:
        """
        Run the specified experiment.

        Args:
            experiment: Experiment type (E1, E2, E4, E6, E9, E10)
            dataset: Dataset (REDD, REFIT)
            **kwargs: Experiment-specific parameters

        Returns:
            ExperimentResult
        """
        # Parse experiment type
        exp_type = self._parse_experiment_type(experiment)
        self.current_experiment = exp_type
        self.current_dataset = dataset

        logger.info(f"="*60)
        logger.info(f"Starting experiment: {exp_type.value}")
        logger.info(f"Dataset: {dataset}")
        logger.info(f"="*60)

        # Generate run_id
        run_id = f"{exp_type.value}_{dataset}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        # Create result container
        result = ExperimentResult(
            experiment_type=exp_type,
            dataset=dataset,
            run_id=run_id,
            config_snapshot=self._snapshot_config(),
            environment=self.environment,
        )

        try:
            # Dispatch by experiment type
            if exp_type == ExperimentType.E1_CORRESPONDENCE:
                result = self._run_e1(result, dataset, **kwargs)

            elif exp_type == ExperimentType.E2_REPRODUCIBILITY:
                result = self._run_e2(result, dataset, **kwargs)

            elif exp_type == ExperimentType.E4_GRANULARITY:
                result = self._run_e4(result, dataset, **kwargs)

            elif exp_type == ExperimentType.E6_NEGATIVE_CONTROLS:
                result = self._run_e6(result, dataset, **kwargs)

            elif exp_type == ExperimentType.E9_DISTRIBUTIONAL:
                result = self._run_e9(result, dataset, **kwargs)

            elif exp_type == ExperimentType.E10_PURITY_BOUNDARY:
                result = self._run_e10(result, dataset, **kwargs)

            else:
                raise ValueError(f"Experiment {exp_type.value} not implemented")

            # Compute aggregated results
            result.compute_aggregated()

            # Validate results
            self._validate_result(result)

        except Exception as e:
            logger.error(f"Experiment failed: {e}")
            logger.error(traceback.format_exc())
            result.validation_passed = False
            result.validation_issues.append(f"Experiment failed: {str(e)}")

            if self.orch_config.fail_fast:
                raise

        finally:
            # Save results
            self._save_result(result)

        return result

    def _parse_experiment_type(self, experiment: str) -> ExperimentType:
        """Parse experiment type."""
        mapping = {
            'E1': ExperimentType.E1_CORRESPONDENCE,
            'E2': ExperimentType.E2_REPRODUCIBILITY,
            'E2b': ExperimentType.E2B_PROMPT_ROBUSTNESS,
            'E4': ExperimentType.E4_GRANULARITY,
            'E6': ExperimentType.E6_NEGATIVE_CONTROLS,
            'E9': ExperimentType.E9_DISTRIBUTIONAL,
            'E10': ExperimentType.E10_PURITY_BOUNDARY,
            'E12': ExperimentType.E12_INTERVENTION,
        }

        if experiment not in mapping:
            raise ValueError(f"Unknown experiment: {experiment}. Valid: {list(mapping.keys())}")

        return mapping[experiment]

    def _snapshot_config(self) -> Dict[str, Any]:
        """Configuration snapshot."""
        return {
            'data': {
                'grid_sec': self.config.data.grid_sec,
                'window_sec': self.config.data.window_sec,
                'step_sec': self.config.data.step_sec,
                'tau_on': self.config.data.tau_on,
                'devices': self.config.data.devices,
            },
            'model': {
                'text_encoder': self.config.model.text_encoder_name,
                'signal_encoder': self.config.model.signal_encoder_name,
                'projection_dim': self.config.model.projection_dim,
            },
            'training': {
                'epochs': self.config.training.epochs,
                'batch_size': self.config.training.batch_size,
                'lr': self.config.training.lr,
                'temperature': self.config.training.temperature,
            },
            'cv': {
                'n_folds': self.config.cv.n_folds,
                'split_seed': self.config.cv.split_seed,
                'model_seeds': self.config.cv.model_seeds,
            },
            'eval': {
                'k_fixed': self.config.eval.k_fixed,
            },
        }

    # =========================================================================
    # E1: Correspondence Validity
    # =========================================================================
    def _run_e1(
        self,
        result: ExperimentResult,
        dataset: str,
        **kwargs
    ) -> ExperimentResult:
        """
        E1: Correspondence validity (MIX)

        Main experiment: validate window-attribute correspondence.
        """
        from .e1_correspondence import run_e1_correspondence

        logger.info("Running E1: Correspondence Validity")

        result = run_e1_correspondence(
            config=self.config,
            dataset=dataset,
            result=result,
            output_dir=self.output_dir,
            validate_data=self.orch_config.validate_data,
            min_coverage=self.orch_config.min_coverage,
            fixed_split=kwargs.get('fixed_split'),
        )

        return result

    # =========================================================================
    # E2: Reproducibility
    # =========================================================================
    def _run_e2(
        self,
        result: ExperimentResult,
        dataset: str,
        seeds: List[int] = None,
        **kwargs
    ) -> ExperimentResult:
        """
        E2: Reproducibility (seed stability)

        Run multiple seeds to quantify stochastic effects.
        """
        from .e2_reproducibility import run_e2_reproducibility

        if seeds is None:
            seeds = self.config.cv.model_seeds

        logger.info(f"Running E2: Reproducibility with seeds {seeds}")

        result = run_e2_reproducibility(
            config=self.config,
            dataset=dataset,
            seeds=seeds,
            result=result,
            output_dir=self.output_dir,
            fixed_split=kwargs.get('fixed_split'),
        )

        return result

    # =========================================================================
    # E4: Granularity
    # =========================================================================
    def _run_e4(
        self,
        result: ExperimentResult,
        dataset: str,
        granularities: List[str] = None,
        **kwargs
    ) -> ExperimentResult:
        """
        E4: Granularity validity (L0/L1/L2/L3)

        Compare different semantic granularities.
        """
        from .e4_granularity import run_e4_granularity

        if granularities is None:
            granularities = ['L1', 'L2', 'L1+L2']  # L0 optional

        logger.info(f"Running E4: Granularity with levels {granularities}")

        result = run_e4_granularity(
            config=self.config,
            dataset=dataset,
            granularities=granularities,
            result=result,
            output_dir=self.output_dir,
        )

        return result

    # =========================================================================
    # E6: Negative Controls
    # =========================================================================
    def _run_e6(
        self,
        result: ExperimentResult,
        dataset: str,
        nc_types: List[str] = None,
        **kwargs
    ) -> ExperimentResult:
        """
        E6: Negative Controls

        - NC-Label Permutation
        - NC-Power Matched Decoy
        """
        from .e6_negative_controls import run_e6_negative_controls

        if nc_types is None:
            nc_types = ['label_permutation', 'power_matched']

        logger.info(f"Running E6: Negative Controls with types {nc_types}")

        result = run_e6_negative_controls(
            config=self.config,
            dataset=dataset,
            nc_types=nc_types,
            result=result,
            output_dir=self.output_dir,
            fixed_split=kwargs.get('fixed_split'),
        )

        return result

    # =========================================================================
    # E9: Distributional Shift
    # =========================================================================
    def _run_e9(
        self,
        result: ExperimentResult,
        dataset: str,
        **kwargs
    ) -> ExperimentResult:
        """
        E9: Distributional validity (shift → drop)
        """
        from .e9_shift import run_e9_shift_analysis

        logger.info("Running E9: Distributional Shift Analysis")

        result = run_e9_shift_analysis(
            config=self.config,
            dataset=dataset,
            result=result,
            output_dir=self.output_dir,
            fixed_split=kwargs.get('fixed_split'),
        )

        return result

    # =========================================================================
    # E10: Purity Boundary
    # =========================================================================
    def _run_e10(
        self,
        result: ExperimentResult,
        dataset: str,
        dom_ks: List[float] = None,
        **kwargs
    ) -> ExperimentResult:
        """
        E10: Purity boundary curve (DOM-k)
        """
        from .e10_purity import run_e10_purity_boundary

        if dom_ks is None:
            dom_ks = self.config.data.dominance_ks

        logger.info(f"Running E10: Purity Boundary with k={dom_ks}")

        result = run_e10_purity_boundary(
            config=self.config,
            dataset=dataset,
            dom_ks=dom_ks,
            result=result,
            output_dir=self.output_dir,
            fixed_split=kwargs.get('fixed_split'),
        )

        return result

    # =========================================================================
    # Validation & Saving
    # =========================================================================
    def _validate_result(self, result: ExperimentResult):
        """Validate experiment results."""
        issues = []

        # Check whether fold results exist
        if not result.fold_results:
            issues.append("No fold results")

        # Check aggregated results
        if not result.aggregated:
            issues.append("No aggregated results")

        # Check metric ranges
        for key, value in result.aggregated.items():
            if 'f1' in key or 'jaccard' in key:
                if isinstance(value, float) and not 0.0 <= value <= 1.0:
                    issues.append(f"{key}={value} out of range [0,1]")

        if issues:
            result.validation_passed = False
            result.validation_issues.extend(issues)
            logger.warning(f"Validation issues: {issues}")
        else:
            result.validation_passed = True
            logger.info("Result validation passed")

    def _save_result(self, result: ExperimentResult):
        """Save experiment results."""
        # Create run directory
        run_dir = self.output_dir / "runs" / result.run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save JSON results
        result_file = run_dir / "result.json"
        with open(result_file, 'w') as f:
            json.dump(result.to_dict(), f, indent=2, default=str)

        logger.info(f"Result saved to {result_file}")

        # Save configuration
        config_file = run_dir / "config.json"
        with open(config_file, 'w') as f:
            json.dump(result.config_snapshot, f, indent=2)

        # Print summary
        self._print_summary(result)

    def _print_summary(self, result: ExperimentResult):
        """Print result summary."""
        logger.info("="*60)
        logger.info("EXPERIMENT SUMMARY")
        logger.info("="*60)
        logger.info(f"Experiment: {result.experiment_type.value}")
        logger.info(f"Dataset: {result.dataset}")
        logger.info(f"Run ID: {result.run_id}")
        logger.info(f"Validation: {'PASSED' if result.validation_passed else 'FAILED'}")

        if result.aggregated:
            logger.info("Aggregated Results:")
            for key, value in result.aggregated.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.4f}")
                else:
                    logger.info(f"  {key}: {value}")

        if result.validation_issues:
            logger.warning(f"Issues: {result.validation_issues}")

        logger.info("="*60)
