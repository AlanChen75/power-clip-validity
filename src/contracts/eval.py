"""
contracts/eval.py - Evaluation Contracts
Power-CLIP / CSS Measurement Paper

Defines:
- Evaluation-result contracts
- Negative-control result contracts
- Experiment-result contracts
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum


class ExperimentType(Enum):
    """Experiment-type enum."""
    E1_CORRESPONDENCE = "E1"        # Correspondence validity (MIX)
    E2_REPRODUCIBILITY = "E2"       # Seed stability
    E2B_PROMPT_ROBUSTNESS = "E2b"   # Prompt template robustness
    E4_GRANULARITY = "E4"           # L0/L1/L2/L3 granularity
    E6_NEGATIVE_CONTROLS = "E6"     # NC-Label, NC-Power
    E9_DISTRIBUTIONAL = "E9"        # Shift → performance drop
    E10_PURITY_BOUNDARY = "E10"     # DOM-k curve
    E12_INTERVENTION = "E12"        # Synthetic intervention (optional)


class NCType(Enum):
    """Negative-control type."""
    LABEL_PERMUTATION = "nc_label_permutation"
    POWER_MATCHED = "nc_power_matched"


@dataclass
class EvalMetrics:
    """
    Evaluation-metric contract.

    Invariants:
    - All metrics in [0, 1]
    - micro_f1, macro_f1, and jaccard are primary metrics
    """
    # Primary metrics (reported in the main text)
    micro_f1: float                 # Multi-label set F1
    jaccard: float                  # Set similarity

    # Secondary metrics (reported in the appendix)
    macro_f1: float = 0.0           # Attribute-averaged F1
    precision: float = 0.0
    recall: float = 0.0

    # Per-attribute breakdown
    per_attribute: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Prediction strategy
    prediction_strategy: str = "top_k"  # "top_k" or "top_y"
    k_value: int = 8

    def __post_init__(self):
        # Range check
        for name, value in [
            ('micro_f1', self.micro_f1),
            ('macro_f1', self.macro_f1),
            ('jaccard', self.jaccard),
            ('precision', self.precision),
            ('recall', self.recall),
        ]:
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

    def to_dict(self) -> dict:
        return {
            'micro_f1': self.micro_f1,
            'macro_f1': self.macro_f1,
            'jaccard': self.jaccard,
            'precision': self.precision,
            'recall': self.recall,
            'prediction_strategy': self.prediction_strategy,
            'k_value': self.k_value,
            'per_attribute': self.per_attribute,
        }


@dataclass
class NCResult:
    """
    Negative-control result contract.

    Implements experiment E6:
    - Pass: Δ >= 0.15 AND relative_drop >= 25%
    - Borderline: 0.08 <= Δ < 0.15
    - Fail: Δ < 0.08
    """
    nc_type: NCType
    correct_micro_f1: float
    correct_jaccard: float
    nc_micro_f1: float
    nc_jaccard: float

    # Computed values
    delta_f1: float = 0.0
    delta_jaccard: float = 0.0
    relative_drop_f1: float = 0.0
    relative_drop_jaccard: float = 0.0

    # Threshold decision
    pass_threshold: bool = False
    status: str = "unknown"         # "pass", "borderline", "fail"

    # Statistical significance (optional)
    p_value: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None

    # Power-matched specific statistics
    match_stats: Optional[Dict[str, float]] = None

    def __post_init__(self):
        # Compute delta
        self.delta_f1 = self.correct_micro_f1 - self.nc_micro_f1
        self.delta_jaccard = self.correct_jaccard - self.nc_jaccard

        # Compute relative drop
        if self.correct_micro_f1 > 0:
            self.relative_drop_f1 = self.delta_f1 / self.correct_micro_f1
        if self.correct_jaccard > 0:
            self.relative_drop_jaccard = self.delta_jaccard / self.correct_jaccard

        # Determine status from the E6 negative-control thresholds
        if self.delta_f1 >= 0.15 and self.relative_drop_f1 >= 0.25:
            self.pass_threshold = True
            self.status = "pass"
        elif self.delta_f1 >= 0.08:
            self.pass_threshold = False
            self.status = "borderline"
        else:
            self.pass_threshold = False
            self.status = "fail"

    def to_dict(self) -> dict:
        return {
            'nc_type': self.nc_type.value,
            'correct_micro_f1': self.correct_micro_f1,
            'correct_jaccard': self.correct_jaccard,
            'nc_micro_f1': self.nc_micro_f1,
            'nc_jaccard': self.nc_jaccard,
            'delta_f1': self.delta_f1,
            'delta_jaccard': self.delta_jaccard,
            'relative_drop_f1': self.relative_drop_f1,
            'relative_drop_jaccard': self.relative_drop_jaccard,
            'pass_threshold': self.pass_threshold,
            'status': self.status,
            'p_value': self.p_value,
            'match_stats': self.match_stats,
        }


@dataclass
class ShiftMetrics:
    """
    Distribution-shift metric contract (E9).
    """
    ks_statistic: float             # KS test statistic
    ks_pvalue: float
    mean_shift: float               # |train_mean - test_mean|
    std_ratio: float                # test_std / train_std

    # Association with performance
    performance_drop: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            'ks_statistic': self.ks_statistic,
            'ks_pvalue': self.ks_pvalue,
            'mean_shift': self.mean_shift,
            'std_ratio': self.std_ratio,
            'performance_drop': self.performance_drop,
        }


@dataclass
class FoldResult:
    """Single-fold result contract."""
    fold_id: int
    seed: int

    # Data statistics
    n_train: int
    n_test: int

    # Training information
    train_losses: List[float] = field(default_factory=list)
    final_loss: float = 0.0

    # Evaluation results
    metrics_top_k: Optional[EvalMetrics] = None
    metrics_top_y: Optional[EvalMetrics] = None

    # Negative controls (E6)
    nc_results: Dict[str, NCResult] = field(default_factory=dict)

    # Shift analysis (E9)
    shift_metrics: Optional[ShiftMetrics] = None

    def to_dict(self) -> dict:
        return {
            'fold_id': self.fold_id,
            'seed': self.seed,
            'n_train': self.n_train,
            'n_test': self.n_test,
            'final_loss': self.final_loss,
            'train_losses': self.train_losses,
            'metrics_top_k': self.metrics_top_k.to_dict() if self.metrics_top_k else None,
            'metrics_top_y': self.metrics_top_y.to_dict() if self.metrics_top_y else None,
            'nc_results': {k: v.to_dict() for k, v in self.nc_results.items()},
            'shift_metrics': self.shift_metrics.to_dict() if self.shift_metrics else None,
        }


@dataclass
class ExperimentResult:
    """
    Experiment-result contract (top level).

    Captures:
    - Data declaration
    - Architecture summary
    - Risks and open issues
    """
    # Experiment identifier
    experiment_type: ExperimentType
    dataset: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    run_id: str = ""

    # Data provenance declaration
    data_declaration: Dict[str, Any] = field(default_factory=lambda: {
        'uses_real_data': True,
        'data_source': 'REDD/REFIT public datasets',
        'synthetic_data': False,
    })

    # Configuration snapshot
    config_snapshot: Dict[str, Any] = field(default_factory=dict)

    # Per-fold results
    fold_results: List[FoldResult] = field(default_factory=list)

    # Aggregated results
    aggregated: Dict[str, float] = field(default_factory=dict)

    # Experiment-specific results
    # E2: seed variability
    seed_variability: Optional[Dict[str, float]] = None
    # E4: granularity results
    granularity_results: Optional[Dict[str, Dict]] = None
    # E6: NC summary
    nc_summary: Optional[Dict[str, Any]] = None
    # E10: DOM-k curve
    dom_k_curve: Optional[Dict[float, Dict]] = None

    # Validation status
    validation_passed: bool = True
    validation_issues: List[str] = field(default_factory=list)

    # Environment information
    environment: Dict[str, str] = field(default_factory=dict)

    def compute_aggregated(self):
        """Compute aggregated metrics across folds."""
        if not self.fold_results:
            return

        # Collect top_k micro_f1 and jaccard
        f1_scores = []
        jaccard_scores = []

        for fold in self.fold_results:
            if fold.metrics_top_k:
                f1_scores.append(fold.metrics_top_k.micro_f1)
                jaccard_scores.append(fold.metrics_top_k.jaccard)

        if f1_scores:
            import numpy as np
            self.aggregated = {
                'micro_f1_mean': float(np.mean(f1_scores)),
                'micro_f1_std': float(np.std(f1_scores)),
                'jaccard_mean': float(np.mean(jaccard_scores)),
                'jaccard_std': float(np.std(jaccard_scores)),
                'n_folds': len(f1_scores),
            }

    def to_dict(self) -> dict:
        return {
            'experiment_type': self.experiment_type.value,
            'dataset': self.dataset,
            'timestamp': self.timestamp,
            'run_id': self.run_id,
            'data_declaration': self.data_declaration,
            'config_snapshot': self.config_snapshot,
            'fold_results': [f.to_dict() for f in self.fold_results],
            'aggregated': self.aggregated,
            'seed_variability': self.seed_variability,
            'granularity_results': self.granularity_results,
            'nc_summary': self.nc_summary,
            'dom_k_curve': self.dom_k_curve,
            'validation_passed': self.validation_passed,
            'validation_issues': self.validation_issues,
            'environment': self.environment,
        }
