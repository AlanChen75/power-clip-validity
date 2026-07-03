"""
eval/__init__.py - Evaluation module exports
"""

from .metrics import (
    EvalResults,
    compute_multilabel_metrics,
    top_k_predictions,
    top_y_predictions,
    evaluate_fold,
    aggregate_fold_results,
)

from .negative_controls import (
    NCResults,
    nc_label_permutation,
    nc_power_matched_decoy,
    evaluate_negative_control,
    compute_distribution_shift,
)

__all__ = [
    'EvalResults',
    'compute_multilabel_metrics',
    'top_k_predictions',
    'top_y_predictions',
    'evaluate_fold',
    'aggregate_fold_results',
    'NCResults',
    'nc_label_permutation',
    'nc_power_matched_decoy',
    'evaluate_negative_control',
    'compute_distribution_shift',
]
