"""
contracts/ - Data Contracts and Validation
Power-CLIP / CSS Measurement Paper

Defines:
- Explicit contracts for data structures
- Verifiable invariants
- Type and range checks for I/O
"""

from .data import WindowSample, DatasetStats, CVSplit
from .eval import EvalMetrics, NCResult, ShiftMetrics, ExperimentResult
from .validation import validate_windows, validate_coverage, ValidationError

__all__ = [
    'WindowSample',
    'DatasetStats',
    'CVSplit',
    'EvalMetrics',
    'NCResult',
    'ShiftMetrics',
    'ExperimentResult',
    'validate_windows',
    'validate_coverage',
    'ValidationError',
]
