"""
experiments/ - Experiment Orchestration
Power-CLIP / CSS Measurement Paper

Provides:
- Explicit I/O contracts for experiments
- Data-flow checkpoints
- Failure-mode handling
"""

from .orchestrator import ExperimentOrchestrator
from .e1_correspondence import run_e1_correspondence
from .e2_reproducibility import run_e2_reproducibility
from .e4_granularity import run_e4_granularity
from .e6_negative_controls import run_e6_negative_controls
from .e9_shift import run_e9_shift_analysis
from .e10_purity import run_e10_purity_boundary

__all__ = [
    'ExperimentOrchestrator',
    'run_e1_correspondence',
    'run_e2_reproducibility',
    'run_e4_granularity',
    'run_e6_negative_controls',
    'run_e9_shift_analysis',
    'run_e10_purity_boundary',
]
