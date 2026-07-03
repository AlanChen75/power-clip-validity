"""
contracts/data.py - Data Contracts
Power-CLIP / CSS Measurement Paper

Defines:
- Input/output contracts: fields, types, units, ranges, nullability, defaults
- Invariants: rules that must always hold
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set, Optional, Tuple
from datetime import datetime
import numpy as np


@dataclass
class WindowSample:
    """
    Window-sample contract.

    Invariants:
    - power.shape[0] == window_size (default 60 for 10-min @ 10s grid)
    - len(attribute_set) >= 1 for MIX windows
    - all on_fractions values in [0, 1]
    - timestamp_end > timestamp_start
    """
    # Unique identifier
    window_id: str                          # "{dataset}_{house}_{start_ts}"

    # Power data
    power: np.ndarray                       # shape: (window_size,), dtype: float32

    # Devices and attributes
    active_devices: List[str]               # Active device list
    attribute_set: Set[str]                 # Multi-label attribute set (Y_w)
    on_fractions: Dict[str, float]          # device → on_fraction in [0,1]

    # Metadata
    house_id: int
    dataset: str = "REDD"
    timestamp_start: Optional[datetime] = None
    timestamp_end: Optional[datetime] = None

    # DOM-k related
    dominant_device: Optional[str] = None   # Dominant device (if any)
    dominance_score: float = 0.0            # max(on_fractions)

    def __post_init__(self):
        """Validate invariants."""
        # Type check
        if not isinstance(self.power, np.ndarray):
            raise TypeError(f"power must be np.ndarray, got {type(self.power)}")

        # Dimension check (allow flexible window size)
        if self.power.ndim != 1:
            raise ValueError(f"power must be 1D, got shape {self.power.shape}")

        # Attribute-set check (MIX windows need at least one attribute)
        if len(self.active_devices) > 0 and len(self.attribute_set) == 0:
            raise ValueError("attribute_set cannot be empty when devices are active")

        # on_fractions range check
        for device, frac in self.on_fractions.items():
            if not 0.0 <= frac <= 1.0:
                raise ValueError(f"on_fraction for {device} must be [0,1], got {frac}")

        # Compute dominant device
        if self.on_fractions:
            max_device = max(self.on_fractions, key=self.on_fractions.get)
            self.dominant_device = max_device
            self.dominance_score = self.on_fractions[max_device]

    @property
    def window_size(self) -> int:
        return len(self.power)

    @property
    def n_active_devices(self) -> int:
        return len(self.active_devices)

    @property
    def n_attributes(self) -> int:
        return len(self.attribute_set)

    @property
    def is_pure(self) -> bool:
        """PURE: only one active device."""
        return self.n_active_devices == 1

    def is_dominant(self, k: float) -> bool:
        """DOM-k: dominant-device on_fraction >= k."""
        return self.dominance_score >= k

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        return {
            'window_id': self.window_id,
            'house_id': self.house_id,
            'dataset': self.dataset,
            'active_devices': self.active_devices,
            'attribute_set': list(self.attribute_set),
            'on_fractions': self.on_fractions,
            'n_attributes': self.n_attributes,
            'is_pure': self.is_pure,
            'dominance_score': self.dominance_score,
            'dominant_device': self.dominant_device,
        }


@dataclass
class DatasetStats:
    """
    Dataset-statistics contract (data-flow checkpoint).

    Used for the quality report after data loading.
    """
    dataset: str
    n_houses: int
    n_windows_total: int
    n_windows_mix: int                      # |A(w)| >= 1
    n_windows_pure: int                     # |A(w)| == 1
    n_windows_dropped: int = 0              # Dropped because of gaps or similar issues
    dropped_ratio: float = 0.0

    # Coverage statistics
    device_coverage: Dict[str, int] = field(default_factory=dict)  # device → n_windows
    attribute_frequency: Dict[str, float] = field(default_factory=dict)  # attr → pos_rate

    # |Y_w| distribution
    yw_size_mean: float = 0.0
    yw_size_std: float = 0.0
    yw_size_min: int = 0
    yw_size_max: int = 0

    # Gap statistics (REFIT)
    gap_histogram: Dict[str, int] = field(default_factory=dict)  # gap_duration → count

    # DOM-k distribution
    dom_k_distribution: Dict[float, int] = field(default_factory=dict)  # k → n_windows passing

    def validate_coverage(self, min_coverage: int = 200) -> List[str]:
        """
        Validate the coverage threshold.

        Returns:
            List of issues (empty if all pass)
        """
        issues = []
        for device, count in self.device_coverage.items():
            if count < min_coverage:
                issues.append(f"{device}: {count} < {min_coverage} (insufficient coverage)")
        return issues

    def to_dict(self) -> dict:
        return {
            'dataset': self.dataset,
            'n_houses': self.n_houses,
            'n_windows_total': self.n_windows_total,
            'n_windows_mix': self.n_windows_mix,
            'n_windows_pure': self.n_windows_pure,
            'n_windows_dropped': self.n_windows_dropped,
            'dropped_ratio': self.dropped_ratio,
            'device_coverage': self.device_coverage,
            'attribute_frequency': self.attribute_frequency,
            'yw_size_mean': self.yw_size_mean,
            'yw_size_std': self.yw_size_std,
            'yw_size_min': self.yw_size_min,
            'yw_size_max': self.yw_size_max,
            'dom_k_distribution': {str(k): v for k, v in self.dom_k_distribution.items()},
        }


@dataclass
class CVSplit:
    """
    Cross-validation split contract.
    """
    fold_id: int
    train_houses: List[int]
    test_houses: List[int]
    seed: int

    # Window statistics (filled after splitting)
    n_train_windows: int = 0
    n_test_windows: int = 0

    # Training-set statistics
    train_stats: Optional[DatasetStats] = None
    test_stats: Optional[DatasetStats] = None

    def __post_init__(self):
        # Ensure train/test houses do not overlap
        overlap = set(self.train_houses) & set(self.test_houses)
        if overlap:
            raise ValueError(f"Train/test houses overlap: {overlap}")

    def to_dict(self) -> dict:
        return {
            'fold_id': self.fold_id,
            'train_houses': self.train_houses,
            'test_houses': self.test_houses,
            'seed': self.seed,
            'n_train_windows': self.n_train_windows,
            'n_test_windows': self.n_test_windows,
        }
