"""
config.py - Experiment Configuration
Power-CLIP / CSS Measurement Paper
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from pathlib import Path
import yaml


@dataclass
class DataConfig:
    """Data configuration"""
    # Sampling
    grid_sec: int = 10  # Resample to 10s grid (0.1 Hz)
    window_sec: int = 600  # 10 minutes
    step_sec: int = 60  # 1 minute step
    
    # Window parameters (derived)
    @property
    def window_size(self) -> int:
        return self.window_sec // self.grid_sec  # 60 samples
    
    @property
    def step_size(self) -> int:
        return self.step_sec // self.grid_sec  # 6 samples
    
    # Activity detection
    tau_on: float = 0.1  # 10% of window must be "on"
    
    # REFIT gap handling
    max_gap_sec: int = 60  # Drop windows with gaps > 60s
    
    # Dominance thresholds for E10
    dominance_ks: List[float] = field(default_factory=lambda: [0.5, 0.6, 0.7, 0.8, 0.9])
    
    # Device set (cross-dataset overlap)
    devices: List[str] = field(default_factory=lambda: [
        'fridge', 'microwave', 'dish_washer', 'washer_dryer'
    ])


@dataclass
class ModelConfig:
    """Model configuration"""
    # Text encoder (frozen)
    text_encoder_name: str = "ViT-B-32"
    text_encoder_pretrained: str = "openai"
    text_embedding_dim: int = 512
    
    # Signal encoder
    signal_encoder_name: str = "HTF-CNN"
    time_branch_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    freq_branch_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    fft_size: int = 64
    dropout: float = 0.1
    
    # Projection
    projection_dim: int = 512


@dataclass  
class TrainingConfig:
    """Training configuration"""
    # Optimizer
    optimizer: str = "AdamW"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    
    # Training
    epochs: int = 100
    batch_size: int = 256
    gradient_clip: float = 1.0
    
    # Loss
    temperature: float = 0.07
    
    # Checkpoint
    checkpoint_selection: str = "last"  # Use the final checkpoint, not validation-selected checkpoint


@dataclass
class EvalConfig:
    """Evaluation configuration"""
    # Multi-label prediction
    k_fixed: int = 8  # Default top-k prediction size
    
    # Metrics
    primary_metrics: List[str] = field(default_factory=lambda: ['micro_f1', 'jaccard'])
    
    # Eval stride (non-overlapping for statistical independence)
    use_non_overlapping_eval: bool = True


@dataclass
class CVConfig:
    """Cross-validation configuration"""
    n_folds: int = 5
    split_seed: int = 0  # Fixed
    model_seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    coverage_min_per_device: int = 200


@dataclass
class ExperimentConfig:
    """Main experiment configuration"""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    
    # Paths (to be set based on environment)
    redd_path: str = ""
    refit_path: str = ""
    output_dir: str = ""
    
    # Reproducibility
    deterministic: bool = True
    
    @classmethod
    def from_yaml(cls, path: str) -> 'ExperimentConfig':
        """Load config from YAML file"""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)
    
    def to_yaml(self, path: str):
        """Save config to YAML file"""
        import dataclasses
        with open(path, 'w') as f:
            yaml.dump(dataclasses.asdict(self), f, default_flow_style=False)


def get_default_config(dataset: str = "REDD") -> ExperimentConfig:
    """Get default configuration for a dataset"""
    config = ExperimentConfig()
    
    # Set paths based on environment
    home = os.path.expanduser("~")
    config.redd_path = os.path.join(home, "data/REDD")
    config.refit_path = os.path.join(home, "data/REFIT")
    config.output_dir = "outputs"
    
    return config


# Attribute taxonomy (from attribute_taxonomy_full.yml)
DEVICE_ATTRIBUTES = {
    'fridge': {
        'L1': ['func:cooling', 'mode:compressor', 'energy:low'],
        'L2': ['pattern:cyclic', 'pattern:steady_base'],
    },
    'microwave': {
        'L1': ['func:heating', 'mode:resistive', 'energy:high_peak'],
        'L2': ['pattern:impulsive', 'pattern:short_burst'],
    },
    'dish_washer': {
        'L1': ['func:washing', 'mode:motor', 'mode:pump', 'energy:mid'],
        'L2': ['pattern:multi_stage', 'pattern:intermittent', 'pattern:long_cycle'],
    },
    'washer_dryer': {
        'L1': ['func:washing', 'func:drying', 'mode:motor', 'energy:mid'],
        'L2': ['pattern:multi_stage', 'pattern:intermittent', 'pattern:long_cycle'],
    },
}

# All unique attributes
ALL_ATTRIBUTES = sorted(set(
    attr 
    for device_attrs in DEVICE_ATTRIBUTES.values() 
    for level_attrs in device_attrs.values()
    for attr in level_attrs
))

# Prompt templates
PROMPT_TEMPLATES = {
    'A': "A power window whose operational attributes are: {attrs}.",
    'B': "This electrical load window exhibits the following operational attributes: {attrs}.",
    'C': "Operational attributes present in this power window: {attrs}.",
}
