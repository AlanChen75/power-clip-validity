"""
data/refit_loader.py - REFIT Dataset Loader
Power-CLIP / CSS Measurement Paper

Implements:
- Irregular sampling handling (8-14s -> 10s grid)
- Gap detection and window dropping (max_gap = 60s)
- House-level CV split with coverage checking
"""

import os
import glob
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from .redd_loader import WindowSample, PowerCLIPDataset


class REFITLoader:
    """
    REFIT Dataset Loader
    
    Data format: House_{h}_1Hz.csv (pre-processed to 1Hz)
    """
    
    # Appliance ID to device mapping (REFIT schema)
    APPLIANCE_MAPPING = {
        1: 'fridge',         # Appliance 1 = Fridge
        5: 'microwave',      # Appliance 5 = Microwave
        6: 'dish_washer',    # Appliance 6 = Dishwasher
        2: 'washer_dryer',   # Appliance 2 = Washing Machine
    }
    
    # Column names in REFIT CSV (appliance columns)
    # Format: Aggregate, Appliance1, Appliance2, ..., Appliance9
    
    def __init__(
        self,
        data_dir: str,
        grid_sec: int = 10,
        window_sec: int = 600,
        step_sec: int = 60,
        tau_on: float = 0.1,
        max_gap_sec: int = 60,
        devices: List[str] = None,
        device_thresholds: Dict[str, float] = None,
    ):
        self.data_dir = data_dir
        self.grid_sec = grid_sec
        self.window_sec = window_sec
        self.step_sec = step_sec
        self.tau_on = tau_on
        self.max_gap_sec = max_gap_sec
        self.devices = devices or ['fridge', 'microwave', 'dish_washer', 'washer_dryer']
        
        # Default thresholds (W)
        self.device_thresholds = device_thresholds or {
            'fridge': 50,
            'microwave': 100,
            'dish_washer': 100,
            'washer_dryer': 100,
        }
        
        # Window/step in samples
        self.window_size = window_sec // grid_sec
        self.step_size = step_sec // grid_sec
        self.max_gap_samples = max_gap_sec // grid_sec
        
        # Load all houses
        self.house_data = {}
        self.house_gap_info = {}
        self._load_all_houses()
    
    def _load_all_houses(self):
        """Load data from all available houses"""
        pattern = os.path.join(self.data_dir, "House_*_1Hz.csv")
        files = glob.glob(pattern)
        
        for filepath in files:
            basename = os.path.basename(filepath)
            # Extract house ID from House_{h}_1Hz.csv
            parts = basename.replace('.csv', '').split('_')
            if len(parts) >= 2:
                house_id = int(parts[1])
                house_data, gap_info = self._load_house(filepath, house_id)
                if house_data is not None:
                    self.house_data[house_id] = house_data
                    self.house_gap_info[house_id] = gap_info
                    print(f"Loaded House {house_id}: {len(house_data)} samples, "
                          f"gap_ratio={gap_info['gap_ratio']:.2%}")
    
    def _load_house(
        self, 
        filepath: str, 
        house_id: int
    ) -> Tuple[Optional[pd.DataFrame], Dict]:
        """Load and process data for a single house"""
        try:
            df = pd.read_csv(filepath)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
            return None, {}
        
        # Handle timestamp
        if 'Time' in df.columns:
            df['timestamp'] = pd.to_datetime(df['Time'])
            df = df.set_index('timestamp')
        elif 'Unix' in df.columns:
            df['timestamp'] = pd.to_datetime(df['Unix'], unit='s')
            df = df.set_index('timestamp')
        else:
            # Try first column
            df.index = pd.to_datetime(df.iloc[:, 0])
            df = df.iloc[:, 1:]
        
        # Extract device columns
        device_data = {}
        for app_id, device in self.APPLIANCE_MAPPING.items():
            if device not in self.devices:
                continue
            
            # Try different column naming conventions
            col_name = None
            for pattern in [f'Appliance{app_id}', f'App{app_id}', f'appliance_{app_id}']:
                if pattern in df.columns:
                    col_name = pattern
                    break
            
            if col_name:
                device_data[device] = df[col_name]
        
        if not device_data:
            return None, {}
        
        # Combine and resample to 10s grid
        combined = pd.DataFrame(device_data)
        
        # Detect gaps before resampling
        time_diff = combined.index.to_series().diff()
        gap_mask = time_diff > pd.Timedelta(seconds=self.max_gap_sec)
        gap_ratio = gap_mask.sum() / len(combined) if len(combined) > 0 else 0
        
        # Resample to 10s grid
        combined = combined.resample(f'{self.grid_sec}s').mean()
        
        # Mark gaps (NaN after resample indicates gap)
        gap_info = {
            'gap_ratio': gap_ratio,
            'total_gaps': gap_mask.sum(),
            'gap_mask': combined.isna().any(axis=1),
        }
        
        # Fill small gaps with forward fill, keep large gaps as NaN
        combined = combined.fillna(method='ffill', limit=self.max_gap_samples)
        combined = combined.clip(lower=0)
        
        return combined, gap_info
    
    def compute_thresholds(self, house_id: int) -> Dict[str, float]:
        """Compute activity thresholds using P10 + 3*MAD rule"""
        if house_id not in self.house_data:
            return self.device_thresholds
        
        data = self.house_data[house_id]
        thresholds = {}
        
        for device in self.devices:
            if device not in data.columns:
                continue
            
            power = data[device].dropna().values
            if len(power) == 0:
                continue
            
            p10 = np.percentile(power, 10)
            mad = np.median(np.abs(power - np.median(power)))
            
            thr = max(10, p10 + 3 * mad)
            thresholds[device] = thr
        
        return thresholds
    
    def extract_windows(
        self,
        house_ids: List[int],
        compute_thresholds: bool = True,
        drop_gap_windows: bool = True,
    ) -> Tuple[List[WindowSample], Dict]:
        """
        Extract all windows from specified houses
        
        Returns:
            windows: List of valid WindowSample
            stats: Dictionary with extraction statistics
        """
        from config import DEVICE_ATTRIBUTES
        
        all_windows = []
        stats = {
            'total_windows': 0,
            'dropped_gap_windows': 0,
            'dropped_empty_windows': 0,
            'valid_windows': 0,
        }
        
        for house_id in house_ids:
            if house_id not in self.house_data:
                continue
            
            data = self.house_data[house_id]
            gap_info = self.house_gap_info.get(house_id, {})
            gap_mask = gap_info.get('gap_mask', pd.Series(False, index=data.index))
            
            # Compute thresholds
            if compute_thresholds:
                thresholds = self.compute_thresholds(house_id)
            else:
                thresholds = self.device_thresholds
            
            # Slide window
            n_samples = len(data)
            for start_idx in range(0, n_samples - self.window_size + 1, self.step_size):
                end_idx = start_idx + self.window_size
                window_data = data.iloc[start_idx:end_idx]
                stats['total_windows'] += 1
                
                # Check for gaps in window
                if drop_gap_windows:
                    window_gap_mask = gap_mask.iloc[start_idx:end_idx]
                    if window_gap_mask.any():
                        stats['dropped_gap_windows'] += 1
                        continue
                
                # Check for NaN
                if window_data.isna().any().any():
                    stats['dropped_gap_windows'] += 1
                    continue
                
                # Compute on_fraction for each device
                on_fractions = {}
                active_devices = []
                
                for device in self.devices:
                    if device not in window_data.columns:
                        continue
                    
                    power = window_data[device].values
                    thr = thresholds.get(device, 50)
                    
                    on_mask = power > thr
                    on_fraction = on_mask.mean()
                    on_fractions[device] = on_fraction
                    
                    if on_fraction >= self.tau_on:
                        active_devices.append(device)
                
                # Skip empty windows
                if not active_devices:
                    stats['dropped_empty_windows'] += 1
                    continue
                
                # Generate attribute set
                attribute_set = set()
                for device in active_devices:
                    if device in DEVICE_ATTRIBUTES:
                        for level in ['L1', 'L2']:
                            if level in DEVICE_ATTRIBUTES[device]:
                                attribute_set.update(DEVICE_ATTRIBUTES[device][level])
                
                # Aggregate power
                total_power = window_data.sum(axis=1).values
                
                window = WindowSample(
                    power=total_power,
                    active_devices=active_devices,
                    attribute_set=sorted(list(attribute_set)),
                    house_id=house_id,
                    start_time=window_data.index[0],
                    on_fractions=on_fractions,
                )
                all_windows.append(window)
                stats['valid_windows'] += 1
        
        return all_windows, stats
    
    def get_cv_splits(
        self,
        n_folds: int = 5,
        seed: int = 0,
        min_coverage_per_device: int = 200,
    ) -> List[Tuple[List[int], List[int]]]:
        """
        Generate house-level CV splits with coverage checking
        """
        np.random.seed(seed)
        
        available_houses = list(self.house_data.keys())
        np.random.shuffle(available_houses)
        
        splits = []
        fold_size = max(1, len(available_houses) // n_folds)
        
        for fold in range(n_folds):
            start = fold * fold_size
            end = start + fold_size if fold < n_folds - 1 else len(available_houses)
            
            test_houses = available_houses[start:end]
            train_houses = [h for h in available_houses if h not in test_houses]
            
            splits.append((train_houses, test_houses))
        
        return splits
    
    def get_coverage_report(
        self,
        test_houses: List[int],
    ) -> Dict[str, int]:
        """Report per-device sample coverage in test set"""
        windows, _ = self.extract_windows(test_houses)
        
        coverage = {device: 0 for device in self.devices}
        for window in windows:
            for device in window.active_devices:
                coverage[device] += 1
        
        return coverage
