"""
data/redd_loader.py - REDD Dataset Loader (Fixed)
Power-CLIP / CSS Measurement Paper

Data format: redd_house{h}_{c}.csv with columns:
- dish washer, electric space heater, electric stove, fridge, microwave, washer dryer, main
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


@dataclass
class WindowSample:
    """A single window sample"""
    power: np.ndarray  # Shape: (window_size,)
    active_devices: List[str]
    attribute_set: List[str]
    house_id: int
    start_time: int  # Index
    on_fractions: Dict[str, float]


class REDDLoader:
    """REDD Dataset Loader - Updated for actual data format"""
    
    # Column name mapping (CSV column -> our device name)
    COLUMN_MAPPING = {
        'fridge': 'fridge',
        'microwave': 'microwave',
        'dish washer': 'dish_washer',
        'washer dryer': 'washer_dryer',
    }
    
    def __init__(
        self,
        data_dir: str,
        grid_sec: int = 10,
        window_sec: int = 600,
        step_sec: int = 60,
        tau_on: float = 0.1,
        devices: List[str] = None,
        device_thresholds: Dict[str, float] = None,
    ):
        self.data_dir = data_dir
        self.grid_sec = grid_sec
        self.window_sec = window_sec
        self.step_sec = step_sec
        self.tau_on = tau_on
        self.devices = devices or ['fridge', 'microwave', 'dish_washer', 'washer_dryer']
        
        # Default thresholds (W)
        self.device_thresholds = device_thresholds or {
            'fridge': 50,
            'microwave': 100,
            'dish_washer': 100,
            'washer_dryer': 100,
        }
        
        # Window/step in samples (data already at ~1s/10s, adjust as needed)
        self.window_size = window_sec // grid_sec
        self.step_size = step_sec // grid_sec
        
        # Load all houses
        self.house_data = {}
        self._load_all_houses()
    
    def _load_all_houses(self):
        """Load data from all houses"""
        # Find all unique houses
        pattern = os.path.join(self.data_dir, "redd_house*.csv")
        files = glob.glob(pattern)
        
        house_files = {}
        for f in files:
            basename = os.path.basename(f)
            # Format: redd_house{h}_{c}.csv
            parts = basename.replace('.csv', '').replace('redd_house', '').split('_')
            if parts:
                house_id = int(parts[0])
                if house_id not in house_files:
                    house_files[house_id] = []
                house_files[house_id].append(f)
        
        for house_id, files in sorted(house_files.items()):
            house_data = self._load_house(house_id, files)
            if house_data is not None and len(house_data) > 0:
                self.house_data[house_id] = house_data
                print(f"Loaded House {house_id}: {len(house_data)} samples, devices: {list(house_data.columns)}")
    
    def _load_house(self, house_id: int, files: List[str]) -> Optional[pd.DataFrame]:
        """Load and combine data for a single house"""
        all_dfs = []
        
        for filepath in files:
            try:
                df = pd.read_csv(filepath, index_col=0)
                all_dfs.append(df)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
                continue
        
        if not all_dfs:
            return None
        
        # Combine all segments
        combined = pd.concat(all_dfs, ignore_index=True)
        
        # Rename columns to our standard names
        rename_map = {}
        for csv_col, our_col in self.COLUMN_MAPPING.items():
            if csv_col in combined.columns:
                rename_map[csv_col] = our_col
        
        combined = combined.rename(columns=rename_map)
        
        # Keep only our target devices
        kept_cols = [c for c in self.devices if c in combined.columns]
        if not kept_cols:
            return None
        
        combined = combined[kept_cols]
        combined = combined.fillna(0)
        combined = combined.clip(lower=0)
        
        return combined
    
    def compute_thresholds(self, house_id: int) -> Dict[str, float]:
        """Compute activity thresholds using P10 + 3*MAD rule"""
        if house_id not in self.house_data:
            return self.device_thresholds
        
        data = self.house_data[house_id]
        thresholds = {}
        
        for device in self.devices:
            if device not in data.columns:
                continue
            
            power = data[device].values
            p10 = np.percentile(power, 10)
            mad = np.median(np.abs(power - np.median(power)))
            
            thr = max(10, p10 + 3 * mad)
            thresholds[device] = thr
        
        return thresholds
    
    def extract_windows(
        self, 
        house_ids: List[int],
        compute_thresholds: bool = True,
    ) -> List[WindowSample]:
        """Extract all windows from specified houses"""
        # Import here to avoid circular import
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from config import DEVICE_ATTRIBUTES
        
        all_windows = []
        
        for house_id in house_ids:
            if house_id not in self.house_data:
                print(f"House {house_id} not found, skipping")
                continue
            
            data = self.house_data[house_id]
            
            # Compute thresholds
            if compute_thresholds:
                thresholds = self.compute_thresholds(house_id)
            else:
                thresholds = self.device_thresholds
            
            # Slide window
            n_samples = len(data)
            print(f"House {house_id}: {n_samples} samples, extracting windows...")
            
            for start_idx in range(0, n_samples - self.window_size + 1, self.step_size):
                end_idx = start_idx + self.window_size
                window_data = data.iloc[start_idx:end_idx]
                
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
                    continue
                
                # Generate attribute set
                attribute_set = set()
                for device in active_devices:
                    if device in DEVICE_ATTRIBUTES:
                        for level in ['L1', 'L2']:
                            if level in DEVICE_ATTRIBUTES[device]:
                                attribute_set.update(DEVICE_ATTRIBUTES[device][level])
                
                # Total power
                total_power = window_data.sum(axis=1).values.astype(np.float32)
                
                window = WindowSample(
                    power=total_power,
                    active_devices=active_devices,
                    attribute_set=sorted(list(attribute_set)),
                    house_id=house_id,
                    start_time=start_idx,
                    on_fractions=on_fractions,
                )
                all_windows.append(window)
            
            print(f"  -> Extracted {len([w for w in all_windows if w.house_id == house_id])} windows from house {house_id}")
        
        return all_windows
    
    def get_cv_splits(
        self,
        n_folds: int = 5,
        seed: int = 0,
        fixed_split: str = None,
    ) -> List[Tuple[List[int], List[int]]]:
        """Generate house-level CV splits

        Args:
            n_folds: Number of CV folds
            seed: Random seed
            fixed_split: If "paper", use H1-2 train / H3-6 test (paper-standard split)
        """
        np.random.seed(seed)

        available_houses = sorted(list(self.house_data.keys()))
        print(f"Available houses: {available_houses}")

        # Paper-standard split: H1-2 train, H3-6 test
        if fixed_split == "paper":
            train_houses = [h for h in available_houses if h in [1, 2]]
            test_houses = [h for h in available_houses if h in [3, 4, 5, 6]]
            print(f"Using paper split: Train {train_houses}, Test {test_houses}")
            return [(train_houses, test_houses)]

        # Special case: n_folds=1 means use 80/20 train/test split
        if n_folds == 1:
            np.random.shuffle(available_houses)
            n_test = max(1, len(available_houses) // 5)  # 20% for test
            test_houses = available_houses[:n_test]
            train_houses = available_houses[n_test:]
            return [(train_houses, test_houses)]

        # For REDD with 6 houses, do leave-one-out style
        if len(available_houses) <= n_folds:
            splits = []
            for i, test_house in enumerate(available_houses):
                train_houses = [h for h in available_houses if h != test_house]
                splits.append((train_houses, [test_house]))
            return splits

        # Otherwise, random k-fold
        np.random.shuffle(available_houses)
        fold_size = len(available_houses) // n_folds

        splits = []
        for fold in range(n_folds):
            start = fold * fold_size
            end = start + fold_size if fold < n_folds - 1 else len(available_houses)

            test_houses = available_houses[start:end]
            train_houses = [h for h in available_houses if h not in test_houses]

            splits.append((train_houses, test_houses))

        return splits


class PowerCLIPDataset(Dataset):
    """PyTorch Dataset for Power-CLIP training"""
    
    def __init__(
        self,
        windows: List[WindowSample],
        all_attributes: List[str],
        normalize: bool = True,
    ):
        self.windows = windows
        self.all_attributes = all_attributes
        self.attr_to_idx = {attr: i for i, attr in enumerate(all_attributes)}
        self.normalize = normalize
        
        # Handle empty windows
        if not windows:
            raise ValueError("No windows provided! Check data loading.")
        
        # Compute normalization stats
        if normalize and len(windows) > 0:
            all_power = np.concatenate([w.power for w in windows])
            self.mean = all_power.mean()
            self.std = all_power.std() + 1e-8
        else:
            self.mean = 0
            self.std = 1
    
    def __len__(self):
        return len(self.windows)
    
    def __getitem__(self, idx):
        window = self.windows[idx]
        
        # Power signal
        power = window.power.astype(np.float32)
        if self.normalize:
            power = (power - self.mean) / self.std
        
        # Multi-hot label
        label = np.zeros(len(self.all_attributes), dtype=np.float32)
        for attr in window.attribute_set:
            if attr in self.attr_to_idx:
                label[self.attr_to_idx[attr]] = 1.0
        
        return {
            'power': torch.from_numpy(power),
            'label': torch.from_numpy(label),
            'n_devices': len(window.active_devices),
            'house_id': window.house_id,
        }


def create_dataloader(
    windows: List[WindowSample],
    all_attributes: List[str],
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 4,
) -> DataLoader:
    """Create a DataLoader from windows"""
    if not windows:
        raise ValueError(f"No windows to create dataloader! Got {len(windows)} windows.")
    
    dataset = PowerCLIPDataset(windows, all_attributes)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
