"""
utils/logging_utils.py - Logging utilities
Provides file-based logging for remote monitoring
"""

import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional
import json


class ExperimentLogger:
    """
    Dual logger that outputs to both console and file
    Enables remote monitoring by tailing the log file
    """
    
    def __init__(
        self,
        experiment_name: str,
        log_dir: str = "logs",
        log_level: int = logging.INFO,
    ):
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create timestamp-based log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"{experiment_name}_{timestamp}.log"
        self.json_file = self.log_dir / f"{experiment_name}_{timestamp}_metrics.json"
        
        # Setup logger
        self.logger = logging.getLogger(experiment_name)
        self.logger.setLevel(log_level)
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_format = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        console_handler.setFormatter(console_format)
        self.logger.addHandler(console_handler)
        
        # File handler
        file_handler = logging.FileHandler(self.log_file, mode='a')
        file_handler.setLevel(log_level)
        file_format = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
        file_handler.setFormatter(file_format)
        self.logger.addHandler(file_handler)
        
        # Metrics storage
        self.metrics = {
            'experiment': experiment_name,
            'start_time': timestamp,
            'epochs': [],
            'folds': [],
        }
        
        self.info(f"Experiment: {experiment_name}")
        self.info(f"Log file: {self.log_file}")
        self.info(f"Metrics file: {self.json_file}")
    
    def info(self, msg: str):
        self.logger.info(msg)
    
    def warning(self, msg: str):
        self.logger.warning(msg)
    
    def error(self, msg: str):
        self.logger.error(msg)
    
    def debug(self, msg: str):
        self.logger.debug(msg)
    
    def log_epoch(self, epoch: int, loss: float, lr: float = None, extra: dict = None):
        """Log epoch metrics"""
        epoch_data = {
            'epoch': epoch,
            'loss': loss,
            'lr': lr,
            'timestamp': datetime.now().isoformat(),
        }
        if extra:
            epoch_data.update(extra)
        
        self.metrics['epochs'].append(epoch_data)
        self.info(f"Epoch {epoch:3d} | Loss: {loss:.6f}" + (f" | LR: {lr:.2e}" if lr else ""))
        
        # Write metrics to file
        self._save_metrics()
    
    def log_fold(self, fold_id: int, results: dict):
        """Log fold results"""
        fold_data = {
            'fold': fold_id,
            'results': results,
            'timestamp': datetime.now().isoformat(),
        }
        self.metrics['folds'].append(fold_data)
        
        self.info(f"Fold {fold_id} Results:")
        for key, value in results.items():
            if isinstance(value, float):
                self.info(f"  {key}: {value:.4f}")
            else:
                self.info(f"  {key}: {value}")
        
        self._save_metrics()
    
    def log_summary(self, summary: dict):
        """Log experiment summary"""
        self.metrics['summary'] = summary
        self.info("=" * 50)
        self.info("EXPERIMENT SUMMARY")
        self.info("=" * 50)
        for key, value in summary.items():
            if isinstance(value, float):
                self.info(f"  {key}: {value:.4f}")
            else:
                self.info(f"  {key}: {value}")
        
        self._save_metrics()
    
    def _save_metrics(self):
        """Save metrics to JSON file"""
        with open(self.json_file, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)
    
    def get_log_path(self) -> str:
        """Return log file path for monitoring"""
        return str(self.log_file)


def create_logger(experiment_name: str, log_dir: str = "logs") -> ExperimentLogger:
    """Factory function to create experiment logger"""
    return ExperimentLogger(experiment_name, log_dir)


# Progress bar that also logs to file
class LoggingProgressBar:
    """Progress bar that logs to both tqdm and file"""
    
    def __init__(self, total: int, desc: str, logger: ExperimentLogger):
        from tqdm.auto import tqdm
        self.pbar = tqdm(total=total, desc=desc)
        self.logger = logger
        self.total = total
        self.current = 0
    
    def update(self, n: int = 1):
        self.pbar.update(n)
        self.current += n
    
    def set_postfix(self, **kwargs):
        self.pbar.set_postfix(**kwargs)
    
    def close(self):
        self.pbar.close()
        self.logger.info(f"Completed: {self.current}/{self.total}")
