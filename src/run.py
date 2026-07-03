"""
run.py - Main Experiment Runner
Power-CLIP / CSS Measurement Paper

Usage:
    python run.py --config configs/base.yml --dataset REDD --experiment E1
    python run.py --pilot  # Run quick pilot on REDD fold 0
"""

import os
import sys
import json
import argparse
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Local imports
from config import ExperimentConfig, get_default_config, ALL_ATTRIBUTES, DEVICE_ATTRIBUTES
from data import REDDLoader, REFITLoader, PowerCLIPDataset, create_dataloader
from models import create_signal_encoder, create_text_encoder, create_loss_function
from eval import evaluate_fold, aggregate_fold_results, nc_label_permutation, evaluate_negative_control


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Deterministic operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Try to use deterministic algorithms
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        logger.warning("Could not enable deterministic algorithms")


def train_epoch(
    model: nn.Module,
    text_encoder,
    dataloader,
    optimizer,
    loss_fn,
    device: str,
    all_attributes: List[str],
) -> float:
    """Train for one epoch"""
    model.train()
    total_loss = 0
    n_batches = 0
    
    for batch in dataloader:
        power = batch['power'].to(device)
        labels = batch['label'].to(device)
        
        # Get signal embeddings
        signal_embeddings = model(power)
        
        # Get text embeddings for each sample's attribute set
        # For InfoNCE, we use the batch's unique attribute sets
        batch_attr_sets = []
        for i in range(len(labels)):
            attrs = [all_attributes[j] for j in range(len(all_attributes)) if labels[i, j] > 0]
            batch_attr_sets.append(attrs)
        
        text_embeddings = text_encoder.get_all_attribute_embeddings(batch_attr_sets)
        
        # Compute loss (symmetric InfoNCE)
        loss = loss_fn(signal_embeddings, text_embeddings)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def evaluate_model(
    model: nn.Module,
    text_encoder,
    dataloader,
    device: str,
    all_attributes: List[str],
    k_fixed: int = 8,
) -> Dict:
    """Evaluate model on a dataset"""
    model.eval()
    
    all_signal_embeddings = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            power = batch['power'].to(device)
            labels = batch['label'].numpy()
            
            signal_embeddings = model(power).cpu().numpy()
            
            all_signal_embeddings.append(signal_embeddings)
            all_labels.append(labels)
    
    signal_embeddings = np.concatenate(all_signal_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    
    # Get per-attribute text embeddings
    per_attr_embeddings = text_encoder.encode_text(all_attributes).cpu().numpy()
    
    # Evaluate
    results = evaluate_fold(
        signal_embeddings,
        per_attr_embeddings,
        labels,
        k_fixed=k_fixed,
        attributes=all_attributes,
    )
    
    return results


def run_fold(
    config: ExperimentConfig,
    train_windows,
    test_windows,
    fold_id: int,
    seed: int,
    device: str,
) -> Dict:
    """Run training and evaluation for a single fold"""
    logger.info(f"=== Fold {fold_id}, Seed {seed} ===")
    
    set_seed(seed)
    
    # Create data loaders
    train_loader = create_dataloader(
        train_windows, 
        ALL_ATTRIBUTES,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    test_loader = create_dataloader(
        test_windows,
        ALL_ATTRIBUTES,
        batch_size=config.training.batch_size,
        shuffle=False,
    )
    
    # Create models
    signal_encoder = create_signal_encoder(config).to(device)
    text_encoder = create_text_encoder(config, device)
    loss_fn = create_loss_function(config)
    
    optimizer = AdamW(
        signal_encoder.parameters(),
        lr=config.training.lr,
        weight_decay=config.training.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config.training.epochs,
        eta_min=1e-6,
    )
    
    # Training loop
    train_losses = []
    for epoch in range(config.training.epochs):
        loss = train_epoch(
            signal_encoder,
            text_encoder,
            train_loader,
            optimizer,
            loss_fn,
            device,
            ALL_ATTRIBUTES,
        )
        train_losses.append(loss)
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch {epoch+1}/{config.training.epochs}, Loss: {loss:.4f}")
    
    # Evaluate
    results = evaluate_model(
        signal_encoder,
        text_encoder,
        test_loader,
        device,
        ALL_ATTRIBUTES,
        k_fixed=config.eval.k_fixed,
    )
    
    return {
        'fold': fold_id,
        'seed': seed,
        'train_losses': train_losses,
        'results': {
            'top_k': {
                'micro_f1': results['top_k'].micro_f1,
                'jaccard': results['top_k'].jaccard,
                'macro_f1': results['top_k'].macro_f1,
            },
            'top_y': {
                'micro_f1': results['top_y'].micro_f1,
                'jaccard': results['top_y'].jaccard,
                'macro_f1': results['top_y'].macro_f1,
            },
        },
        'n_train': len(train_windows),
        'n_test': len(test_windows),
    }


def run_experiment(
    config: ExperimentConfig,
    dataset: str = "REDD",
    experiment: str = "E1",
    output_dir: str = None,
):
    """Run the specified experiment"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Load data
    if dataset == "REDD":
        loader = REDDLoader(
            data_dir=config.redd_path,
            grid_sec=config.data.grid_sec,
            window_sec=config.data.window_sec,
            step_sec=config.data.step_sec,
            tau_on=config.data.tau_on,
        )
    elif dataset == "REFIT":
        loader = REFITLoader(
            data_dir=config.refit_path,
            grid_sec=config.data.grid_sec,
            window_sec=config.data.window_sec,
            step_sec=config.data.step_sec,
            tau_on=config.data.tau_on,
            max_gap_sec=config.data.max_gap_sec,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    
    # Get CV splits
    splits = loader.get_cv_splits(
        n_folds=config.cv.n_folds,
        seed=config.cv.split_seed,
    )
    
    all_results = []
    
    for fold_id, (train_houses, test_houses) in enumerate(splits):
        logger.info(f"Fold {fold_id}: Train houses {train_houses}, Test houses {test_houses}")
        
        # Extract windows
        if dataset == "REDD":
            train_windows = loader.extract_windows(train_houses)
            test_windows = loader.extract_windows(test_houses)
        else:
            train_windows, train_stats = loader.extract_windows(train_houses)
            test_windows, test_stats = loader.extract_windows(test_houses)
            logger.info(f"  Train: {train_stats}")
            logger.info(f"  Test: {test_stats}")
        
        logger.info(f"  Train windows: {len(train_windows)}, Test windows: {len(test_windows)}")
        
        # Run fold (single seed for main experiment)
        fold_results = run_fold(
            config,
            train_windows,
            test_windows,
            fold_id,
            seed=config.cv.model_seeds[0],
            device=device,
        )
        
        all_results.append(fold_results)
    
    # Aggregate results
    summary = {
        'experiment': experiment,
        'dataset': dataset,
        'n_folds': len(all_results),
        'per_fold': all_results,
        'aggregated': {
            'micro_f1_mean': np.mean([r['results']['top_k']['micro_f1'] for r in all_results]),
            'micro_f1_std': np.std([r['results']['top_k']['micro_f1'] for r in all_results]),
            'jaccard_mean': np.mean([r['results']['top_k']['jaccard'] for r in all_results]),
            'jaccard_std': np.std([r['results']['top_k']['jaccard'] for r in all_results]),
        },
    }
    
    # Save results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = output_path / f"{experiment}_{dataset}_{timestamp}.json"
        
        with open(result_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Results saved to {result_file}")
    
    return summary


def run_pilot(config: ExperimentConfig):
    """Run quick pilot experiment on REDD fold 0"""
    logger.info("=== Running Pilot Experiment ===")
    logger.info("Purpose: Validate pipeline and estimate |Y_w| distribution")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load REDD
    loader = REDDLoader(
        data_dir=config.redd_path,
        grid_sec=config.data.grid_sec,
        window_sec=config.data.window_sec,
        step_sec=config.data.step_sec,
        tau_on=config.data.tau_on,
    )
    
    # Get first fold
    splits = loader.get_cv_splits(n_folds=5, seed=0)
    train_houses, test_houses = splits[0]
    
    # Extract windows
    train_windows = loader.extract_windows(train_houses)
    test_windows = loader.extract_windows(test_houses)
    
    # Analyze |Y_w| distribution
    yw_sizes = [len(w.attribute_set) for w in train_windows + test_windows]
    
    logger.info(f"Total windows: {len(yw_sizes)}")
    logger.info(f"|Y_w| distribution:")
    logger.info(f"  Mean: {np.mean(yw_sizes):.2f}")
    logger.info(f"  Std: {np.std(yw_sizes):.2f}")
    logger.info(f"  Min: {np.min(yw_sizes)}")
    logger.info(f"  Max: {np.max(yw_sizes)}")
    
    # Suggest K_fixed
    suggested_k = int(np.ceil(np.mean(yw_sizes)))
    logger.info(f"  Suggested K_fixed: {suggested_k}")
    
    # Run single fold training
    logger.info("\nRunning training on fold 0...")
    
    result = run_fold(
        config,
        train_windows,
        test_windows,
        fold_id=0,
        seed=0,
        device=device,
    )
    
    logger.info("\n=== Pilot Results ===")
    logger.info(f"Micro-F1 (top-k): {result['results']['top_k']['micro_f1']:.4f}")
    logger.info(f"Jaccard (top-k): {result['results']['top_k']['jaccard']:.4f}")
    logger.info(f"Micro-F1 (top-y): {result['results']['top_y']['micro_f1']:.4f}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Power-CLIP Experiment Runner")
    parser.add_argument("--config", type=str, help="Path to config YAML")
    parser.add_argument("--dataset", type=str, default="REDD", choices=["REDD", "REFIT"])
    parser.add_argument("--experiment", type=str, default="E1", help="Experiment ID")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--pilot", action="store_true", help="Run quick pilot")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    
    args = parser.parse_args()
    
    # Load config
    if args.config:
        config = ExperimentConfig.from_yaml(args.config)
    else:
        config = get_default_config()
    
    # Run
    if args.pilot:
        run_pilot(config)
    else:
        run_experiment(
            config,
            dataset=args.dataset,
            experiment=args.experiment,
            output_dir=args.output,
        )


if __name__ == "__main__":
    main()
