"""
experiments/e1_correspondence.py - E1 Correspondence Validity
Power-CLIP / CSS Measurement Paper

Implements experiment E1:
- Data: MIX
- Metrics: micro-F1 + Jaccard
- Output: one bar chart per dataset (mean±std)
"""

import logging
from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ExperimentConfig, ALL_ATTRIBUTES, DEVICE_ATTRIBUTES
from contracts.eval import ExperimentResult, FoldResult, EvalMetrics
from contracts.data import WindowSample, CVSplit
from contracts.validation import validate_windows, validate_coverage, compute_dataset_stats

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set all random seeds."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_e1_correspondence(
    config: ExperimentConfig,
    dataset: str,
    result: ExperimentResult,
    output_dir: Path,
    validate_data: bool = True,
    min_coverage: int = 200,
    fixed_split: str = None,
) -> ExperimentResult:
    """
    Run E1: Correspondence Validity.

    Args:
        config: Experiment configuration
        dataset: Dataset name
        result: Result container
        output_dir: Output directory
        validate_data: Whether to validate data
        min_coverage: Minimum coverage threshold
        fixed_split: Fixed split mode ('paper' = H1-2 train, H3-6 test)

    Returns:
        Updated ExperimentResult
    """
    from data import REDDLoader, REFITLoader, PowerCLIPDataset, create_dataloader
    from models import create_signal_encoder, create_text_encoder, create_loss_function
    from eval import evaluate_fold

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Running E1 on {dataset} with device: {device}")

    # =========================================================================
    # Data loading
    # =========================================================================
    logger.info("Loading data...")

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
        fixed_split=fixed_split,
    )

    logger.info(f"Created {len(splits)} CV folds")

    # =========================================================================
    # Run each fold
    # =========================================================================
    for fold_id, (train_houses, test_houses) in enumerate(splits):
        logger.info(f"\n{'='*50}")
        logger.info(f"Fold {fold_id}: Train houses {train_houses}, Test houses {test_houses}")
        logger.info(f"{'='*50}")

        # Set seed
        seed = config.cv.model_seeds[0]
        set_seed(seed)

        # -----------------------------------------------------------------
        # Window extraction
        # -----------------------------------------------------------------
        logger.info("Extracting windows...")

        if dataset == "REDD":
            train_windows = loader.extract_windows(train_houses)
            test_windows = loader.extract_windows(test_houses)
        else:
            train_windows, train_gap_stats = loader.extract_windows(train_houses)
            test_windows, test_gap_stats = loader.extract_windows(test_houses)
            logger.info(f"  Train gap stats: {train_gap_stats}")
            logger.info(f"  Test gap stats: {test_gap_stats}")

        logger.info(f"  Train windows: {len(train_windows)}")
        logger.info(f"  Test windows: {len(test_windows)}")

        # -----------------------------------------------------------------
        # Data validation
        # -----------------------------------------------------------------
        if validate_data:
            logger.info("Validating data...")

            # Compute statistics
            train_stats = compute_dataset_stats(
                train_windows, dataset, ALL_ATTRIBUTES,
                dominance_ks=config.data.dominance_ks
            )
            test_stats = compute_dataset_stats(
                test_windows, dataset, ALL_ATTRIBUTES,
                dominance_ks=config.data.dominance_ks
            )

            logger.info(f"  Train |Y_w| mean: {train_stats.yw_size_mean:.2f} ± {train_stats.yw_size_std:.2f}")
            logger.info(f"  Test |Y_w| mean: {test_stats.yw_size_mean:.2f} ± {test_stats.yw_size_std:.2f}")

            # Coverage check
            coverage_issues = test_stats.validate_coverage(min_coverage)
            if coverage_issues:
                logger.warning(f"  Coverage issues: {coverage_issues}")
                result.validation_issues.extend([f"Fold {fold_id}: {i}" for i in coverage_issues])

        # -----------------------------------------------------------------
        # Create DataLoader
        # -----------------------------------------------------------------
        logger.info("Creating dataloaders...")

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

        # -----------------------------------------------------------------
        # Create models
        # -----------------------------------------------------------------
        logger.info("Creating models...")

        signal_encoder = create_signal_encoder(config).to(device)
        text_encoder = create_text_encoder(config, device)
        loss_fn = create_loss_function(config)

        # Count parameters
        n_params = sum(p.numel() for p in signal_encoder.parameters() if p.requires_grad)
        logger.info(f"  Signal encoder parameters: {n_params:,}")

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

        # -----------------------------------------------------------------
        # Training loop
        # -----------------------------------------------------------------
        logger.info("Training...")

        train_losses = []

        for epoch in range(config.training.epochs):
            epoch_loss = _train_epoch(
                signal_encoder,
                text_encoder,
                train_loader,
                optimizer,
                loss_fn,
                device,
                ALL_ATTRIBUTES,
                config.training.gradient_clip,
            )
            train_losses.append(epoch_loss)
            scheduler.step()

            if (epoch + 1) % 10 == 0:
                logger.info(f"  Epoch {epoch+1}/{config.training.epochs}, Loss: {epoch_loss:.4f}")

            # NaN check
            if np.isnan(epoch_loss):
                logger.error(f"NaN loss at epoch {epoch+1}")
                result.validation_issues.append(f"Fold {fold_id}: NaN loss at epoch {epoch+1}")
                break

        # -----------------------------------------------------------------
        # Evaluation
        # -----------------------------------------------------------------
        logger.info("Evaluating...")

        eval_results = _evaluate_model(
            signal_encoder,
            text_encoder,
            test_loader,
            device,
            ALL_ATTRIBUTES,
            k_fixed=config.eval.k_fixed,
        )

        # Create metric objects
        metrics_top_k = EvalMetrics(
            micro_f1=eval_results['top_k']['micro_f1'],
            macro_f1=eval_results['top_k']['macro_f1'],
            jaccard=eval_results['top_k']['jaccard'],
            precision=eval_results['top_k'].get('precision', 0),
            recall=eval_results['top_k'].get('recall', 0),
            prediction_strategy='top_k',
            k_value=config.eval.k_fixed,
        )

        metrics_top_y = EvalMetrics(
            micro_f1=eval_results['top_y']['micro_f1'],
            macro_f1=eval_results['top_y']['macro_f1'],
            jaccard=eval_results['top_y']['jaccard'],
            precision=eval_results['top_y'].get('precision', 0),
            recall=eval_results['top_y'].get('recall', 0),
            prediction_strategy='top_y',
            k_value=-1,
        )

        logger.info(f"  Top-K: micro_f1={metrics_top_k.micro_f1:.4f}, jaccard={metrics_top_k.jaccard:.4f}")
        logger.info(f"  Top-Y: micro_f1={metrics_top_y.micro_f1:.4f}, jaccard={metrics_top_y.jaccard:.4f}")

        # -----------------------------------------------------------------
        # Save fold result
        # -----------------------------------------------------------------
        fold_result = FoldResult(
            fold_id=fold_id,
            seed=seed,
            n_train=len(train_windows),
            n_test=len(test_windows),
            train_losses=train_losses,
            final_loss=train_losses[-1] if train_losses else 0,
            metrics_top_k=metrics_top_k,
            metrics_top_y=metrics_top_y,
        )

        result.fold_results.append(fold_result)

        # Clear GPU memory
        del signal_encoder, text_encoder, optimizer, scheduler
        torch.cuda.empty_cache()

    return result


def _train_epoch(
    model: nn.Module,
    text_encoder,
    dataloader,
    optimizer,
    loss_fn,
    device: str,
    all_attributes: List[str],
    gradient_clip: float = 1.0,
) -> float:
    """Train one epoch."""
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in dataloader:
        power = batch['power'].to(device)
        labels = batch['label'].to(device)

        # Signal embeddings
        signal_embeddings = model(power)

        # Text embeddings for each sample
        batch_attr_sets = []
        for i in range(len(labels)):
            attrs = [all_attributes[j] for j in range(len(all_attributes)) if labels[i, j] > 0]
            batch_attr_sets.append(attrs)

        text_embeddings = text_encoder.get_all_attribute_embeddings(batch_attr_sets)

        loss = loss_fn(signal_embeddings, text_embeddings)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches if n_batches > 0 else 0


def _evaluate_model(
    model: nn.Module,
    text_encoder,
    dataloader,
    device: str,
    all_attributes: List[str],
    k_fixed: int = 8,
) -> dict:
    """Evaluate the model."""
    from eval import evaluate_fold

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

    # Per-attribute text embeddings
    per_attr_embeddings = text_encoder.encode_text(all_attributes).cpu().numpy()

    # Evaluate
    results = evaluate_fold(
        signal_embeddings,
        per_attr_embeddings,
        labels,
        k_fixed=k_fixed,
        attributes=all_attributes,
    )

    return {
        'top_k': {
            'micro_f1': results['top_k'].micro_f1,
            'macro_f1': results['top_k'].macro_f1,
            'jaccard': results['top_k'].jaccard,
            'precision': results['top_k'].precision,
            'recall': results['top_k'].recall,
        },
        'top_y': {
            'micro_f1': results['top_y'].micro_f1,
            'macro_f1': results['top_y'].macro_f1,
            'jaccard': results['top_y'].jaccard,
            'precision': results['top_y'].precision,
            'recall': results['top_y'].recall,
        },
    }
