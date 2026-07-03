"""
experiments/e6_negative_controls.py - E6 Negative Controls
Power-CLIP / CSS Measurement Paper

Implements experiment E6:
- NC-Label Permutation: shuffle each window's attribute set
- NC-Power Matched Decoy: keep a similar power distribution but mismatch semantics

Pass criteria:
- Δ = Correct - NC >= 0.15 (absolute drop)
- Relative drop >= 25%
"""

import logging
from pathlib import Path
from typing import List, Dict
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ExperimentConfig, ALL_ATTRIBUTES
from contracts.eval import ExperimentResult, FoldResult, EvalMetrics, NCResult, NCType
from eval.negative_controls import (
    nc_label_permutation,
    nc_power_matched_decoy,
    evaluate_negative_control,
    compute_distribution_shift,
)

logger = logging.getLogger(__name__)


def run_e6_negative_controls(
    config: ExperimentConfig,
    dataset: str,
    nc_types: List[str],
    result: ExperimentResult,
    output_dir: Path,
    fixed_split: str = None,
) -> ExperimentResult:
    """
    Run E6: Negative Controls.

    Args:
        config: Experiment configuration
        dataset: Dataset name
        nc_types: Negative-control type list ['label_permutation', 'power_matched']
        result: Result container
        output_dir: Output directory

    Returns:
        Updated ExperimentResult
    """
    from data import REDDLoader, REFITLoader, PowerCLIPDataset, create_dataloader
    from models import create_signal_encoder, create_text_encoder
    from eval import evaluate_fold

    logger.info(f"Running E6 with NC types: {nc_types}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load data
    if dataset == "REDD":
        loader = REDDLoader(
            data_dir=config.redd_path,
            grid_sec=config.data.grid_sec,
            window_sec=config.data.window_sec,
            step_sec=config.data.step_sec,
            tau_on=config.data.tau_on,
        )
    else:
        loader = REFITLoader(
            data_dir=config.refit_path,
            grid_sec=config.data.grid_sec,
            window_sec=config.data.window_sec,
            step_sec=config.data.step_sec,
            tau_on=config.data.tau_on,
            max_gap_sec=config.data.max_gap_sec,
        )

    # CV splits
    splits = loader.get_cv_splits(
        n_folds=config.cv.n_folds,
        seed=config.cv.split_seed,
        fixed_split=fixed_split,
    )

    # Collect NC results
    all_nc_results = {nc_type: [] for nc_type in nc_types}

    for fold_id, (train_houses, test_houses) in enumerate(splits):
        logger.info(f"\n--- Fold {fold_id} ---")

        # Set seed
        seed = config.cv.model_seeds[0]
        np.random.seed(seed)
        torch.manual_seed(seed)

        # Extract windows
        if dataset == "REDD":
            train_windows = loader.extract_windows(train_houses)
            test_windows = loader.extract_windows(test_houses)
        else:
            train_windows, _ = loader.extract_windows(train_houses)
            test_windows, _ = loader.extract_windows(test_houses)

        # Create DataLoader
        train_loader = create_dataloader(
            train_windows, ALL_ATTRIBUTES,
            batch_size=config.training.batch_size, shuffle=True
        )
        test_loader = create_dataloader(
            test_windows, ALL_ATTRIBUTES,
            batch_size=config.training.batch_size, shuffle=False
        )

        # Create models
        signal_encoder = create_signal_encoder(config).to(device)
        text_encoder = create_text_encoder(config, device)

        # Train using E1 training logic
        from .e1_correspondence import _train_epoch
        from models import create_loss_function
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR

        loss_fn = create_loss_function(config)
        optimizer = AdamW(signal_encoder.parameters(), lr=config.training.lr,
                         weight_decay=config.training.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=config.training.epochs, eta_min=1e-6)

        logger.info("  Training...")
        for epoch in range(config.training.epochs):
            _train_epoch(signal_encoder, text_encoder, train_loader, optimizer,
                        loss_fn, device, ALL_ATTRIBUTES, config.training.gradient_clip)
            scheduler.step()

        # Evaluate Correct (normal labels)
        logger.info("  Evaluating Correct...")
        correct_results = _evaluate_nc(
            signal_encoder, text_encoder, test_loader, test_windows,
            device, ALL_ATTRIBUTES, config.eval.k_fixed,
            label_transform=None
        )

        # Evaluate each NC
        for nc_type in nc_types:
            logger.info(f"  Evaluating NC: {nc_type}...")

            if nc_type == 'label_permutation':
                nc_results = _evaluate_nc(
                    signal_encoder, text_encoder, test_loader, test_windows,
                    device, ALL_ATTRIBUTES, config.eval.k_fixed,
                    label_transform='permutation',
                    nc_seed=seed + fold_id,
                )

                nc_result = NCResult(
                    nc_type=NCType.LABEL_PERMUTATION,
                    correct_micro_f1=correct_results['micro_f1'],
                    correct_jaccard=correct_results['jaccard'],
                    nc_micro_f1=nc_results['micro_f1'],
                    nc_jaccard=nc_results['jaccard'],
                )

            elif nc_type == 'power_matched':
                nc_results = _evaluate_nc(
                    signal_encoder, text_encoder, test_loader, test_windows,
                    device, ALL_ATTRIBUTES, config.eval.k_fixed,
                    label_transform='power_matched',
                    nc_seed=seed + fold_id,
                )

                nc_result = NCResult(
                    nc_type=NCType.POWER_MATCHED,
                    correct_micro_f1=correct_results['micro_f1'],
                    correct_jaccard=correct_results['jaccard'],
                    nc_micro_f1=nc_results['micro_f1'],
                    nc_jaccard=nc_results['jaccard'],
                    match_stats=nc_results.get('match_stats'),
                )

            logger.info(f"    Δ_F1: {nc_result.delta_f1:.4f}, Status: {nc_result.status}")

            all_nc_results[nc_type].append(nc_result)

            # Add to fold result
            if fold_id < len(result.fold_results):
                result.fold_results[fold_id].nc_results[nc_type] = nc_result

        # Cleanup
        del signal_encoder, text_encoder
        torch.cuda.empty_cache()

    # Aggregate NC results
    result.nc_summary = _aggregate_nc_results(all_nc_results, nc_types)

    # Print summary
    logger.info("\n" + "="*50)
    logger.info("NC SUMMARY")
    logger.info("="*50)
    for nc_type, summary in result.nc_summary.items():
        logger.info(f"{nc_type}:")
        logger.info(f"  Δ_F1: {summary['delta_f1_mean']:.4f} ± {summary['delta_f1_std']:.4f}")
        logger.info(f"  Pass rate: {summary['pass_rate']:.1%}")
        logger.info(f"  Overall: {summary['overall_status']}")

    return result


def _evaluate_nc(
    signal_encoder,
    text_encoder,
    test_loader,
    test_windows,
    device: str,
    all_attributes: List[str],
    k_fixed: int,
    label_transform: str = None,
    nc_seed: int = 42,
) -> Dict:
    """Evaluate the model with an optional NC transform."""
    from eval import evaluate_fold

    signal_encoder.eval()

    all_signal_embeddings = []
    all_labels = []
    all_power = []

    with torch.no_grad():
        for batch in test_loader:
            power = batch['power'].to(device)
            labels = batch['label'].numpy()

            signal_embeddings = signal_encoder(power).cpu().numpy()

            all_signal_embeddings.append(signal_embeddings)
            all_labels.append(labels)
            all_power.append(batch['power'].numpy())

    signal_embeddings = np.concatenate(all_signal_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    power = np.concatenate(all_power, axis=0)

    # Apply NC transform
    match_stats = None
    if label_transform == 'permutation':
        labels = nc_label_permutation(labels, seed=nc_seed)
    elif label_transform == 'power_matched':
        # Get house_ids
        house_ids = np.array([w.house_id for w in test_windows])
        labels, match_stats = nc_power_matched_decoy(
            power, labels, seed=nc_seed, house_ids=house_ids
        )

    # Per-attribute embeddings
    per_attr_embeddings = text_encoder.encode_text(all_attributes).cpu().numpy()

    # Evaluate
    results = evaluate_fold(
        signal_embeddings, per_attr_embeddings, labels,
        k_fixed=k_fixed, attributes=all_attributes
    )

    return {
        'micro_f1': results['top_k'].micro_f1,
        'jaccard': results['top_k'].jaccard,
        'match_stats': match_stats,
    }


def _aggregate_nc_results(
    all_nc_results: Dict[str, List[NCResult]],
    nc_types: List[str],
) -> Dict:
    """Aggregate NC results."""
    summary = {}

    for nc_type in nc_types:
        results = all_nc_results[nc_type]
        if not results:
            continue

        delta_f1s = [r.delta_f1 for r in results]
        delta_jaccards = [r.delta_jaccard for r in results]
        pass_count = sum(1 for r in results if r.pass_threshold)

        summary[nc_type] = {
            'n_folds': len(results),
            'delta_f1_mean': float(np.mean(delta_f1s)),
            'delta_f1_std': float(np.std(delta_f1s)),
            'delta_jaccard_mean': float(np.mean(delta_jaccards)),
            'delta_jaccard_std': float(np.std(delta_jaccards)),
            'pass_rate': pass_count / len(results),
            'overall_status': 'PASS' if pass_count == len(results) else 'PARTIAL' if pass_count > 0 else 'FAIL',
        }

    return summary
