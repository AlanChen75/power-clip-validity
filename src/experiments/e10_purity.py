"""
experiments/e10_purity.py - E10 Purity Boundary Curve
Power-CLIP / CSS Measurement Paper

Implements experiment E10:
- Scan DOM-k: k ∈ {0.5, 0.6, 0.7, 0.8, 0.9}
- Output: micro-F1/Jaccard vs k curve
- Purpose: turn "PURE is not always better" into an explainable boundary effect
"""

import logging
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ExperimentConfig, ALL_ATTRIBUTES
from contracts.eval import ExperimentResult, EvalMetrics
from contracts.validation import _is_dominant

logger = logging.getLogger(__name__)


def run_e10_purity_boundary(
    config: ExperimentConfig,
    dataset: str,
    dom_ks: List[float],
    result: ExperimentResult,
    output_dir: Path,
    fixed_split: str = None,
) -> ExperimentResult:
    """
    Run E10: Purity Boundary Curve.

    Filter test samples for each DOM-k threshold and compute metrics.

    Args:
        config: Experiment configuration
        dataset: Dataset name
        dom_ks: DOM-k threshold list
        result: Result container
        output_dir: Output directory

    Returns:
        Updated ExperimentResult
    """
    from data import REDDLoader, REFITLoader, create_dataloader
    from models import create_signal_encoder, create_text_encoder
    from eval import evaluate_fold

    logger.info(f"Running E10: Purity Boundary with k={dom_ks}")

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

    # Collect results for each k
    dom_k_results = {k: [] for k in dom_ks}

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

        # Train model on all MIX data
        train_loader = create_dataloader(
            train_windows, ALL_ATTRIBUTES,
            batch_size=config.training.batch_size, shuffle=True
        )

        signal_encoder = create_signal_encoder(config).to(device)
        text_encoder = create_text_encoder(config, device)

        # Train
        from .e1_correspondence import _train_epoch
        from models import create_loss_function
        from torch.optim import AdamW
        from torch.optim.lr_scheduler import CosineAnnealingLR

        loss_fn = create_loss_function(config)
        optimizer = AdamW(signal_encoder.parameters(), lr=config.training.lr,
                         weight_decay=config.training.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=config.training.epochs, eta_min=1e-6)

        logger.info("  Training on MIX...")
        for epoch in range(config.training.epochs):
            _train_epoch(signal_encoder, text_encoder, train_loader, optimizer,
                        loss_fn, device, ALL_ATTRIBUTES, config.training.gradient_clip)
            scheduler.step()

        # Evaluate each DOM-k
        signal_encoder.eval()

        for k in dom_ks:
            # Filter DOM-k subset
            dom_k_windows = [w for w in test_windows if _is_dominant(w, k)]

            if len(dom_k_windows) < 10:
                logger.warning(f"  DOM-{k}: only {len(dom_k_windows)} windows, skipping")
                continue

            logger.info(f"  DOM-{k}: {len(dom_k_windows)} windows")

            # Create DataLoader
            dom_k_loader = create_dataloader(
                dom_k_windows, ALL_ATTRIBUTES,
                batch_size=config.training.batch_size, shuffle=False
            )

            # Evaluate
            metrics = _evaluate_dom_k(
                signal_encoder, text_encoder, dom_k_loader,
                device, ALL_ATTRIBUTES, config.eval.k_fixed
            )

            dom_k_results[k].append({
                'fold': fold_id,
                'n_windows': len(dom_k_windows),
                'micro_f1': metrics['micro_f1'],
                'jaccard': metrics['jaccard'],
            })

            logger.info(f"    micro_f1={metrics['micro_f1']:.4f}, jaccard={metrics['jaccard']:.4f}")

        # Cleanup
        del signal_encoder, text_encoder
        torch.cuda.empty_cache()

    # Aggregate results
    result.dom_k_curve = _aggregate_dom_k_results(dom_k_results, dom_ks)

    # Print curve
    logger.info("\n" + "="*50)
    logger.info("DOM-K CURVE")
    logger.info("="*50)
    logger.info(f"{'k':>5} | {'n_windows':>10} | {'micro_f1':>10} | {'jaccard':>10}")
    logger.info("-"*50)

    for k in dom_ks:
        if k in result.dom_k_curve:
            r = result.dom_k_curve[k]
            logger.info(f"{k:>5.1f} | {r['n_windows_mean']:>10.0f} | "
                       f"{r['micro_f1_mean']:>10.4f} | {r['jaccard_mean']:>10.4f}")

    return result


def _evaluate_dom_k(
    signal_encoder,
    text_encoder,
    dataloader,
    device: str,
    all_attributes: List[str],
    k_fixed: int,
) -> Dict:
    """Evaluate a DOM-k subset."""
    from eval import evaluate_fold

    all_signal_embeddings = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            power = batch['power'].to(device)
            labels = batch['label'].numpy()

            signal_embeddings = signal_encoder(power).cpu().numpy()

            all_signal_embeddings.append(signal_embeddings)
            all_labels.append(labels)

    if not all_signal_embeddings:
        return {'micro_f1': 0, 'jaccard': 0}

    signal_embeddings = np.concatenate(all_signal_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    per_attr_embeddings = text_encoder.encode_text(all_attributes).cpu().numpy()

    results = evaluate_fold(
        signal_embeddings, per_attr_embeddings, labels,
        k_fixed=k_fixed, attributes=all_attributes
    )

    return {
        'micro_f1': results['top_k'].micro_f1,
        'jaccard': results['top_k'].jaccard,
    }


def _aggregate_dom_k_results(
    dom_k_results: Dict[float, List],
    dom_ks: List[float],
) -> Dict:
    """Aggregate DOM-k results."""
    aggregated = {}

    for k in dom_ks:
        results = dom_k_results.get(k, [])
        if not results:
            continue

        f1_values = [r['micro_f1'] for r in results]
        jaccard_values = [r['jaccard'] for r in results]
        n_windows_values = [r['n_windows'] for r in results]

        aggregated[k] = {
            'n_folds': len(results),
            'n_windows_mean': float(np.mean(n_windows_values)),
            'n_windows_total': sum(n_windows_values),
            'micro_f1_mean': float(np.mean(f1_values)),
            'micro_f1_std': float(np.std(f1_values)),
            'jaccard_mean': float(np.mean(jaccard_values)),
            'jaccard_std': float(np.std(jaccard_values)),
        }

    return aggregated
