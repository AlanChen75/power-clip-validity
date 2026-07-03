"""
experiments/e4_granularity.py - E4 Granularity Validity
Power-CLIP / CSS Measurement Paper

Implements experiment E4:
- Compare semantic levels: L1/L2/L1+L2
- Metrics: micro-F1 + Jaccard + macro-F1
- Output: granularity comparison table to determine the measurable granularity limit

Logic:
1. Load the E1-trained signal encoder checkpoint
2. For each granularity:
   a. Generate the attribute subset for that granularity
   b. Re-encode text embeddings using only attributes at that granularity
   c. Remap labels using only attributes at that granularity
   d. Compute micro-F1, macro-F1, and Jaccard
3. Output comparison results
"""

import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
import json

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import ExperimentConfig, DEVICE_ATTRIBUTES, ALL_ATTRIBUTES
from contracts.eval import ExperimentResult

logger = logging.getLogger(__name__)

# Granularity definitions
GRANULARITY_ATTRS = {
    'L1': {
        'fridge': ['func:cooling', 'mode:compressor', 'energy:low'],
        'microwave': ['func:heating', 'mode:resistive', 'energy:high_peak'],
        'dish_washer': ['func:washing', 'mode:motor', 'mode:pump', 'energy:mid'],
        'washer_dryer': ['func:washing', 'func:drying', 'mode:motor', 'energy:mid'],
    },
    'L2': {
        'fridge': ['pattern:cyclic', 'pattern:steady_base'],
        'microwave': ['pattern:impulsive', 'pattern:short_burst'],
        'dish_washer': ['pattern:multi_stage', 'pattern:intermittent', 'pattern:long_cycle'],
        'washer_dryer': ['pattern:multi_stage', 'pattern:intermittent', 'pattern:long_cycle'],
    },
    'L1+L2': {},  # Combined (will be computed)
}


def get_attributes_for_granularity(granularity: str) -> List[str]:
    """Get the attribute list for a specific granularity."""
    if granularity == 'L1+L2':
        # Merge L1 and L2
        attrs = set()
        for device_attrs in GRANULARITY_ATTRS['L1'].values():
            attrs.update(device_attrs)
        for device_attrs in GRANULARITY_ATTRS['L2'].values():
            attrs.update(device_attrs)
        return sorted(list(attrs))

    elif granularity in GRANULARITY_ATTRS:
        attrs = set()
        for device_attrs in GRANULARITY_ATTRS[granularity].values():
            attrs.update(device_attrs)
        return sorted(list(attrs))

    else:
        raise ValueError(f"Unknown granularity: {granularity}")


def remap_labels_to_granularity(
    original_labels: np.ndarray,
    original_attrs: List[str],
    target_attrs: List[str],
) -> np.ndarray:
    """
    Remap labels from original attribute set to target granularity subset

    Args:
        original_labels: (N, n_original) binary labels
        original_attrs: List of original attribute names
        target_attrs: List of target attribute names (subset)

    Returns:
        (N, n_target) remapped binary labels
    """
    n_samples = original_labels.shape[0]
    n_target = len(target_attrs)
    remapped = np.zeros((n_samples, n_target), dtype=original_labels.dtype)

    # Build mapping
    for j, target_attr in enumerate(target_attrs):
        if target_attr in original_attrs:
            orig_idx = original_attrs.index(target_attr)
            remapped[:, j] = original_labels[:, orig_idx]

    return remapped


def compute_granularity_metrics(
    signal_embeddings: np.ndarray,
    text_embeddings: np.ndarray,
    labels: np.ndarray,
    k_fixed: int = None,
) -> Dict:
    """
    Compute metrics for a specific granularity

    Args:
        signal_embeddings: (N, D) signal embeddings
        text_embeddings: (n_attrs, D) text embeddings for this granularity
        labels: (N, n_attrs) binary labels for this granularity
        k_fixed: Fixed k for top-k prediction (None = use attribute count)

    Returns:
        Dict with micro_f1, macro_f1, jaccard, precision, recall
    """
    n_samples, n_attrs = labels.shape

    if k_fixed is None:
        # Use average number of active attributes per sample
        k_fixed = max(1, int(np.mean(labels.sum(axis=1))))

    # Compute similarities
    similarities = signal_embeddings @ text_embeddings.T  # (N, n_attrs)

    # Top-k predictions
    predictions = np.zeros_like(labels)
    for i in range(n_samples):
        top_k = min(k_fixed, n_attrs)
        top_indices = np.argsort(similarities[i])[-top_k:]
        predictions[i, top_indices] = 1

    # Compute metrics
    # Sample-level micro-F1 and Jaccard
    sample_f1s = []
    sample_jaccards = []

    for i in range(n_samples):
        pred_set = set(np.where(predictions[i] > 0)[0])
        label_set = set(np.where(labels[i] > 0)[0])

        intersection = pred_set & label_set
        union = pred_set | label_set

        # Jaccard
        jaccard = len(intersection) / len(union) if len(union) > 0 else 1.0
        sample_jaccards.append(jaccard)

        # F1
        if len(pred_set) + len(label_set) > 0:
            precision = len(intersection) / len(pred_set) if len(pred_set) > 0 else 0
            recall = len(intersection) / len(label_set) if len(label_set) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        else:
            f1 = 1.0
        sample_f1s.append(f1)

    micro_f1 = np.mean(sample_f1s)
    jaccard = np.mean(sample_jaccards)

    # Macro-F1 (per-attribute)
    attr_f1s = []
    for j in range(n_attrs):
        tp = np.sum((predictions[:, j] == 1) & (labels[:, j] == 1))
        fp = np.sum((predictions[:, j] == 1) & (labels[:, j] == 0))
        fn = np.sum((predictions[:, j] == 0) & (labels[:, j] == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        attr_f1s.append(f1)

    macro_f1 = np.mean(attr_f1s)

    # Overall precision/recall
    total_tp = np.sum((predictions == 1) & (labels == 1))
    total_fp = np.sum((predictions == 1) & (labels == 0))
    total_fn = np.sum((predictions == 0) & (labels == 1))

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0

    return {
        'micro_f1': float(micro_f1),
        'macro_f1': float(macro_f1),
        'jaccard': float(jaccard),
        'precision': float(precision),
        'recall': float(recall),
        'k_used': k_fixed,
        'n_samples': n_samples,
        'n_attrs': n_attrs,
        'per_attribute_f1': {f'attr_{j}': f1 for j, f1 in enumerate(attr_f1s)},
    }


def run_e4_granularity(
    config: ExperimentConfig,
    dataset: str,
    granularities: List[str],
    result: ExperimentResult,
    output_dir: Path,
    checkpoint_path: Path = None,
    fixed_split: str = None,
) -> ExperimentResult:
    """
    Run E4: Granularity Validity.

    Args:
        config: Experiment configuration
        dataset: Dataset name
        granularities: Granularity list ['L1', 'L2', 'L1+L2']
        result: Result container
        output_dir: Output directory
        checkpoint_path: Optional E1 checkpoint path; retrain if omitted
        fixed_split: Fixed split mode ('paper' for H1-2 train, H3-6 test)

    Returns:
        Updated ExperimentResult
    """
    from data import REDDLoader, REFITLoader, PowerCLIPDataset, create_dataloader
    from models import create_signal_encoder, create_text_encoder
    from eval import evaluate_fold

    logger.info(f"Running E4 with granularities: {granularities}")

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

    granularity_results = {}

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

        logger.info(f"  Train: {len(train_windows)} windows")
        logger.info(f"  Test: {len(test_windows)} windows")

        # Create models
        signal_encoder = create_signal_encoder(config).to(device)
        text_encoder = create_text_encoder(config, device)

        # Load or train the signal encoder
        if checkpoint_path and checkpoint_path.exists():
            logger.info(f"  Loading checkpoint from {checkpoint_path}")
            state = torch.load(checkpoint_path, map_location=device)
            signal_encoder.load_state_dict(state['model_state_dict'])
        else:
            logger.info("  Training signal encoder...")
            # Use E1 training logic
            from .e1_correspondence import _train_epoch
            from models import create_loss_function
            from torch.optim import AdamW
            from torch.optim.lr_scheduler import CosineAnnealingLR

            train_loader = create_dataloader(
                train_windows, ALL_ATTRIBUTES,
                batch_size=config.training.batch_size, shuffle=True
            )

            loss_fn = create_loss_function(config)
            optimizer = AdamW(
                signal_encoder.parameters(),
                lr=config.training.lr,
                weight_decay=config.training.weight_decay
            )
            scheduler = CosineAnnealingLR(
                optimizer, T_max=config.training.epochs, eta_min=1e-6
            )

            for epoch in range(config.training.epochs):
                _train_epoch(
                    signal_encoder, text_encoder, train_loader, optimizer,
                    loss_fn, device, ALL_ATTRIBUTES, config.training.gradient_clip
                )
                scheduler.step()
                if (epoch + 1) % 20 == 0:
                    logger.info(f"    Epoch {epoch+1}/{config.training.epochs}")

        # Extract signal embeddings
        signal_encoder.eval()
        test_loader = create_dataloader(
            test_windows, ALL_ATTRIBUTES,
            batch_size=config.training.batch_size, shuffle=False
        )

        all_signal_embeddings = []
        all_labels_full = []

        with torch.no_grad():
            for batch in test_loader:
                power = batch['power'].to(device)
                labels = batch['label'].numpy()

                signal_emb = signal_encoder(power).cpu().numpy()
                all_signal_embeddings.append(signal_emb)
                all_labels_full.append(labels)

        signal_embeddings = np.concatenate(all_signal_embeddings, axis=0)
        labels_full = np.concatenate(all_labels_full, axis=0)

        # Compute metrics for each granularity
        for gran in granularities:
            logger.info(f"\n  Evaluating granularity: {gran}")

            gran_attrs = get_attributes_for_granularity(gran)
            logger.info(f"    Attributes ({len(gran_attrs)}): {gran_attrs[:3]}...")

            # Re-encode text embeddings
            gran_text_emb = text_encoder.encode_text(gran_attrs).cpu().numpy()

            # Remap labels
            gran_labels = remap_labels_to_granularity(
                labels_full, ALL_ATTRIBUTES, gran_attrs
            )

            # Compute an appropriate k
            avg_active = np.mean(gran_labels.sum(axis=1))
            k_fixed = max(1, min(int(avg_active * 1.5), len(gran_attrs)))
            logger.info(f"    Avg active attrs: {avg_active:.1f}, k_fixed: {k_fixed}")

            # Compute metrics
            metrics = compute_granularity_metrics(
                signal_embeddings, gran_text_emb, gran_labels, k_fixed
            )

            logger.info(f"    micro-F1: {metrics['micro_f1']:.4f}")
            logger.info(f"    macro-F1: {metrics['macro_f1']:.4f}")
            logger.info(f"    Jaccard:  {metrics['jaccard']:.4f}")

            # Store results
            if gran not in granularity_results:
                granularity_results[gran] = {
                    'n_attributes': len(gran_attrs),
                    'attributes': gran_attrs,
                    'fold_results': [],
                }

            granularity_results[gran]['fold_results'].append({
                'fold_id': fold_id,
                **metrics
            })

        # Cleanup
        del signal_encoder, text_encoder
        torch.cuda.empty_cache()

    # Aggregate results
    for gran in granularities:
        fold_results = granularity_results[gran]['fold_results']
        n_folds = len(fold_results)

        micro_f1s = [r['micro_f1'] for r in fold_results]
        macro_f1s = [r['macro_f1'] for r in fold_results]
        jaccards = [r['jaccard'] for r in fold_results]

        granularity_results[gran]['aggregated'] = {
            'micro_f1_mean': float(np.mean(micro_f1s)),
            'micro_f1_std': float(np.std(micro_f1s)),
            'macro_f1_mean': float(np.mean(macro_f1s)),
            'macro_f1_std': float(np.std(macro_f1s)),
            'jaccard_mean': float(np.mean(jaccards)),
            'jaccard_std': float(np.std(jaccards)),
            'n_folds': n_folds,
        }

    result.granularity_results = granularity_results

    # Find the best granularity
    best_gran = max(
        granularities,
        key=lambda g: granularity_results[g]['aggregated']['micro_f1_mean']
    )
    result.aggregated['best_granularity'] = best_gran

    # Generate analysis summary
    analysis = []
    for gran in granularities:
        agg = granularity_results[gran]['aggregated']
        analysis.append(
            f"{gran}: micro-F1={agg['micro_f1_mean']:.3f}±{agg['micro_f1_std']:.3f}, "
            f"macro-F1={agg['macro_f1_mean']:.3f}"
        )
    result.aggregated['granularity_analysis'] = "; ".join(analysis)

    # Print summary
    logger.info("\n" + "="*50)
    logger.info("E4 GRANULARITY SUMMARY")
    logger.info("="*50)
    for gran in granularities:
        agg = granularity_results[gran]['aggregated']
        logger.info(f"{gran} ({granularity_results[gran]['n_attributes']} attrs):")
        logger.info(f"  micro-F1: {agg['micro_f1_mean']:.4f} ± {agg['micro_f1_std']:.4f}")
        logger.info(f"  macro-F1: {agg['macro_f1_mean']:.4f} ± {agg['macro_f1_std']:.4f}")
        logger.info(f"  Jaccard:  {agg['jaccard_mean']:.4f} ± {agg['jaccard_std']:.4f}")
    logger.info(f"\nBest granularity: {best_gran}")

    # Save results
    output_file = output_dir / 'e4_granularity_results.json'
    with open(output_file, 'w') as f:
        json.dump(granularity_results, f, indent=2)
    logger.info(f"\nResults saved to {output_file}")

    return result
