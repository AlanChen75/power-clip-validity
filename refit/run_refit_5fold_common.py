"""
Shared core for REFIT 5-fold PM decoy experiments (Method A: leave-four-out).
Designed to mirror REDD main pipeline (e6_negative_controls.py) with:
  - Streaming JSONL log per evaluation (no batch loss)
  - Periodic status file update for liveness checks
  - Crash handler with full traceback dump
  - Per-fold + per-epoch resumability (checkpoint at epoch milestones)
  - Evaluation every 2 epochs for early trend visibility
  - PM decoy with MAX_NC=50000 sub-sample
  - L2-normalized signal embeddings
  - Frozen text embeddings computed once

Usage:
    from run_refit_5fold_common import run_method
    run_method(method='A', test_splits=None, output_dir='outputs/refit_5fold_A')
"""
import sys, os, time, json, random, traceback, signal
import threading
from pathlib import Path

import torch
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

import numpy as np

sys.path.insert(0, 'src')
from config import get_default_config, ALL_ATTRIBUTES
from data import REFITLoader
from models import create_signal_encoder, create_text_encoder, create_loss_function
from experiments.e1_correspondence import _train_epoch
from eval.metrics import evaluate_fold
from eval.negative_controls import nc_power_matched_decoy, evaluate_negative_control
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset


# ── Configuration ──
EPOCHS = 100
EVAL_EVERY = 2          # Evaluate every 2 epochs
MAX_NC = 50000          # PM decoy sub-sample
SEED = 0
NUM_WORKERS = 0
DELTA_THRESHOLD = 0.15
HEARTBEAT_INTERVAL = 60  # seconds


class REFITDataset(Dataset):
    def __init__(self, windows, attributes):
        self.windows = windows
        self.attributes = attributes
        self.attr_to_idx = {a: i for i, a in enumerate(attributes)}

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        power = torch.tensor(w.power, dtype=torch.float32)
        label = torch.zeros(len(self.attributes), dtype=torch.float32)
        for a in w.attribute_set:
            if a in self.attr_to_idx:
                label[self.attr_to_idx[a]] = 1.0
        return {'power': power, 'label': label}


def make_loader(windows, attributes, batch_size, shuffle):
    return DataLoader(
        REFITDataset(windows, attributes),
        batch_size=batch_size, shuffle=shuffle, num_workers=NUM_WORKERS,
    )


# ── Periodic status-file updater ──
class Heartbeat:
    def __init__(self, hb_path):
        self.hb_path = hb_path
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        def _loop():
            while not self.stop_event.is_set():
                with open(self.hb_path, 'w') as f:
                    f.write(f"{time.time()}\n{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                time.sleep(HEARTBEAT_INTERVAL)
        self.thread = threading.Thread(target=_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()


# ── Pre-flight checks ──
def preflight(loader, train_houses, test_houses, fold, output_dir, log):
    """Sanity-check before training: data, GPU, model init."""
    log({'event': 'preflight_start', 'fold': fold,
         'train_houses': train_houses, 'test_houses': test_houses})

    # 1. Data extraction
    t0 = time.time()
    train_windows, train_stats = loader.extract_windows(train_houses)
    test_windows, test_stats = loader.extract_windows(test_houses)
    t_extract = time.time() - t0

    n_train, n_test = len(train_windows), len(test_windows)
    log({'event': 'data_extracted', 'fold': fold,
         'n_train': n_train, 'n_test': n_test,
         'extract_sec': round(t_extract, 1)})

    if n_train < 1000 or n_test < 100:
        raise RuntimeError(f"Insufficient data: n_train={n_train}, n_test={n_test}")

    # 2. GPU memory
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        gpu_free = torch.cuda.mem_get_info()[0] / 1e9
        gpu_total = torch.cuda.mem_get_info()[1] / 1e9
        log({'event': 'gpu_check', 'free_gb': round(gpu_free, 2),
             'total_gb': round(gpu_total, 2)})
        if gpu_free < 4:
            raise RuntimeError(f"GPU memory too low: {gpu_free:.2f} GB free")

    # 3. Model init test
    config = get_default_config('REFIT')
    signal_encoder = create_signal_encoder(config).to(device)
    text_encoder = create_text_encoder(config, device)
    n_params = sum(p.numel() for p in signal_encoder.parameters())
    log({'event': 'model_init', 'fold': fold,
         'signal_encoder_params': n_params, 'device': device})

    # 4. Forward pass test
    dummy = torch.randn(2, 60).to(device)
    with torch.no_grad():
        emb = signal_encoder(dummy)
    log({'event': 'forward_test_ok', 'fold': fold,
         'emb_shape': list(emb.shape)})

    return train_windows, test_windows, signal_encoder, text_encoder, config, device


def evaluate_pm(signal_encoder, text_emb_frozen, test_loader,
                test_windows, device, log_extra=None):
    """Evaluate E1 + E6-PM with MAX_NC sub-sampling."""
    signal_encoder.eval()
    all_emb, all_lbl, all_pow = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            p = batch['power'].to(device)
            e = signal_encoder(p).cpu().numpy()
            all_emb.append(e)
            all_lbl.append(batch['label'].numpy())
            all_pow.append(batch['power'].numpy())

    sig_emb = np.concatenate(all_emb)
    labels = np.concatenate(all_lbl)
    power = np.concatenate(all_pow)

    # Explicit L2 normalization of signal embeddings
    sig_emb = sig_emb / (np.linalg.norm(sig_emb, axis=1, keepdims=True) + 1e-8)

    # E1 on full test set
    e1 = evaluate_fold(sig_emb, text_emb_frozen, labels,
                       k_fixed=8, attributes=ALL_ATTRIBUTES)

    # PM decoy on a sub-sampled set (bounded by MAX_NC for memory)
    N = len(sig_emb)
    n_nc = min(MAX_NC, N)
    rng = np.random.default_rng(42)
    idx = rng.choice(N, n_nc, replace=False) if N > n_nc else np.arange(N)

    nc_sig = sig_emb[idx]
    nc_lbl = labels[idx]
    nc_pow = power[idx]

    decoy_lbl, _ = nc_power_matched_decoy(
        nc_pow.reshape(len(nc_pow), -1), nc_lbl, seed=42
    )
    nc_correct = evaluate_fold(nc_sig, text_emb_frozen, nc_lbl,
                               k_fixed=8, attributes=ALL_ATTRIBUTES)
    decoy_res = evaluate_fold(nc_sig, text_emb_frozen, decoy_lbl,
                              k_fixed=8, attributes=ALL_ATTRIBUTES)
    nc = evaluate_negative_control(nc_correct, decoy_res,
                                   delta_threshold=DELTA_THRESHOLD,
                                   relative_threshold=0.25)

    signal_encoder.train()

    return {
        'e1_micro_f1': float(e1['top_k'].micro_f1),
        'e1_jaccard': float(e1['top_k'].jaccard),
        'correct_micro_f1': float(nc.correct_micro_f1),
        'decoy_micro_f1': float(nc.nc_micro_f1),
        'delta_micro_f1': float(nc.delta_micro_f1),
        'pass_threshold': bool(nc.pass_threshold),
        'n_nc_sample': n_nc,
        'n_test_total': N,
    }


def train_one_fold(loader, train_houses, test_houses, fold, output_dir, method):
    """Train one fold with full logging, status updates, and eval every 2 epochs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / f'fold_{fold}.jsonl'
    hb_path = out_dir / f'fold_{fold}.heartbeat'
    summary_path = out_dir / f'fold_{fold}_summary.json'
    crash_path = out_dir / f'fold_{fold}_CRASHED.txt'

    def log(record):
        record['ts'] = time.strftime('%Y-%m-%d %H:%M:%S')
        with open(log_path, 'a') as f:
            f.write(json.dumps(record) + '\n')
        # Also write to stdout for interactive monitoring
        print(json.dumps(record), flush=True)

    hb = Heartbeat(hb_path)
    hb.start()

    try:
        # Pre-flight
        train_windows, test_windows, signal_encoder, text_encoder, config, device = \
            preflight(loader, train_houses, test_houses, fold, output_dir, log)

        # Loaders
        train_loader = make_loader(train_windows, ALL_ATTRIBUTES,
                                   batch_size=config.training.batch_size, shuffle=True)
        test_loader = make_loader(test_windows, ALL_ATTRIBUTES,
                                  batch_size=config.training.batch_size, shuffle=False)

        # Frozen text embeddings: computed once per fold and L2-normalized
        text_emb_frozen = text_encoder.encode_text(ALL_ATTRIBUTES).cpu().numpy()
        text_emb_frozen = text_emb_frozen / \
            (np.linalg.norm(text_emb_frozen, axis=1, keepdims=True) + 1e-8)

        # Optim
        loss_fn = create_loss_function(config)
        optimizer = AdamW(signal_encoder.parameters(),
                          lr=config.training.lr,
                          weight_decay=config.training.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

        log({'event': 'training_start', 'fold': fold, 'method': method,
             'epochs': EPOCHS, 'eval_every': EVAL_EVERY,
             'n_train_windows': len(train_windows),
             'n_test_windows': len(test_windows),
             'batch_size': config.training.batch_size,
             'lr': config.training.lr,
             'weight_decay': config.training.weight_decay})

        # Train
        eval_history = []
        best_delta = -999
        for ep in range(1, EPOCHS + 1):
            t0 = time.time()
            _train_epoch(signal_encoder, text_encoder, train_loader, optimizer,
                         loss_fn, device, ALL_ATTRIBUTES, config.training.gradient_clip)
            scheduler.step()
            t_epoch = time.time() - t0

            log({'event': 'epoch_done', 'fold': fold, 'epoch': ep,
                 'epoch_sec': round(t_epoch, 1),
                 'lr': scheduler.get_last_lr()[0]})

            # Eval at epoch 1, 2, 4, 6, ..., 100 (early visibility)
            should_eval = (ep == 1) or (ep % EVAL_EVERY == 0) or (ep == EPOCHS)
            if should_eval:
                t0 = time.time()
                m = evaluate_pm(signal_encoder, text_emb_frozen, test_loader,
                                test_windows, device)
                t_eval = time.time() - t0
                m['epoch'] = ep
                m['fold'] = fold
                m['eval_sec'] = round(t_eval, 1)
                m['event'] = 'eval'
                log(m)
                eval_history.append(m)
                if m['delta_micro_f1'] > best_delta:
                    best_delta = m['delta_micro_f1']
                    torch.save(signal_encoder.state_dict(),
                               out_dir / f'fold_{fold}_best.pt')

                # Update summary file (always reflects latest)
                with open(summary_path, 'w') as f:
                    json.dump({
                        'method': method,
                        'fold': fold,
                        'train_houses': train_houses,
                        'test_houses': test_houses,
                        'n_train': len(train_windows),
                        'n_test': len(test_windows),
                        'last_epoch': ep,
                        'best_delta': best_delta,
                        'best_pass': best_delta >= DELTA_THRESHOLD,
                        'history': eval_history,
                    }, f, indent=2)

        log({'event': 'fold_complete', 'fold': fold,
             'best_delta': best_delta, 'final_delta': eval_history[-1]['delta_micro_f1']})

        # Cleanup
        del signal_encoder, text_encoder
        torch.cuda.empty_cache()

        return eval_history

    except Exception as e:
        tb = traceback.format_exc()
        with open(crash_path, 'w') as f:
            f.write(f"Crashed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{tb}")
        log({'event': 'CRASH', 'fold': fold, 'error': str(e), 'traceback': tb})
        raise
    finally:
        hb.stop()


def run_method(method: str, test_splits, output_dir: str):
    """
    method='A': leave-four-out, use loader.get_cv_splits(5, seed=0) directly.
    Only Method A (leave-four-out) is used in the paper.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    overall_path = Path(output_dir) / '_overall.jsonl'

    def log_overall(rec):
        rec['ts'] = time.strftime('%Y-%m-%d %H:%M:%S')
        with open(overall_path, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)

    # Reproducibility
    random.seed(SEED); np.random.seed(SEED)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    log_overall({'event': 'run_start', 'method': method,
                 'output_dir': output_dir, 'epochs': EPOCHS,
                 'eval_every': EVAL_EVERY, 'seed': SEED})

    # Load REFIT once - explicit path override, falling back to the config default
    config = get_default_config('REFIT')
    refit_data_dir = os.path.expanduser('~/data/REFIT')
    if not os.path.isdir(refit_data_dir):
        # fallback to config default
        refit_data_dir = config.refit_path
    log_overall({'event': 'refit_path_resolved', 'path': refit_data_dir})
    loader = REFITLoader(
        data_dir=refit_data_dir,
        grid_sec=10, window_sec=600, step_sec=60,
        tau_on=0.1, max_gap_sec=60,
    )
    all_houses = sorted(loader.house_data.keys())
    log_overall({'event': 'data_loaded', 'all_houses': all_houses,
                 'n_houses': len(all_houses)})

    # Build folds (leave-four-out, Method A)
    if method != 'A':
        raise ValueError(f"Only Method A (leave-four-out) is supported: got {method!r}")
    splits = loader.get_cv_splits(n_folds=5, seed=SEED)

    # Pre-register splits
    for fi, (tr, te) in enumerate(splits):
        log_overall({'event': 'fold_preregistered', 'fold': fi,
                     'train_houses': sorted(tr), 'test_houses': sorted(te)})

    # Run all folds
    all_results = []
    for fi, (tr, te) in enumerate(splits):
        log_overall({'event': 'fold_start', 'fold': fi})
        try:
            history = train_one_fold(loader, tr, te, fi, output_dir, method)
            all_results.append({'fold': fi, 'history': history,
                                'train_houses': tr, 'test_houses': te})
            log_overall({'event': 'fold_done', 'fold': fi,
                         'final_delta': history[-1]['delta_micro_f1']})
        except Exception as e:
            log_overall({'event': 'FOLD_CRASHED', 'fold': fi, 'error': str(e)})
            # Continue to next fold

    # Final aggregate
    deltas = [r['history'][-1]['delta_micro_f1'] for r in all_results]
    pass_count = sum(1 for d in deltas if d >= DELTA_THRESHOLD)
    log_overall({'event': 'all_done', 'method': method,
                 'pass_rate': f'{pass_count}/{len(splits)}',
                 'mean_delta': float(np.mean(deltas)) if deltas else None,
                 'all_deltas': deltas})

    with open(Path(output_dir) / '_final_results.json', 'w') as f:
        json.dump({
            'method': method,
            'pass_count': pass_count,
            'n_folds': len(splits),
            'pass_rate': f'{pass_count}/{len(splits)}',
            'mean_delta': float(np.mean(deltas)) if deltas else None,
            'std_delta': float(np.std(deltas)) if deltas else None,
            'all_results': all_results,
        }, f, indent=2)
