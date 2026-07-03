"""
REDD per-house attribute distribution divergence analysis.
Purpose: substantiate Fold 1 (H3) reversal explanation in §5.6.

Output: outputs/redd_per_house_attribute_divergence.json
"""
import sys, os, json
sys.path.insert(0, 'src')
from collections import Counter
import numpy as np

from config import get_default_config, ALL_ATTRIBUTES
from data import REDDLoader

# Path resolution
config = get_default_config('REDD')
redd_path = os.path.expanduser('~/data/REDD')
if not os.path.isdir(redd_path):
    redd_path = config.redd_path
print(f"REDD path: {redd_path}")

loader = REDDLoader(
    data_dir=redd_path,
    grid_sec=10, window_sec=600, step_sec=60,
    tau_on=0.1,
)
houses = sorted(loader.house_data.keys())
print(f"Houses: {houses}")

# Per-house attribute frequencies
per_house = {}
for h in houses:
    windows = loader.extract_windows([h])
    n_total = len(windows)
    attr_counts = Counter()
    for w in windows:
        for a in w.attribute_set:
            attr_counts[a] += 1
    per_house[h] = {
        'n_windows': n_total,
        'attr_freq': {a: float(attr_counts[a]) / n_total if n_total > 0 else 0.0
                      for a in ALL_ATTRIBUTES},
    }
    print(f"  H{h}: {n_total} windows")

# REDD 5-fold leave-one-out (matches the cross-fold attribute-divergence analysis)
folds = [
    {'fold': 0, 'test': [6],     'train': [1, 2, 3, 4, 5]},
    {'fold': 1, 'test': [3],     'train': [1, 2, 4, 5, 6]},  # H3 reversal target
    {'fold': 2, 'test': [2],     'train': [1, 3, 4, 5, 6]},
    {'fold': 3, 'test': [4],     'train': [1, 2, 3, 5, 6]},
    {'fold': 4, 'test': [1, 5],  'train': [2, 3, 4, 6]},
]


def aggregate_freq(houses_list, per_house_data):
    total_n = sum(per_house_data[h]['n_windows'] for h in houses_list)
    if total_n == 0:
        return {a: 0.0 for a in ALL_ATTRIBUTES}, 0
    agg = {}
    for a in ALL_ATTRIBUTES:
        agg[a] = sum(per_house_data[h]['attr_freq'][a] *
                     per_house_data[h]['n_windows']
                     for h in houses_list) / total_n
    return agg, total_n


def js_divergence(p, q):
    p = np.asarray(p, dtype=float) + 1e-12
    q = np.asarray(q, dtype=float) + 1e-12
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))


def total_variation(p, q):
    p = np.asarray(p, dtype=float) + 1e-12
    q = np.asarray(q, dtype=float) + 1e-12
    p = p / p.sum()
    q = q / q.sum()
    return 0.5 * np.sum(np.abs(p - q))


fold_results = []
for fold in folds:
    train_freq, n_train = aggregate_freq(fold['train'], per_house)
    test_freq, n_test = aggregate_freq(fold['test'], per_house)

    train_vec = [train_freq[a] for a in ALL_ATTRIBUTES]
    test_vec = [test_freq[a] for a in ALL_ATTRIBUTES]

    js = js_divergence(train_vec, test_vec)
    tv = total_variation(train_vec, test_vec)

    # Per-attribute shift
    per_attr = {}
    for a in ALL_ATTRIBUTES:
        diff = test_freq[a] - train_freq[a]
        per_attr[a] = {
            'train_freq': float(train_freq[a]),
            'test_freq': float(test_freq[a]),
            'shift': float(diff),
            'abs_shift': float(abs(diff)),
        }

    fold_results.append({
        'fold': fold['fold'],
        'train_houses': fold['train'],
        'test_houses': fold['test'],
        'n_train_windows': n_train,
        'n_test_windows': n_test,
        'js_divergence': float(js),
        'total_variation': float(tv),
        'per_attribute': per_attr,
    })

# Output
out = {
    'per_house': {str(h): per_house[h] for h in houses},
    'fold_divergence': fold_results,
}

os.makedirs('outputs', exist_ok=True)
out_path = 'outputs/redd_per_house_attribute_divergence.json'
with open(out_path, 'w') as f:
    json.dump(out, f, indent=2)

# Summary table
print("\n" + "=" * 100)
print(f"{'Fold':>4} | {'Test':>10} | {'JS':>8} | {'TV':>8} | {'Top 3 shifted attrs (test - train)':<60}")
print("=" * 100)
for fd in fold_results:
    top = sorted(fd['per_attribute'].items(),
                 key=lambda x: x[1]['abs_shift'], reverse=True)[:3]
    top_str = ", ".join([f"{a}: {d['shift']:+.3f}" for a, d in top])
    print(f"{fd['fold']:>4} | {str(fd['test_houses']):>10} | "
          f"{fd['js_divergence']:>8.4f} | {fd['total_variation']:>8.4f} | {top_str}")

print(f"\nSaved to {out_path}")
