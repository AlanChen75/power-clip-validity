"""
REFIT 20-house data quality audit.
Purpose: identify houses to exclude before running 5-fold cross-house PM decoy.
"""
import sys, json
sys.path.insert(0, 'src')
from config import get_default_config, ALL_ATTRIBUTES, DEVICE_ATTRIBUTES
from data import REFITLoader

config = get_default_config('REFIT')
loader = REFITLoader(
    data_dir=config.refit_path,
    grid_sec=10, window_sec=600, step_sec=60,
    tau_on=0.1, max_gap_sec=60,
)
houses = sorted(loader.house_data.keys())

devices = ['fridge', 'microwave', 'dish_washer', 'washer_dryer']
report = []

print(f'\n{"="*100}')
print(f"{'House':>5} | {'n_samples':>10} | {'n_windows':>9} | {'active%':>7} | "
      f"{'fridge':>7} | {'microwv':>7} | {'dishwsh':>7} | {'washdry':>7} | {'verdict':>10}")
print(f'{"="*100}')

for h in houses:
    n_samples = len(loader.house_data[h])
    windows, stats = loader.extract_windows([h])
    n_windows = len(windows)

    device_counts = {d: 0 for d in devices}
    for w in windows:
        for d in w.active_devices:
            if d in device_counts:
                device_counts[d] += 1

    pct = {d: 100*c/n_windows if n_windows>0 else 0 for d, c in device_counts.items()}
    zero_devs = [d for d, c in device_counts.items() if c == 0]

    if n_windows < 500:
        verdict = "EXCLUDE-SMALL"
    elif len(zero_devs) >= 2:
        verdict = "EXCLUDE-COVERAGE"
    elif len(zero_devs) == 1:
        verdict = "BORDERLINE"
    else:
        verdict = "OK"

    print(f"H{h:>3}  | {n_samples:>10} | {n_windows:>9} | "
          f"{100*n_windows/(stats.get('total_windows',1) or 1):>6.1f}% | "
          f"{pct['fridge']:>6.1f}% | {pct['microwave']:>6.1f}% | "
          f"{pct['dish_washer']:>6.1f}% | {pct['washer_dryer']:>6.1f}% | {verdict:>10}")

    report.append({
        'house': h,
        'n_samples': n_samples,
        'n_windows': n_windows,
        'device_counts': device_counts,
        'device_pct': {d: round(p, 2) for d, p in pct.items()},
        'zero_devices': zero_devs,
        'verdict': verdict,
    })

print(f'{"="*100}\n')

ok_houses = [r['house'] for r in report if r['verdict'] == 'OK']
borderline = [r['house'] for r in report if r['verdict'] == 'BORDERLINE']
excluded = [r['house'] for r in report if r['verdict'].startswith('EXCLUDE')]

print(f"OK houses ({len(ok_houses)}): {ok_houses}")
print(f"Borderline ({len(borderline)}): {borderline}")
print(f"Excluded ({len(excluded)}): {excluded}")

with open('outputs/refit_house_audit.json', 'w') as f:
    json.dump({
        'all_houses': houses,
        'ok_houses': ok_houses,
        'borderline_houses': borderline,
        'excluded_houses': excluded,
        'detail': report,
    }, f, indent=2)
print("\nSaved to outputs/refit_house_audit.json")
