#!/usr/bin/env python3
"""
Method A: REFIT 5-fold leave-four-out (16:4) PM decoy
Output: outputs/refit_5fold_A/

Setting:
  - 5 folds via loader.get_cv_splits(n_folds=5, seed=0)
  - 16 train / 4 test per fold
  - Train ratio 80:20 (closest to REDD 5:1 = 83:17)
  - 100 epochs, single seed=0
  - Eval every 2 epochs (early trend visibility)
  - PM decoy with MAX_NC=50000 sub-sample
"""
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, '.')
from run_refit_5fold_common import run_method

if __name__ == '__main__':
    run_method(method='A', test_splits=None, output_dir='outputs/refit_5fold_A')
