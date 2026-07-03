# Power-CLIP / CSS Measurement — `src` package

Core experiment framework for the semantic measurement-validity protocol.
See the top-level `README.md` for installation, the section-to-code mapping, and run commands.

## Package structure

```
config.py            ExperimentConfig (model / data / training / split settings)
data/                redd_loader.py, refit_loader.py
models/              signal_encoder.py (HTF-CNN), text_encoder.py (CLIP), loss.py (InfoNCE)
eval/                metrics.py, negative_controls.py, prior_baseline.py
experiments/         e1_correspondence, e2_reproducibility, e4_granularity,
                     e6_negative_controls, e9_shift, e10_purity, orchestrator
contracts/           data / eval / validation contracts
utils/               logging
run_experiments.py   CLI entry point (per-experiment)
run.py, run_e9_analysis.py, run_e7b_alternative_reference.py
```

## Datasets

REDD and REFIT are public third-party datasets; set their local paths in `config.py`.
See the top-level `README.md` for sources and citations.
