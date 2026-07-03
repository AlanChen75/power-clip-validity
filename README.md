# Power-CLIP: Semantic Measurement Validity for NILM — Reproducibility Code

> **Note on URLs in the paper.** The published Data Availability statement lists
> `https://anonymous.4open.science/r/power-clip-validity` as a review-time
> anonymous mirror. This GitHub repository is the canonical, permanent location
> of the code accompanying the paper
> ([DOI 10.1016/j.measurement.2026.122394](https://doi.org/10.1016/j.measurement.2026.122394)).
> The anonymous mirror redirects here after its expiry.

Code accompanying *"Semantic Measurement Validity in Non-Intrusive Load Monitoring via
Sub-metered Appliance-Channel Traces: Granularity Boundaries and Failure Conditions"*
(Measurement, 2026, vol. 286, art. 122394). It implements the falsifiable validity-test
protocol: train/test split generation, the Component-Level Semantic Space (CSS) contrastive
model, the power-matched (PM) decoy negative control, reproducibility / granularity /
distribution-shift diagnostics, and the REFIT cross-dataset protocol-portability check.

This is the framework that produced the reported results.

## Layout

```
src/                       experiment framework + entry points
  config.py                ExperimentConfig (ViT-B-32, 512-dim, batch 256, seeds [0,1,2], 600s/60s window)
  data/                    redd_loader.py, refit_loader.py
  models/                  signal_encoder.py (HTF-CNN), text_encoder.py (CLIP), loss.py
  eval/                    metrics.py, negative_controls.py (nc_power_matched_decoy), prior_baseline.py
  experiments/             e1_correspondence, e2_reproducibility, e4_granularity,
                           e6_negative_controls, e9_shift, e10_purity, orchestrator
  contracts/               data / eval / validation contracts
  utils/                   logging
  run_experiments.py       CLI entry point (per-experiment)
  run.py, run_e9_analysis.py, run_e7b_alternative_reference.py
configs/                   attribute_taxonomy*.yml, device_thresholds.yml, model_spec.yml, compute_estimate.yml
refit/                     R1 supplement (Appendix I): REFIT 5-fold PM decoy + attribute divergence
  run_refit_5fold_common.py, run_refit_5fold_leave4.py (Method A),
  analyze_redd_attribute_divergence.py, refit_house_audit.py
```

## Data

Both datasets are publicly available third-party datasets and are **not redistributed**
in this repository. Obtain them from their official sources below and set the local paths
in `src/config.py` (`redd_path`, `refit_path`).

- **REDD** — Reference Energy Disaggregation Data Set. Source: http://redd.csail.mit.edu/
  Cite: J. Z. Kolter and M. J. Johnson, "REDD: A Public Data Set for Energy Disaggregation
  Research," in *Workshop on Data Mining Applications in Sustainability (SustKDD)*, 2011.

- **REFIT** — REFIT Electrical Load Measurements (used in Appendix I). Source: the dataset's
  *Scientific Data* record, DOI: https://doi.org/10.1038/sdata.2016.122
  Cite: D. Murray, L. Stankovic, and V. Stankovic, "An electrical load measurements dataset
  of United Kingdom households from a two-year longitudinal study," *Scientific Data*, vol. 4,
  160122, 2017.

This repository ships the split-generation and preprocessing code, so all reported splits
are regenerable from the raw public data; no raw measurements are bundled.

## Run (REDD experiments)

```bash
pip install -r requirements.txt
python -m src.run_experiments --experiment E1 --dataset REDD     # correspondence
python -m src.run_experiments --experiment E6 --dataset REDD     # PM decoy negative control
python -m src.run_experiments --experiment E2 --dataset REDD     # reproducibility (seeds 0,1,2)
python -m src.run_experiments --experiment E4 --dataset REDD     # granularity (L1/L2/L1+L2)
python -m src.run_experiments --experiment E9 --dataset REDD     # distribution shift
```

## REFIT (Appendix I)

The `refit/` drivers import the `src/` package (run with `src/` on `PYTHONPATH`):

```bash
PYTHONPATH=src python refit/run_refit_5fold_leave4.py      # Method A leave-four-out PM decoy
PYTHONPATH=src python refit/analyze_redd_attribute_divergence.py
```

## Section mapping

| Paper element | Code |
|---|---|
| §3 protocol / paper split | src/data/redd_loader.py, src/config.py |
| §5.3 E5/E6-PM decoy (Δ=0.4367) | src/eval/negative_controls.py, src/experiments/e6_negative_controls.py |
| §5.4 granularity (L1/L2) | src/experiments/e4_granularity.py + configs/attribute_taxonomy*.yml |
| §5.x reproducibility (seeds) | src/experiments/e2_reproducibility.py |
| §5.6 / E9 distribution shift | src/experiments/e9_shift.py, src/run_e9_analysis.py |
| §5.5 / E8 purity gate (DOM-k) | src/experiments/e10_purity.py |
| Appendix §I REFIT | refit/*.py |
