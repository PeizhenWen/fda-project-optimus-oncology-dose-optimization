# Dose Optimization in Early-Phase Oncology Trials Before and After the Rollout of Project Optimus

Reproducible Python 3.10 and R 4.5.3 difference-in-differences (TWFE), Driscoll–Kraay HAC, interrupted time-series, quantile regression, Kaplan–Meier survival, FDA prescribing-information extraction (146/146 originator oncology NMEs), FDA–EMA posology adjudication (112/112 active EMA pairs), figure-generation scripts, and frozen summary outputs accompanying the study above. All analyses rely exclusively on open-access ClinicalTrials.gov v2, openFDA Drugs@FDA and SPL, DailyMed, Drugs@FDA PDF, and EMA EPAR/SmPC archives.

## Contents

### `code/`
- `code/01_download_full_data.py` — Primary ClinicalTrials.gov v2, openFDA, DailyMed, and EMA data acquisition
- `code/01b_supplement_missing_spl_ema.py` — Supplemental retrieval achieving 146/146 FDA label and 112/112 active EMA SmPC coverage
- `code/02_analyze_p14.py` — Dual-layer statistical pipeline, deterministic held-out audits, 32-specification TWFE multiverse, and 24-check Python–R parity audit
- `code/02b_r_p14_did_quantreg.R` — Independent R 4.5.3 (`fixest 0.14.2`, `quantreg`, `survival`, `sandwich`) econometric and Kaplan–Meier cross-verification
- `code/04_make_figures.py` — Vector PDF figure generation (`Figure 1–3`, `eFigure 1–2`)

### `results/`
- `results/master_results.json` — Master unrounded summary statistics and 24-check Python–R parity audit
- `results/r_p14_exact_stats.json` — Independent R 4.5.3 econometric, weighting, and Kaplan–Meier outputs
- `results/p14_layerA_did_trials.csv` — Trial-level Layer A dataset (`N = 41,971`: 31,010 oncology vs 10,961 non-oncology comparators)
- `results/p14_layerA_baseline_table.csv` — Layer A baseline characteristics and standardized mean differences
- `results/p14_quarterly_its.csv` — 48-quarter (2015 Q1–2026 Q4) longitudinal trajectories
- `results/p14_multiverse_twfe_specs.csv` — Complete 32-specification unified TWFE multiverse table
- `results/p14_validation_400_audit.csv` — Held-out 400-trial NCT-disjoint strict-RDO audit dossier
- `results/p14_layerB_nme_tolerability.csv` — Complete 146-drug originator FDA oncology NME tolerability ledger
- `results/p14_spl_extraction_audit.csv` — Verbatim Section 6 extraction audit snippets and label effective dates
- `results/p14_fda_ema_dose_audit.csv` — Complete 112-pair FDA Section 2 vs EMA SmPC Section 4.2 posology adjudication matrix

### `environment/`
- `environment/manifest_sha256.json` — SHA-256 checksums for all code and frozen result artifacts
- `environment/python_environment.txt` — Locked Python 3.10 package versions
- `environment/r_session_info.txt` — R 4.5.3 session and package versions

## Reproduction

1. Install the Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Run the numbered scripts in `code/` sequentially. Frozen summary outputs matching the published study are provided in `results/`.

## License

Released under the MIT License (see `LICENSE`).
