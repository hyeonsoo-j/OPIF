# OPIF — Operational Post-Peak Irradiance Forecaster for Solar Flares

Code for the manuscript:

> H. Jeon and J. Jung, *OPIF: Operational Post-Peak Irradiance Forecaster for Solar Flares Using Inputs Available at Issue Time*,
> submitted to *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS)* (2026).

The study builds on the benchmark of **Kim et al. (2026)**, *Benchmarking deep learning models for real-time prediction of
post-peak solar flare irradiance using FISM2 data*, Space Weather, doi:10.1029/2026SW005183, and on their data package
(Zenodo doi:10.5281/zenodo.21400071). Their task: from the 60 minutes of 0.1–0.8 nm X-ray irradiance before the flare peak,
forecast the FISM2 irradiance in four bands (0.1–0.8, 9.0–9.9, 13.0–13.9, 30.0–30.9 nm) for the 180 minutes after the peak.

This repository re-builds that benchmark from public data and re-designs it for near-real-time operations (synced through `patch_v30`):

| step | what the code does | where |
|---|---|---|
| data | M/X flares 2003–2023 (1,606) and Solar Cycle 25 forward flares 2023–2026 (1,734) from public FISM2 (LASP LISIRD), NOAA GOES XRS, NRCan F10.7, and HEK SWPC | `scripts/download/`, `src/data/` |
| models | FCN / GRU / LSTM / RNN / Transformer with global z-score scaling (`GRU-z`, `FCN-z`), 5-seed ensembles, and Kim et al. baseline architectures (`PAPER-FISM`, `PAPER-GOES`) | `src/models/`, `src/experiments/`, `configs/` |
| scale converter | GOES XRS-A/B input with a learned 39,740-parameter Residual FCN GOES→FISM2 scale converter (0.03 ms inference) vs linear converter | `src/data/pool.py`, `src/models/converter.py`, `scripts/converter_refit/` |
| Solar Level Anchor (SLA) | Static issue-time background context (`log10` prior-day F10.7 + `log10` 24-h GOES XRS-B median) fused across sequential and FCN models (P14, P16, ablation P18) | `configs/p14_context.yaml`, `run.py` (`FISM_CONTEXT_INPUTS`), `scripts/add_f107_lisird.py`, `notebooks/p14_analysis.py`, `p16_posthoc.py` |
| issue & consecutive rules | Continuous armed peak detector (+2 min first issue, 2-year continuous stream audit), +10 min single X-ray re-issue, and next-declaration replacement for consecutive flares (P4, P7–P9, P13, P15, X4) | `notebooks/peak_detector.py`, `detector_analysis.py`, `stitch_analysis.py`, `p15_superposition.py`, `scripts/build_goes_next.py` |
| uncertainty | Split-conformal 90 % prediction intervals calibrated on 122 validation flares | `notebooks/split_conformal_full.py`, `notebooks/analyze_p7_p8.py` |
| forward & satellite validation | Frozen Cycle-25 confirmation (1,734 flares; 905 isolated), GOES-R EUVS He II 30.4 nm & SDO/EVE independent observation checks (`X1–X13`, `X6`, `X6b`, `X6L`, `X1c`, `X30`) | `scripts/x_*.py`, `notebooks/x_*.py`, `notebooks/p23_forward_analysis.py`, `deploy/server/18–25_*.sh` |
| statistics | Hierarchical bootstrap over flares and training seeds (10,000 resamples), Holm step-down correction | `notebooks/replicate_tests.py`, `notebooks/stitch_analysis.py` |
| figures (IEEE JSTARS) | Publication figure generator and TikZ sources for all 16 IEEE JSTARS main-text figures | `notebooks/tgrs_figures/draw_tgrs_plots_v1.py`, `v16_style.py`, `tikz/*.tex` |

> **Important note on SDO/EVE eclipse filtering (`X6` vs `X6b`):** `scripts/x_fetch_euv.py` and `notebooks/x_euv_analysis.py` (`X6`) do not filter Earth-eclipse minutes on SDO/EVE (`T059`, `V00554`). All manuscript SDO/EVE numbers use the eclipse-filtered `X6b` analysis in `notebooks/x_euv_level.py` (`results_x29/x6b_*.csv`).

Every experiment was specified with its decision criterion before running: see [`docs/decisions.md`](docs/decisions.md) (including `decisions_append_x24.md`–`x30.md`). Script index: [`notebooks/README.md`](notebooks/README.md), [`scripts/README.md`](scripts/README.md).

## Installation

```bash
git clone https://github.com/hyeonsoo-j/OPIF.git && cd OPIF
python3 -m pip install -r requirements.txt        # Python >= 3.10 (tested versions: docs/env.md)
```

Training runs on a GPU (`FISM_REQUIRE_GPU=1` in `deploy/server/env.sh`; set `FISM_REQUIRE_GPU=0` only for small unit tests).

## Data

No data are stored in the repository; everything is downloaded from public archives (see [`data/README.md`](data/README.md)).

```bash
# 1. Kim et al. (2026) 96 test flares (from doi:10.5281/zenodo.21400071)
python scripts/zenodo_xy_from_package.py external/zenodo/raw/2_evaluation/3_evaluation/all_model_predictions_same_ytrue.npz

# 2. Public FISM2 + GOES XRS + F10.7 for M/X flares 2003-2023 and Cycle-25 forward set
python scripts/download/run_all.py --stage test --limit 3     # smoke test
python scripts/download/run_all.py --stage all                # -> data/processed/events_latis.npz
python scripts/build_goes_post.py                             # post-peak GOES windows
```

## Running the experiments

Server runners in `deploy/server/` reproduce all experiments (`1_setup.sh`–`18_stageA.sh` for `P1–P21`, and `19_run_extra.sh`–`25_run_figtables.sh` for `X1–X13`, `X6/X6b/X6L`, `X1c`, `X30`).
In multi-experiment analysis scripts, `--orig` points to the baseline repository copy (without SLA context) and `--ctx` points to the operational copy run with `FISM_CONTEXT_INPUTS=f107_log,bg_goes_b_24h`. Results are written to `results/` (ignored by git).

## Figures

All 16 IEEE JSTARS figures (9 quantitative Matplotlib PDFs + 7 TikZ diagrams) are generated by `notebooks/tgrs_figures/draw_tgrs_plots_v1.py` with shared styling in `notebooks/tgrs_figures/v16_style.py` and TikZ sources in `notebooks/tgrs_figures/tikz/`.

## What is not included

Early browser-scraping utilities (`scripts/browser/`, `scripts/decode_fism_dataset.py`), superseded AGU draft figure scripts (`paper1_figures_v6..v14.py`, `sf_colors_v2.py`), and large binary data/results directories (`data/`, `results/`, `logs/`, `figures/`) are excluded from git; large prediction arrays and summary tables are distributed via Zenodo (https://doi.org/10.5281/zenodo.25478259).

## Tests

```bash
FISM_REQUIRE_GPU=0 python -m pytest -q tests/test_x_extra.py tests/test_x_more.py tests/test_x_gain.py tests/test_x_euv.py tests/test_x_euv_level.py tests/test_x_fig_tables.py
```

## Citation

Please cite the paper (reference to be added on publication), this software (`CITATION.cff`; software: doi:10.5281/zenodo.25477651; dataset: doi:10.5281/zenodo.25478259), Kim et al. (2026), and the public data sources: FISM2 (Chamberlin et al., 2020; LASP LISIRD), NOAA GOES XRS/EUVS (NOAA NCEI), daily F10.7 (Space Weather Canada / LISIRD), and HEK SWPC.

## License

Code: MIT ([`LICENSE`](LICENSE)). Underlying public datasets remain under the terms of their respective providers.
