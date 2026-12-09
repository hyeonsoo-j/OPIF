# notebooks/ — analysis, check and figure scripts

Every script is a plain Python program (no Jupyter). The experiment IDs refer to the dated entries of
[`docs/decisions.md`](../docs/decisions.md), where the design and the decision rule of each experiment were written before it ran.
None of these scripts trains a forecast model; training is done by `run.py` / `scripts/tune_optuna.py` (see `deploy/server/`).

## Paper-1 analyses (operational OPIF), in chronological order

| script | experiment | what it computes | main output |
|---|---|---|---|
| `analyze_full_server.py` | full protocol (2026-11-05..11) | reproduction and ledger tables of the paper-setting server runs | `results/full_server/*` |
| `replicate_tests.py` | 2026-11-11 | hierarchical bootstrap over flares and training replicates for every comparison; seed variability | `ledger_hboot.csv`, `paper1_inputs_hboot.csv`, ... |
| `analyze_paper1.py` | P1–P6 (2026-11-09) | input variants (GOES direct, linear / FCN converter), delayed issue, tables of the paper | `paper1_*.csv` |
| `peak_detector.py` | P4, P4b, P4c | online peak detector on the GOES XRS-B stream (first-declaration and armed rules), exported streams | `peak_detector*_v3.csv`, `peak_detector_streams.npz` |
| `detector_analysis.py` | P4c (2026-11-12) | the three detector rules re-scored from the exported streams | `peak_detector_rules.csv` |
| `split_conformal_full.py` | P5 | split-conformal 90 % intervals calibrated on the validation flares | `conformal_*.csv`, interval arrays |
| `analyze_p7_p8.py` | P7, P8, recalibration, re-issue (2026-11-12) | delayed issue with real-time inputs, flares outside the isolation rule, interval recalibration, re-issue at the next declaration | `paper1_p7*.csv`, `paper1_p8*.csv` |
| `analyze_rise_xclass.py` | 2026-11-19 | forecast ended at the onset of the next rise; X-class intervals | `paper1_onset*.csv`, `paper1_xclass*.csv` |
| `analyze_p9.py` | P9 | training with the flares outside the isolation rule | `paper1_p9*.csv` |
| `analyze_p11.py` | P11 | forecasts from the operational (archived real-time) GOES input | `paper1_p11*.csv` |
| `control1_analysis.py` | control experiment 1 (2026-11-25) | GOES vs FISM2 input with the same train / validation assignment | `control1*.csv` |
| `si_*.py` | internal-review analyses (2026-11-25) | supplementary diagnostic tables (validation flares, level / shape, ridge baseline, window minimum, detector threshold, absorption scale) | printed / summary tables |
| `drap_vs_kim.py`, `apply_drap.py` | 2026-11-27 | exploratory 10 MHz HF D-RAP absorption comparison (uses `src/eval/drap.py`; omitted from final TGRS main text) | `paper1_drap_kim_*.csv` |
| `stitch_analysis.py`, `stitch_posthoc.py` | P13 (2026-11-27) | stitched replacement on consecutive flares; provides shared `mape_ev`, `hboot_paired`, `hboot_indep`, `holm` helpers | `paper1_p13_*.csv` |
| `p14_analysis.py` | P14 (2026-11-29) | Solar Level Anchor (F10.7 + 24-h XRS-B background) vs none | `paper1_p14_context.csv` |
| `p16_posthoc.py` | P16 (2026-11-29) | OPIF with SLA vs Kim setting; level / shape split | `p16_posthoc.csv` |
| `p15_superposition.py` | P15 (2026-11-30) | superposition re-issue vs replacement (not replicated on Cycle-25 forward flares; replacement retained) | `paper1_p15_*.csv` |
| `p23_forward_analysis.py`, `p23_posthoc_fism2.py` | P17, P18, P21 (2026-11-30) | forward test on Solar Cycle 25 flares, single-component SLA ablation, Optuna re-tuning, FISM2 defect separation | `p23_stageB_*.csv` |
| `x_extra_analysis.py` | X1–X5 (`patch_v24`–`v25`, 2026-12-01) | Cycle-25 OPIF vs PAPER-GOES baseline, GOES XRS-B direct scoring, satellite-generation check, consecutive replacement, +20/+30 min re-issue | `results_x24/*` |
| `x_more_analysis.py` | X2-C, X2-D, X8, X9, X10 (`patch_v26`, 2026-12-01) | GOES-observed X-ray/D-RAP scoring, X-class conformal check, lead-time curves, Kim-Net + SLA parity (`X10`) | `results_x26/*` |
| `x_gain_analysis.py` | X11–X13 (`patch_v27`, 2026-12-02) | exploratory rolling EUV bias calibration, recent-2-year retraining, architecture extensions | `results_x27/*` |
| `x_euv_analysis.py` | X6 (`patch_v28`, 2026-12-02) | initial SDO/EVE & GOES-R EUVS comparison (note: SDO/EVE eclipse minutes are filtered in `x_euv_level.py`) | `results_x28/*` |
| `x_euv_level.py` | X6b, X6L, X1c (`patch_v29`, 2026-12-02) | eclipse-filtered SDO/EVE shape (`X6b`), GOES-R EUVS 30.4 nm level accuracy (`X6L`), 5-architecture GOES input cost (`X1c`) | `results_x29/*` |
| `x_fig_tables.py` | X30 (`patch_v30`, 2026-12-02) | extracts per-flare and lead-curve figure CSVs from frozen server predictions (no retraining) | `results_x30/*` |

## IEEE TGRS Publication Figures (`tgrs_figures/`)

| file | role |
|---|---|
| `tgrs_figures/draw_tgrs_plots_v1.py` | generates all 16 IEEE TGRS main-text figures (Matplotlib plots + TikZ compiler wrapper) |
| `tgrs_figures/v16_style.py` | shared Times New Roman publication style, color grammar, and verified data hub |
| `tgrs_figures/tikz/*.tex` | 7 active TikZ architecture/diagram sources + `tikz_common_style.tex` |

## Reproduction and checks of the early phase (CV96 and the authors' arrays)

| script | phase | what it checks |
|---|---|---|
| `verify_authors_predictions.py` | Phases 2, 4 | analyses on the authors' published prediction arrays |
| `verify_significance_zenodo.py` | Phase 2 | statistical significance of model rankings in the authors' own metrics |
| `verify_powerlaw.py`, `verify_skill_refs.py`, `verify_physics_leadtime.py`, `verify_phase2_runs.py`, `verify_leakage.py` | Phase 2 | power-law baseline, skill references, physics checks, input window, leakage |
| `improve_subsets.py`, `improve_uncertainty.py` | Phase 3 | subset reports, ensemble + conformal (CV96) |
| `verify_p9_indep.py`, `verify_p11_indep.py` | P9, P11 | independent recomputation without importing project code |
