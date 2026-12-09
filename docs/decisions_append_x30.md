
## 2026-12-02 — Results of patch_v29, manuscript decisions, and patch_v30 (figure tables)
Appended before patch_v30 is run. No training, no download, and no new hypothesis family. Nothing here changes OPIF. No flare with a catalogue peak from 2026-11-01 on is scored or exported.

### Results of patch_v29 (for the record; tables in results_x29/, 2026-12-02 17:08 server time)
- No failed step; 3 tests passed. X6b values reproduced the local pre-check identically across all 346 common entries.
- Family X6L-A (GOES-R EUVS He II 30.4 nm line, forward isolated 904 flares, OPIF - Kim et al. model with GOES input, mean absolute level error, Holm 2):
  - GRU-z: -0.0260 [-0.0274, -0.0245] dex (OPIF 0.0270 vs PAPER-GOES 0.0530 dex; 6.4 % vs 13.0 %), Holm p = 0.0002.
  - FCN-z: -0.0206 [-0.0218, -0.0194] dex (OPIF 0.0291 vs PAPER-GOES 0.0497 dex; 6.9 % vs 12.1 %), Holm p = 0.0002.
  - Decision: statement holds ("against the observed He II 30.4 nm line the level of the OPIF forecast is closer than that of the models of Kim et al. driven by the real-time input").
  - Attribution (reported): Kim et al. model + GOES + context inputs achieves 0.0301 / 0.0295 dex (within 0.0031 / 0.0004 dex of OPIF); flare-to-flare part alone -0.0111 / -0.0096 dex; rule D -0.0258 / -0.0204 dex; every GOES-R satellite negative.
- Family X1c-A (Kim et al. five architectures, GOES input - FISM2 input, forward isolated 905 flares, seed-mean MAPE4, Holm 5):
  - FCN +4.68 [+2.71, +8.03], RNN +5.18 [+2.61, +9.75], LSTM +5.70 [+2.73, +9.94], GRU +4.59 [+2.51, +8.10], Transformer +4.10 [+2.16, +7.11] pt (all Holm p < 0.001).
  - Decision: statement holds ("driven by the real-time input the models of Kim et al. are less accurate than with their published input, on the flares after the data set").
  - Pooled across the five architectures: +4.85 [+2.73, +8.52] pt overall, +2.59 [+2.05, +3.24] pt after rule D (24 defect flares removed; per architecture +2.1 to +3.4 pt, matching rebuilt test +2.14 [+1.14, +3.29] pt). By band under rule D (pooled): 0.1-0.8 nm +5.8 [+4.5, +7.2], 9.0-9.9 nm +1.5 [+1.1, +2.0], 13.0-13.9 nm +2.4 [+1.9, +3.0], 30.0-30.9 nm +0.6 [+0.0, +1.3] pt.
- X6b SDO/EVE validation (35 flares after removing eclipse flare V00554): FISM2 vs observation shape error 0.0089 / 0.0278 / 0.0046 dex, median correlation 0.94 / 0.99 / 0.77; level OPIF - PAPER-GOES -0.0140 / -0.0154 (9.0-9.9 nm), -0.0086 / -0.0081 (13.0-13.9 nm, n.s.), -0.0109 / -0.0115 dex (30.0-30.9 nm).

### Author decisions (2026-12-02)
- Experiments are concluded here; X7 (sealed flares from 2026-11-01) and P19 replay are deferred (not submission requirements).
- Manuscript storyline is the real-time comparison; X11 (rolling EUV level calibration) is reported as an exploratory finding.
- Length condensation Plan A adopted (strict <= 25 AGU PU: 9 main figures, 2 main tables, remaining figures/tables and Text S11-S16 in Supporting Information).
- Abstract includes the confirmed He II 30.4 nm observational level finding (X6L-A).
- Next-declaration rule is fixed as replacement (교체); terminology of v24 is adopted.

### patch_v30: per-flare and per-minute tables for manuscript figures (descriptive only, no family)
- Why: forward forecast arrays of the Kim et al. models (PAPER-GOES, PAPER-FISM) remain on the server only; four compact CSVs are needed to plot the forward scatter (Fig. 6a), lead-time X-ray observation bias and representative example (Fig. 9b, c), and chronological EUV level-calibration drift (Fig. S14a).
- Files written to results_x30/ (all restricted to catalogue peak < 2026-11-01T00:00):
  1. x30_forward_flares.csv: per-flare metadata and seed-mean MAPE4 / per-band MAPE across arms.
  2. x30_obs_xray_curves.csv: minute-by-minute (0..179) log10 bias and MAPE against GOES XRS-B observation on the forward isolated flares with complete observation.
  3. x30_obs_xray_example.csv: -59..179 min 0.1-0.8 nm series for the top 3 non-defect forward isolated flares closest to the median OPIF - PAPER-GOES observational MAPE difference.
  4. x30_cal_rolling_flares.csv: per-flare chronological level residual and L=7 d, W=27 d, nmin=3 rolling EUV correction for OPIF GRU-z and FCN-z.
- Implementation: notebooks/x_fig_tables.py, tests/test_x_fig_tables.py, deploy/server/25_run_figtables.sh, docs/decisions_append_x30.md. Existing src/ and run.py are unchanged.
