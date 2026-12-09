
## 2026-12-02 — patch_v29: X6b (X6 without the SDO eclipse minutes), X6L (level of the EUV forecasts against the observation), X1c (cost of the real-time input with intervals), additions to X7; results of patch_v28 recorded
Written by the monitor session after the results of patch_v28 (results_x28/, 2026-12-02 15:47 server time) and appended here
before the analysis of this patch is run. The author asked for this patch (2026-12-02). No training, no download: the reduced
observations of patch_v28 and the forecasts already on the server are read. Nothing here changes OPIF. No flare with a
catalogue peak from 2026-11-01 on is scored.

### Results of patch_v28 (for the record; tables in results_x28/)
- No failed step. SDO/EVE: 67 flares (rebuilt test 31, validation 36), all with at least 150 observed minutes. GOES-R EUVS: 1,780
  flares, all from the science-quality files (GOES-16 432, GOES-17 9, GOES-18 1,142, GOES-19 197).
- FISM2 publication delay, second reading (2026-12-02): flare product 8 days, daily product 1 day, the last 160 days written
  again that day - the same as on 2026-12-01.
- X6 as designed (shape after removing one offset per flare and band; GRU-z / FCN-z). GOES-R EUVS He II 30.4 nm, forward isolated:
  FISM2 target vs observation, shape error 0.0037 dex, median correlation 0.75, level offset -0.040 dex with a spread of 0.015
  dex between flares; OPIF forecast 0.0035 / 0.0035 dex; OPIF - the other arms within 0.0004 dex. SDO/EVE as written by the
  script: 0.035 / 0.044 / 0.037 dex (rebuilt test; 9.0-9.9 / 13.0-13.9 / 30.0-30.9 nm) - see the defect below.
- Reading: in shape the arms do not differ. The design removes the level of each flare, and the gain of OPIF is a gain in level
  (X9, X11), so X6 as designed cannot show whether that gain is seen in the observation.

### Defect of the X6 code (monitor's code) and what was seen before the designs below were written
- scripts/x_fetch_euv.py and notebooks/x_euv_analysis.py do not remove the minutes in which SDO is in the shadow of the Earth.
  Two flares are affected (rebuilt test T059, 2014-03-11; validation V00554, 2011-03-12): at the end of the window the observed
  band values fall by two to three orders of magnitude. The SDO/EVE means of results_x28 (shape error, decay amplitude, spread of
  the offset) are dominated by these single flares; the medians are 0.003-0.020 dex.
- Seen by the monitor before this entry (x6_monitor_check, computed from the downloaded tables and forecasts; post hoc):
  (1) SDO/EVE, rebuilt test, with the eclipse minutes removed by the rule "any of the three bands more than 0.3 dex below its
  median over the window, and 5 minutes on either side": FISM2 vs observation 0.0076 / 0.0224 / 0.0044 dex, median correlation
  0.92 / 0.99 / 0.86; OPIF 0.0092 / 0.0256 / 0.0045 dex; arms within 0.002 dex; decay amplitude of FISM2 0.80 / 0.67 / 0.56 of
  the observed one.
  (2) Level against the observation (definition as in X6L below, ensemble forecasts): GOES-R EUVS, forward isolated (904):
  FISM2 itself 0.012 dex, OPIF 0.027 / 0.029, OPIF without the context inputs 0.046 / 0.048, Kim setting 0.040 / 0.046, FISM2
  input with the context inputs 0.027 / 0.028; OPIF - OPIF without the context inputs -0.0185 [-0.0198, -0.0172] / -0.0192
  [-0.0204, -0.0180] dex. SDO/EVE, rebuilt test (30): OPIF - Kim et al. model with GOES input, 9.0-9.9 nm -0.0131 [-0.0216,
  -0.0045] / -0.0093 [-0.0188, +0.0004], 13.0-13.9 nm -0.0069 [-0.0157, +0.0011] / -0.0036 [-0.0121, +0.0046], 30.0-30.9 nm
  -0.0080 [-0.0136, -0.0028] / -0.0069 [-0.0112, -0.0026].
  (3) Cost of the real-time input for the models of Kim et al. (GOES input - FISM2 input, seed-mean MAPE4): rebuilt test, FCN
  +1.50 [0.46, 2.56], RNN +1.76 [0.85, 2.71], LSTM +3.37 [1.21, 6.52], GRU +2.51 [1.42, 3.76], Transformer +1.58 [0.56, 2.67],
  five pooled +2.14 [1.14, 3.29]; forward isolated: the means only (4.1 to 5.7 pt, results_x24).
- NOT seen: the level against the observation of the Kim et al. models with GOES input on the forward flares (their forward
  forecasts are on the server only), and the intervals of the cost on the forward flares. These are the two families below.

### X6b - X6 again without the eclipse minutes (rule fixed here, after the eclipse was seen)
- Rule: for each flare of an observation file, a minute is an eclipse minute when the observed 30.0-30.9 nm value (SDO/EVE: the
  band integral; GOES-R EUVS: the He II 30.4 nm line) is more than 0.3 dex below its median over the 180 minutes from the peak.
  These minutes and the 5 minutes before and after each of them are removed in every band of that flare. The He II 30.4 nm band
  is used because its real change within three hours is below 0.3 dex (largest decay amplitude seen: 0.20 dex, in FISM2 and in
  the GOES-R observation of the forward flares), while the hot bands can fall by more than that after a large flare. A flare still needs 150
  observed minutes per band.
- Everything else as X6 (docs/decisions_append_x28.md): same statistics, sets and arms; tables x6b_euv_observation.csv,
  x6b_euv_flares.csv; the removed minutes in x6b_eclipse_minutes.csv. Descriptive, no family. The tables of results_x28 stay as
  they are; the manuscript quotes X6b and says that the rule was written after the eclipse was seen.

### X6L - level of the EUV forecasts against the observation (added after X6; one family)
- Why: the design of P20 / X6 compares shapes only. The gain of OPIF is in the level of the EUV bands. X6L asks whether the
  level of a forecast is closer to what was observed.
- Observation after the rule of X6b. Per flare and band, on the common minutes (at least 150): level difference of A against
  the observation = mean of log10 A - log10 observation, A = the FISM2 target or the forecast of an arm (mean of the 5 seeds in
  log10, as in X6).
- Scale constant: the observation and FISM2 are on different scales (a line against a band for GOES-R; calibration). c = median
  of the level difference of the FISM2 target against the observation over all flares of the same source, band, group (rebuilt
  test / validation / forward, isolated or not) and - for GOES-R - satellite; when fewer than 5 flares of a satellite are in the
  group, the median over the whole group is used. Level error of A = level difference of A - c. The constants are written to
  x6l_scale_constants.csv.
- Score: mean absolute level error over the flares (dex). Second score (does not depend on c): the same after removing from the
  level errors of each arm their mean over the flares of the set ("flare-to-flare part").
- Arms: OPIF, OPIF without the context inputs (NOCTX), Kim setting (KIM), Kim et al. model with GOES input (PAPER-GOES; GRU for
  GRU-z, FCN for FCN-z), Kim et al. model with FISM2 input (PAPER-FISM), FISM2 input with the context inputs (FISMCTX), and - when
  the folder of X10 exists - Kim et al. model with GOES input and the context inputs. Differences OPIF - arm of the absolute
  level errors, flares resampled (10,000), on the flares where both exist.
- Family X6L-A (Holm over GRU-z and FCN-z): GOES-R EUVS He II 30.4 nm, forward isolated flares, OPIF - Kim et al. model with
  GOES input, mean absolute level error. Sentences: both differences below 0 and Holm p < 0.05 -> "against the observed He II
  30.4 nm line the level of the OPIF forecast is closer than that of the models of Kim et al. driven by the real-time input";
  both above 0 and Holm p < 0.05 -> "... the level of the models of Kim et al. driven by the real-time input is closer";
  otherwise no statement. This sentence is written after (2) above was seen (OPIF against its own version without the context
  inputs, and the 30 test flares of SDO/EVE); the forward level of the Kim et al. models was not seen.
- Reported, not in a family: every other arm and set (forward isolated with rule D, forward outside the rule, rebuilt test,
  validation; SDO/EVE three bands on the rebuilt test and the validation flares), the flare-to-flare part, the level error of the
  FISM2 target itself, the level error of each arm against FISM2 on the same minutes, and the GOES-R rows by satellite. The
  validation flares were used for early stopping and for the intervals of every arm, not for fitting; their rows are labelled.
- Limits to be written with every use: SDO/EVE is one of the data sets FISM2 was built from (FISM2 ReadMe: 6-105 nm), so it is
  not an independent observation; whether GOES-R EUVS enters FISM2 is not stated in the documents read; only the 30.4 nm line
  is observed today, the 9.0-9.9 and 13.0-13.9 nm bands have no spectral observation after May 2014.
- Tables: x6l_level.csv (+ _decisions.csv), x6l_level_flares.csv (one line per flare, band, source and arm), x6l_scale_constants.csv.

### X1c - cost of the real-time input for the models of Kim et al., with intervals (one family)
- GOES input - FISM2 input for each of the five architectures (their configuration, 5 seeds each), seed-mean MAPE4, on the
  flares where both exist: forward isolated, forward isolated with rule D, rebuilt test. Flares paired, seeds resampled
  independently (hboot_indep, 10,000), as in X1.
- Family X1c-A (Holm over the five architectures, forward isolated): all five differences above 0 and Holm p < 0.05 -> "driven
  by the real-time input the models of Kim et al. are less accurate than with their published input, on the flares after the
  data set"; all below 0 and Holm p < 0.05 -> the opposite sentence; otherwise no statement. The means were known when this was
  written (4.1 to 5.7 pt); the intervals were not.
- Reported: rule D, rebuilt test (computed by the monitor before, see above), the five architectures pooled (25 seeds on each
  side, flares common to all), and the pooled difference per band. Table x1c_realtime_cost.csv (+ _decisions.csv).

### Additions to X7 (sealed flares S; written before S is downloaded)
- S-E: the latency of the level calibration of X11 is 14 days (proposed by the monitor in the patch_v28 entry because the flare
  product of FISM2 was 8 days behind on both readings; the author asked for this patch on 2026-12-02 with that proposal in it).
  Everything else of S-E as in the patch_v27 entry. If the author states another value before S is downloaded, that value is
  written here in a new entry.
- S-G (Holm 2): isolated flares of S with the GOES-R EUVS observation (rule of X6b applied), mean absolute level error against
  the He II 30.4 nm line as in X6L, OPIF - Kim et al. model with GOES input (GRU for GRU-z, FCN for FCN-z). The scale constants
  are those of the forward flares of this patch (x6l_scale_constants.csv, by satellite; a satellite without a constant there:
  the constant of all forward flares), so no FISM2 value of S enters. Sentences as in X6L-A. Reported: the flare-to-flare part,
  OPIF - OPIF without the context inputs.
- Every score of S against an observation (S-C, S-G) uses the rule of X6b for GOES-R EUVS; for GOES XRS the existing rule of X2
  (complete observation) stays.
- Proposed by the monitor, open until the author confirms it (before S is downloaded): the FISM2 targets of S are provisional
  while S is younger than about 160 days (patch_v28 entry). S-A, S-B, S-D and S-E would be scored once when S is downloaded and
  again with targets downloaded at least 160 days after the last flare of S; both reported, the second one quoted. S-C and S-G
  do not depend on FISM2 and are scored once.

### Implementation (new files only; src/ and run.py are not changed)
- notebooks/x_euv_level.py (parts x6b, x6l, x1c), tests/test_x_euv_level.py, deploy/server/24_run_euvlevel.sh,
  docs/decisions_append_x29.md. Output folder results_x29/.
- Checked before the server run: the tests, and a run of x6b and x6l on the downloaded observations and forecasts of the monitor
  (arms without forward forecasts there are skipped), which must reproduce the numbers listed above.
