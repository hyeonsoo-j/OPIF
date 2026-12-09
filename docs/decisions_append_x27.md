
## 2026-12-02 — patch_v27: designs fixed before any run (X11 level calibration, X12 retraining with recent flares, X13 other networks); author decisions of 2026-12-01 recorded
Written by the monitor session after the results of patch_v26 (results_x26/, 2026-12-01) and appended here before the runs of
this patch. General rules, arms, flare sets and statistics as in the patch_v24 entry (hboot_paired within a run, hboot_indep
between runs, 10,000 replicates, Holm within a family). The question of this patch (author, 2026-12-01): can the accuracy of
OPIF be raised further, for example by training other models. No score of this patch uses a flare with a catalogue peak from
2026-11-01 on (the forward file ends 2026-10-31).

### Author decisions (2026-12-01)
- Rule at the next declaration (left OPEN in S-B of the X7 protocol, patch_v26 entry): REPLACE. When the armed detector
  declares a later flare, the forecast in force is replaced by the new forecast from the minute of that declaration; the earlier
  forecast is neither kept nor added. S-B of X7 is scored with this rule. Written here before the sealed set S is downloaded.
  Basis (monitor, forward flares with a next declaration, 486, GRU-z; E13_.../next_rule_check/): after the declaration the
  0.1-0.8 nm bias is -0.26 dex (keep) / -0.09 (replace) / -0.11 (superpose), the 10 MHz absorption error 0.217 / 0.166 / 0.172
  dB; without the flares that FISM2 lacks (rule D) the MAPE4 after the declaration is 21.4 % (keep) and 15.5 % (replace); the
  MAPE4 of the whole 180 minutes is the same for the three rules (21.4 / 21.6 / 21.7 %).
- X3 arm 'flag': not built (author confirmed). The satellite-generation bias is stated as a limitation.

### What was looked at before these designs (monitor, 2026-12-01/02, downloaded forecast arrays of OPIF; all post hoc)
- Level and shape: forward isolated flares without those of rule D (881), ensemble MAPE per band 22.4 / 9.0 / 9.1 / 5.6 %
  (MAPE4 11.5 %, GRU-z); with one constant per flare and band removed (log10) 15.3 / 0.8 / 2.8 / 0.4 % (4.8 %). In the three EUV
  bands nearly all of the error is one number per flare and band - the level.
- That level residual (log10 FISM2 - log10 forecast, mean of the 180 minutes) persists from flare to flare: correlation with the
  previous isolated flare 0.83 (less than a day apart), 0.66 (1-3 days), 0.56 (3-7 days), mean of the EUV bands; it is
  correlated between the EUV bands (0.8), with log F10.7 of the last day (+0.5 to +0.6) and with time (-0.3 to -0.6). The
  residual of 0.1-0.8 nm does not persist (0.19, -0.07, 0.13).
- More context inputs, linear checks on the residuals: the trailing 81-day and 27-day means of F10.7 add little (in sample
  11.5 -> 11.2 %); the XRS-A / XRS-B hardness at issue time is weakly related (|r| <= 0.2; in sample -0.3 to -0.5 pt; fitted on
  2023-04..2024-12 and applied to 2025-01..2026-10 it is worse). A constant offset per band fitted on the earlier period and
  applied to the later one is worse too (+4.3 pt): the offset drifts, so it has to follow the recent flares.
  No experiment with further context inputs is run in this patch for this reason.
- Ensembles: GRU-z + FCN-z (10 members) 14.25 % against 14.29 % (GRU-z, 5 members) on the forward isolated flares, 12.54 %
  against 12.68 % on the rebuilt test flares. X10 (patch_v26): the five architectures of Kim et al. with the context inputs
  lie within 14.2-15.4 %.

### X11 - level calibration with recent flares (no training)
- Idea: FISM2 is published with a delay, so at issue time the FISM2 values of flares that ended some days ago are known. The
  mean level residual of those flares is added to the new forecast (a running bias correction).
- Rule (fixed here): for a forecast of a flare with peak t, the calibration flares are the forward flares that (1) pass the
  isolation rule, (2) are not flares that FISM2 lacks (rule D), (3) have a forecast of the same model and seed and a complete
  target, (4) ended (peak + 180 min) at least L = 7 days before t and (5) peak at most L + W days before t, W = 27 days. With at
  least 3 such flares the mean of their level residuals (per band, per seed) is added to the log10 forecast of the three EUV
  bands (9.0-9.9, 13.0-13.9, 30.0-30.9 nm) at all 180 minutes; otherwise the forecast is unchanged. The 0.1-0.8 nm band is never
  changed (its residual does not persist, and that band is observed by GOES). Code: notebooks/x_gain_analysis.py (corrections,
  apply); the truth of a flare never enters its own correction (tests/test_x_gain.py).
- The latency is an ASSUMPTION: the publication delay of the FISM2 flare product is not stated in the FISM2 ReadMe (2020) nor in
  the abstract of Chamberlin et al. (2020); the author verifies it at the data source. Latencies of 1-30 days are reported.
- Order of events, stated because the monitor can run this part without the server: a grid was looked at first (latency 0-30
  days x window 3-81 days, all four bands / EUV bands, calibration from isolated / every flare). Seen there: the EUV bands
  improve for every window of 27 days or more whatever the latency; correcting 0.1-0.8 nm raises its MAPE (22.4 -> 24.8 %) and
  moves it away from the GOES observation (59.8 -> 73.9 %); isolated calibration flares do better than all flares. The rule
  above was fixed after that. Then part x11 was run with the fixed rule on the downloaded arrays (10,000 replicates): X11-A
  -1.88 [-2.18, -1.61] / -1.87 [-2.13, -1.62] pt (GRU-z / FCN-z; 14.63 -> 12.74 %, 14.73 -> 12.85 %); EUV bands 9.1 -> 5.9,
  9.4 -> 6.9, 5.6 -> 3.8 % (GRU-z); flares from 2025-01-01 -2.22 / -2.15, before -1.69 / -1.71; X11-C -1.93 [-4.31, +2.12] /
  -2.49 [-4.56, +0.92] (no statement), without the flares of rule D -4.68 / -4.92. The same calibration lowers the error of the
  arms without context inputs by more (OPIF without the context inputs -3.81 / -4.38, Kim setting -2.98 / -3.96).
  Therefore X11-A and X11-C on the forward flares are EXPLORATORY: the rule was chosen on these flares. Not seen when this was
  written: the models of Kim et al. with the calibration (X11-B; their arrays are on the server only).
- Family X11-A (Holm 2; exploratory): forward isolated flares with a forecast and a target, seed-mean MAPE4, OPIF with the
  calibration - OPIF, GRU-z and FCN-z, hboot_paired. Sentences: both negative and Holm p < 0.05 -> "the level calibration with
  recent flares reduces the error of OPIF"; both positive and Holm p < 0.05 -> "... increases the error of OPIF".
- Family X11-B (Holm 2): the same flares, OPIF(GRU-z) with the calibration - Kim model GRU with GOES input with the same
  calibration, and FCN-z - FCN, hboot_indep. Sentences: "with the same level calibration on both sides OPIF is more accurate
  than the models of Kim et al. driven by the real-time input" / the reverse / every upper bound below +0.5 pt -> "OPIF is not
  worse by more than 0.5 pt".
- Family X11-C (Holm 2; exploratory, seen): OPIF with the calibration - Kim setting (FISM2 input, as it is). Sentences: "OPIF
  with the level calibration is more accurate than the FISM2-input setting, which cannot run in real time" / the reverse /
  margin 0.5 pt.
- Reported: rule D, before / from 2025-01-01, X class, flares outside the isolation rule, each band, the persistence table, the
  grid, the window one would choose on the flares before 2025-01-01 scored on the later ones, every comparator as it is and
  with the same calibration.
- Standing in the paper, proposed: OPIF as evaluated so far stays the frozen model and every earlier table is unchanged. The
  calibration is described as a part of the operational system only if the sealed confirmation S-E (below) holds; otherwise as
  an exploratory result.

### X12 - retraining with the recent flares (GPU; nothing seen)
- Why: the level relation drifts after the training period (above). A system in operation can be retrained once the FISM2
  values of recent flares are published.
- Input: scripts/x_build_recent.py -> x_events_recent.npz = dataset + forward flares; the forward flares that pass the isolation
  rule, peak before 2025-01-01 00:00 UT and are not flares of rule D are marked selected, so the pool trains / validates on them
  by its usual rule (time order per class, every 9th flare to validation). The script stops if an added flare does not peak
  after the last selected dataset flare; the dataset flares therefore keep their training / validation rows (tested). The other
  forward flares are predicted only (--predict-extra).
- Run (fism2_repro_ctx): OPIF as it is - GRU-z and FCN-z, 5 seeds, FCN converter, the two context inputs - on that file, tag
  x12 -> p2_zscore_full_in-goes_convnn_x12. The converter is fitted on the enlarged training rows as well.
- Family X12-A (Holm 2): forward isolated flares with peak from 2025-01-01 and a forecast of both runs, seed-mean MAPE4,
  retrained - OPIF (P17 run), hboot_indep. Sentences: "retraining with the recent flares reduces the error on the later
  flares" / "... increases ...".
- Family X12-B (Holm 2): rebuilt test flares, the same difference. Sentences: reduces / increases / every upper bound below
  +0.5 pt -> "on the test flares the retrained model is not worse by more than 0.5 pt".
- Reported: rule D, bands, flares outside the rule, 0.1-0.8 nm against the observation, and the calibration of X11 on top of
  both models (the calibration flares of the retrained model are those it was not trained on, so its calibration starts empty
  at 2025-01-01).
- Reading fixed in advance: the retrained model was trained with forward flares and cannot replace OPIF in the tables scored on
  those flares. If X12-A holds "reduces" and X12-B is not "increases", periodic retraining is recommended as operating
  procedure in the discussion; otherwise the paper states that two more years of flares did not help.

### X13 - other networks in the pipeline of OPIF (GPU; nothing seen except the 10-member ensemble above)
- Why: the author asked whether another model does better. X10 answered it for the configuration of Kim et al. (GOES input,
  context inputs): no architecture stands out. Here the remaining three networks of configs/p2_zscore.yaml are trained in the
  pipeline of OPIF itself and all five are averaged.
- Run (fism2_repro_ctx): LSTM-z, RNN-z, Transformer-z, 5 seeds, FCN converter, the two context inputs, merged events file,
  --predict-extra, tag x13 -> p2_zscore_full_in-goes_convnn_x13. GRU-z and FCN-z are the P17 run.
- Family X13-A (Holm 2): forward isolated flares with a forecast of every network; MAPE4 of the mean forecast (mean of the
  log10 forecasts) of the 25 members - that of the 5 members of OPIF GRU-z, and - FCN-z; per-flare difference, bootstrap over
  the flares. Sentences: "the equal-weight ensemble of the five networks is more accurate than a single network of OPIF" /
  "... less accurate ...".
- Family X13-B (Holm 2): the same on the rebuilt test flares.
- Caveat fixed here: 25 members against 5 - size and diversity of the ensemble are not separated; GRU-z + FCN-z (10 members) is
  reported in between.
- Reported: each network against GRU-z and FCN-z (seed-mean MAPE4, hboot_indep), the validation MAPE4 of every network and
  combination and the single network one would pick on the validation flares, the ensemble with the calibration of X11.
- Reading fixed in advance: only if X13-A and X13-B both hold "more accurate" is the ensemble a candidate for the operational
  system, to be confirmed on S (S-F); otherwise OPIF stays GRU-z / FCN-z and the result is reported as "another network or more
  networks do not help".

### X7 - additions to the sealed protocol (patch_v26 entry)
- S-B: the rule at the next declaration is REPLACE (author, 2026-12-01; above).
- S-E (Holm 2): isolated flares of S, MAPE4, OPIF with the level calibration of X11 (rule as fixed above; calibration flares
  from the forward file and from S, each only when it satisfies the rule at issue time) - OPIF. Sentence: both negative and Holm
  p < 0.05 -> "the level calibration with recent flares reduces the error of OPIF". This is the confirmation of X11-A.
- S-F (only if X13-A and X13-B hold): the ensemble of the five networks - OPIF GRU-z and - OPIF FCN-z on the isolated flares
  of S, as X13-A.
- The latency used in S-E is the one verified by the author; if none is verified before S is downloaded, 7 days.

### Not in this patch
- Further context inputs (weak evidence, above), a new hyper-parameter search (P21 found no gain), X6 (= P20) and the P19
  replay (main session).
