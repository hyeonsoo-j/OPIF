
## 2026-12-01 — patch_v26: designs fixed before any run (X8, X2-C / X2-D, X9, X10; X3 arm 'flag' closed; X7 protocol recorded)
Written by the monitor session after the results of X1-X5 (results_x24/, 2026-12-01 09:24 server time) and appended here before
the runs of this patch. General rules, arms, flare sets and statistics as in the patch_v24 entry (hboot_indep between runs,
10,000 replicates, Holm within a family). OPIF stays frozen: X3 ('scale') and X5 (rolling re-issue) were not adopted, the
superposition re-issue of P15 was not replicated on the forward flares (X4-C). No score of this patch uses a flare with a
catalogue peak from 2026-11-01 on (the forward file ends 2026-10-31).
Standing of the claims after X1-X5: against the models of Kim et al. driven by the real-time input OPIF is more accurate on the
rebuilt test flares, the forward isolated flares and as operated (X1-B, X1-A, X4-B); against the FISM2-input setting it is not
different (P17 A, X4-A). What follows closes the gaps a reader would ask about: the same comparison without FISM2 as the
reference (X2-C / X2-D), where the difference comes from (X9, X10), and the intervals of the largest flares (X8).

### X8 - 90 % interval of the 0.1-0.8 nm forecast on X-class flares (no training)
- Why: the interval is too narrow for the flares that matter most. Seen before: the P17 coverages of OPIF (forward isolated
  0.93 / 0.91; forward X class, 90 flares, 0.75 / 0.72; rebuilt test X class 0.86 / 0.76) and the method comparison of 2026-11-19
  on the test flares (paper1_xclass_methods.csv). Not seen: a conditional variant on forward flares; a re-calibration with
  forward flares.
- Methods (design file 2026-11-30: the three variants of notebooks/split_conformal_full.py --cond none / peak / class, nothing
  new): 'conf-norm' bounds per band, 30-min block and group - half width = q x (ensemble spread + s0), q = conformal quantile at
  level 0.9 of |residual| / (spread + s0) over the calibration flares and minutes of the group, s0 = their median spread; a group
  with fewer than 8 calibration flares uses all calibration flares. peak = two groups split at the median, over the calibration
  flares, of the peak level; class = M vs X, and the same as 'none' when the calibration flares hold fewer than 8 X-class flares.
  Implemented for forward flares in notebooks/x_more_analysis.py (conf_groups); its 'none' must equal
  stitch_analysis.conf_norm (row "X8 check").
- Fixed here because the design file left it open: (1) the peak level is log10 of XRS-B at the peak minute on the GOES-R scale
  (x 0.7 for GOES 8-15), not the last value of the converted model input used by split_conformal_full.py - the converter is not
  fitted in this analysis; (2) the forward flares that join the calibration in frame 2 are the ISOLATED ones (as the validation
  flares are); a variant with all forward flares of the period is reported as sensitivity; (3) coverage = mean over flares of
  the share of the 180 minutes inside the interval (as P17); the X-class coverage of the rule uses the X-class flares of the
  evaluation period, isolated or not (the set behind the P17 numbers).
- OPIF only (P17 run of fism2_repro_ctx), GRU-z and FCN-z separately, ensemble of the 5 seeds.
- Frame 1 (reported): calibrated on the 122 validation flares; evaluated on every forward flare (isolated; X class, all;
  X class, isolated; outside the rule) and on the rebuilt test flares.
- Frame 2 (decides): calibrated on the validation flares + the forward isolated flares with catalogue peak before
  2025-01-01 00:00 UT; evaluated on the forward flares from that instant on.
- Adoption rule (design file 2026-11-30, unchanged): a method passes if for BOTH models, in frame 2, the X-class coverage is
  >= 0.85 and the coverage of the isolated flares lies in 0.88-0.94. Among the passing methods the one with the smallest mean
  width (0.1-0.8 nm, isolated flares, mean of the two models) is adopted, together with the re-calibration on recent flares.
  If none passes, the intervals stay as they are and the X-class coverage is stated as a limitation. -> x8_decision.json.
- Reported with every row: four-band coverage, mean width, and the coverage of the same interval against the GOES XRS-B
  observation (the part of X2 that patch_v24 left out).
- Order of events, stated because the monitor can run this part without the server: the three choices above and the rule
  were written into this file first. Then (2026-12-01) the monitor ran part x8 on the downloaded forecast arrays, with the
  pool rebuilt from the events arrays (982 training / 122 validation flares, validation rows identical to those of the saved
  forecasts; frame 1 'none' reproduces the P17 coverages). Seen there: no method passes frame 2 (isolated 0.85-0.89, X class
  0.71-0.91: 'class' reaches the X-class level but drops the isolated coverage of GRU-z to 0.85); in the sensitivity variant
  with all forward flares of the period in the calibration, 'peak' passes (isolated 0.936 / 0.937, X class 0.860 / 0.878).
  The decision of X8 is that of the rule: not adopted. The server run repeats these numbers. The variant that passed is a
  post hoc candidate and is confirmed or not on the sealed flares (X7, S-D).

### X2-C / X2-D - the central comparison scored against the observation (no training)
- Why: X1-A and X4-B score against FISM2, which lacks some flares (rule D) and is itself a model. The 0.1-0.8 nm band is
  observed by GOES; X2 used that observation for OPIF against the Kim setting only.
- Seen before: the X2 table - 0.1-0.8 nm MAPE against the observation on the forward isolated flares: OPIF 59.8 / 53.5 %, Kim
  setting 62.3 / 59.1 %, OPIF without the context inputs (NOCTX, GRU-z) 49.8 %, i.e. against the observation the context
  inputs do not help this band; the Kim et al. models with GOES input against FISM2 (ensemble 0.1-0.8 nm MAPE 40.1 % for GRU,
  OPIF 33.3 %). Not seen: the Kim et al. models against the observation.
- Family X2-C (Holm 2): forward isolated flares with complete observation and both arms finite; seed-mean MAPE of 0.1-0.8 nm
  against the observation target of X2; OPIF(GRU-z) - Kim model GRU with GOES input, OPIF(FCN-z) - Kim model FCN with GOES input.
  Sentences: both negative and Holm p < 0.05 -> "against the observation OPIF is more accurate in 0.1-0.8 nm than the Kim et al.
  models driven by the real-time input"; both positive and Holm p < 0.05 -> "against the observation the Kim et al. models
  driven by the real-time input are more accurate in 0.1-0.8 nm than OPIF"; all upper ends < +1.0 pt -> "OPIF is not worse by
  more than 1.0 pt".
- Family X2-D (Holm 2): the daytime flares of that set, 10 MHz absorption MAE with the truth from the observation (as X2-B);
  the same three sentences with the margin 0.01 dB.
- Reported: median of the per-flare difference and the share of flares in which OPIF is more accurate, rule D subsets, the
  flares outside the rule, X class, the rebuilt test flares by satellite generation, every arm and architecture on one set.
- Also seen (2026-12-01, after the families above were written): a smoke run of the parts x2c and x9 on the downloaded arrays
  with NOCTX standing in for the Kim et al. models, whose forecasts are on the server only: OPIF - NOCTX against the
  observation +9.9 pt (GRU-z; the row of the X2 table above in another form), absorption +0.017 dB. So the reverse sentence
  is a live possibility.
- An outcome against OPIF is reported as it is: it would say that in the X-ray band a network fed with the observed band itself
  follows the observation better than OPIF, whose gain lies in the three EUV bands.

### X9 - where the difference to the Kim et al. models comes from (reported only; no training, no sentence)
- OPIF - Kim et al. model with GOES input (GRU-z vs GRU, FCN-z vs FCN) on the forward isolated flares and the rebuilt test
  flares: per band; per lead window (minutes 0-29, 30-89, 90-179); band x lead window; by flare class on the forward flares
  (M1.0-M4.9, M5.0-M9.9, X); the two steps (NOCTX - Kim et al. model = input pipeline and training of OPIF without the context
  inputs; OPIF - NOCTX = the context inputs); median of the per-flare difference, share of flares with OPIF more accurate, the
  largest change of the mean when one flare is left out.
- x9_lead_curves.csv: seed-mean MAPE per minute of lead time of every arm on the flares of X1-A (for a figure).

### X10 - attribution: the models of Kim et al. with the two context inputs of OPIF (GPU, 50 short trainings)
- Why: OPIF differs from the real-time version of the earlier method in its input pipeline and training and in the two context
  inputs. X9 splits the difference inside our models; X10 asks whether the earlier architectures profit from the two inputs in
  the same way and whether OPIF is still more accurate then.
- Seen before: all of X1; P17 B (the context inputs on our models, forward isolated: -4.0 / -4.4 pt); NOCTX forward 18.6 /
  19.1 %. Not seen: any run of the Kim et al. configuration with context inputs.
- Runs in fism2_repro_ctx (the copy that holds the context code; forward forecasts through the merged file and --predict-extra,
  the route checked in X4 and X1): configs/repro_cv96.yaml, models FCN, RNN, LSTM, GRU, Transformer, seeds 0-4, --input goes_b,
  --events x_events_merged.npz. (a) FISM_CONTEXT_INPUTS=f107_log,bg_goes_b_24h -> repro_cv96_full_in-goes_b_x10. (b) control
  without context inputs -> repro_cv96_full_in-goes_b_x10c; it must reproduce the X1 runs of fism2_repro
  (run_logs/x26_repro_check.csv, rows "X10 check"; maximum |dlog10| of the order 1e-5). If it does not, "with - without" is
  taken against the control (same copy, same events file) and the difference to X1 is stated.
- Family X10-A (Holm 2): forward isolated flares, seed-mean MAPE4, OPIF(GRU-z) - Kim model GRU with GOES input and context,
  OPIF(FCN-z) - Kim model FCN with GOES input and context. Family X10-B (Holm 2): the same on the rebuilt test flares.
  Sentences per family: both negative and Holm p < 0.05 -> "OPIF is more accurate than the models of Kim et al. even when these
  receive the same context inputs"; both positive and Holm p < 0.05 -> "the models of Kim et al. with the context inputs of OPIF
  are more accurate than OPIF"; all upper ends < +0.5 pt -> "OPIF is not worse by more than 0.5 pt".
- Reported: with - without the context inputs for each of the five architectures (forward isolated, rebuilt test), per band,
  OPIF against every architecture with context.
- Whatever the outcome, the sentences of X1-A, X1-B and X4-B stand (they compare with the earlier method as published, driven
  by the real-time input). X10 says how much of that difference the two inputs carry; the paper reports it as attribution.

### X3 arm 'flag' - closed without a run (to be confirmed by the author)
- The design said 'flag' (satellite generation as an input) would be built if 'scale' was not adopted. 'scale' removed the bias
  and failed the accuracy rule (MAPE4 change -0.25 [-0.86, +0.39] / -0.06 [-0.63, +0.56], upper end required below +0.3); on the
  forward isolated flares its 0.1-0.8 nm error is larger than that of OPIF against both references (X2 table). 'flag' hands the
  networks the same information in another form and needs changes to src/data/pool.py, src/experiments/cv.py and the converter,
  which the patches of the monitor do not touch. Not built; the satellite-generation bias stays a stated limitation. If the
  author wants the arm, it is a task for the main development session, with the adoption rule of X3 unchanged.

### X7 - sealed confirmation: protocol recorded here (design file 2026-11-30; no run in this patch)
- Sealed set S: M and X flares of the HEK SWPC list with peaks from 2026-11-01 00:00 UT on. End date = the last day of the month
  in which the isolated flares with complete windows reach 30, at the latest 2027-06-30; written here before the download.
  FISM2 is fetched at least 14 days after the end date. Processing as stage A of P17 (same calibration.json; the isolation rule
  on the joined catalogue).
- Scored once, after X8 and X10 are decided and with OPIF as frozen above; before that no score is computed on S (downloads,
  forecasts and the detector may run).
- S-A (Holm 2): isolated flares without those of rule D (rule D is a prior rule here), MAPE4, OPIF - Kim setting; sentences:
  all upper ends < +0.5 -> "not worse by more than 0.5 pt"; both negative and Holm p < 0.05 -> "more accurate".
- S-B (Holm 2): every declared flare, forecast in force as in X4 (first forecast, +10-min re-issue, and the rule at the next
  declaration), OPIF - Kim et al. model with GOES input (forecasts through the merged file); both negative and Holm p < 0.05 ->
  "more accurate". OPEN, for the author to decide and to write here BEFORE S is downloaded: the rule at the next declaration.
  X4 used the superposition of P15; X4-C did not replicate its gain, and on the 559 forward flares with a next declaration the
  three rules (no new forecast, replacement, superposition) do not differ (X4 reported rows).
- S-C (Holm 2): isolated flares, nothing removed, 0.1-0.8 nm MAPE against the observation (X2), OPIF - Kim setting.
- S-D (intervals; candidate found post hoc in the sensitivity variant of X8): 0.1-0.8 nm 90 % interval of OPIF with the
  conditional quantiles 'peak', calibrated on the validation flares + ALL forward flares of 2023-04..2026-10 (isolated or
  not). On S: X-class coverage (all X-class flares) >= 0.85 and coverage of the isolated flares in 0.88-0.94, both models ->
  "confirmed: re-calibration on all recent flares with peak-level groups"; else "not confirmed" and the X-class coverage
  stays a limitation. The unchanged interval (validation flares, no groups) is evaluated on S alongside.
- The replay of the real-time archive (P19) follows its own design.
- Scoring code: notebooks/x_extra_analysis.py and notebooks/x_more_analysis.py as of this patch; the runner for the downloads
  of S is written by the main development session when the end date is fixed.
