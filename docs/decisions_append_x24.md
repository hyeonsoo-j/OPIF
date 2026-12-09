
## 2026-11-30 — patch_v24: designs fixed before any run (extra experiments X1-X5; requested by the author: no submission deadline, show where OPIF is better)
Written by the monitor session (design file 03_연구_실험/extra_experiment.md, same date) and appended here before the runs.
General rules: OPIF v1 (P16: GOES + FCN converter, context inputs f107_log and bg_goes_b_24h, GRU-z / FCN-z, seeds 0-4, detector k = 2 /
r = 2 / 1e-5, +10-min re-issue, conformal method) is frozen; only the rules below can change it (X3 input scale, X5 re-issue
schedule). No hyper-parameter search. Choices are made on the validation flares only; the rebuilt test flares (95) and the forward
flares (2023-04 .. 2026-10) are scored once per design and everything scored is reported. Flares with catalogue peaks from
2026-11-01 on are not scored by anyone until a final confirmation whose design is fixed separately. Statistics as before
(notebooks/stitch_analysis.py: hboot_paired within a run, hboot_indep between runs, 10,000 replicates, Holm within a family).
Rule D for FISM2 references without the flare (fixed today, after P17, hence post hoc for the forward set): FISM2 0.1-0.8 nm at the
peak more than 0.5 dex below s_sat x XRS-B (s_sat = 0.7 for GOES 8-15, 1 for GOES-R). Primary families do not apply it; results
with it are reported as sensitivity.
Implementation without changes to src/ or run.py (scripts/x_build_inputs.py): (a) a harmonized events file for X3; (b) a merged
events file in which the forward flares are appended to the dataset as rows with selected = False, so that the existing
--predict-extra predicts them (never fitted) also with --issue-delay and --predict-next; the train / validation / test rows are
unchanged (tests/test_x_extra.py; the merged route reproduces the --predict-forward forecasts). The pool accepts issue delays up to
30 min, so the rolling schedule of X5 is +10 / +20 / +30 min (the design file first said up to +50; changed before any run).
Not in this patch: X3 arm 'flag' (satellite generation as an input), interval coverage against the observation (X2), X6 (= P20), the
sealed confirmation X7, X-class intervals X8.

### X1 — the models of Kim et al. driven by the real-time input (baseline for the central claim)
- Why: the comparison "OPIF vs the Kim setting" uses an input (FISM2) that is not available at issue time. The real-time version of
  the earlier method is its own model configuration fed with GOES XRS-B.
- Seen before: no run of the Kim et al. configuration with GOES input exists. Seen: OPIF before the context inputs on the forward
  flares (18.5-19.1 %), the authors' models on their test arrays (MAPE4 15.4-19.0 %).
- Runs (fism2_repro, no context): configs/repro_cv96.yaml, models FCN, RNN, LSTM, GRU, Transformer, seeds 0-4, --predict-forward
  --predict-extra, input goes_b (-> repro_cv96_full_in-goes_b_fwd_x1) and FISM2 (-> repro_cv96_full_fwd_x1, reference). Retraining
  on GOES input favours the earlier method.
- Family X1-A (Holm 2): forward isolated flares, seed-mean MAPE4, OPIF(GRU-z) - Kim model GRU and OPIF(FCN-z) - Kim model FCN, both
  with GOES input. Family X1-B (Holm 2): the same on the rebuilt test flares. Sentence per family: "OPIF is more accurate than the
  models of Kim et al. driven by the real-time input" if both differences are negative with Holm p < 0.05.
- Reported: all five architectures, both inputs; rule D; flares outside the rule; per band.

### X2 — 0.1-0.8 nm forecasts against the GOES XRS-B observation (no training)
- Why: FISM2 is a model product and misses flares on some days (P17 post hoc). Control 3 (XRS-B target), light version.
- Seen before: nothing has been scored against the observation. Seen: the FISM2-scored P17 results and the largest per-flare
  differences; the bias by satellite generation (below). For the forward flares this is therefore a robustness analysis.
- Target: O(t) = s_sat x XRS-B(t), t = 0..179 from the dataset peak, from peak_detector_streams.npz (gaps <= 5 min filled as in the
  input windows; flares with longer gaps dropped; counts reported). No fitted quantity.
- Family X2-A (Holm 2): forward isolated flares with a complete observation, no exclusion, 0.1-0.8 nm MAPE vs O, OPIF - Kim setting
  (existing P17 predictions). Family X2-B (Holm 2): 10 MHz absorption MAE over central Korea, daytime, truth from O (flare bootstrap).
  Sentences: "more accurate against the observation" (both negative, Holm p < 0.05); "not worse by more than 1.0 pt" / "0.01 dB"
  (both upper ends below).
- Reported: other arms, flares that FISM2 lacks, flares outside the rule, rebuilt test flares by satellite generation, validity of
  the target (log FISM2 / O at the peak by satellite).

### X3 — GOES 8-15 on the GOES-R scale (arm 'scale')
- Why: in the science-quality data XRS-B of GOES 8-15 is about 0.15 dex above FISM2 0.1-0.8 nm, GOES-R about 0; the converter is
  trained without the satellite. Monitor's numbers (seen): mean log10 bias of the 0.1-0.8 nm forecast, minutes 0-9, operational
  models before context: test GOES 8-15 +0.02 (78), GOES 16-18 -0.11 (17); validation +0.02 (96) / -0.09 (26); OPIF on 881 forward
  isolated flares -0.08 / -0.10. A constant shift of the forecast did not reduce MAPE on the forward flares (seen).
- Arm: X_goes_b x 0.7, X_goes_a x 0.85, bg_goes_b_24h x 0.7 for goes_sat <= 15 (x_events_harm.npz); OPIF configuration unchanged
  (converter refitted by the pool), seeds 0-4 -> p2_zscore_full_in-goes_convnn_fwd_x3s.
- Adoption rule, VALIDATION flares only: (1) on the validation flares with GOES 16+ the absolute ensemble-mean log10 bias of
  0.1-0.8 nm over minutes 0-9 is at most half that of OPIF v1, both models; (2) validation seed-mean MAPE4, arm - v1, 95 % upper end
  below +0.3 pt, both models. Both met -> the arm becomes OPIF v2; otherwise OPIF is unchanged and the bias is a stated limitation.
- Test and forward flares are scored for the arm only if it is adopted, once, and do not change the decision.

### X4 — forecast in force on all forward flares (as operated), and P15 out of sample
- Runs (fism2_repro_ctx, OPIF, merged events file): first forecast and the forecast at the next declared maximum
  (-> p2_zscore_full_in-goes_convnn_next_x4), +10 min (-> ..._d10_x4). Kim setting: P17 forecasts. Kim et al. models with GOES: X1.
- Forecast in force, per seed and band in linear units, t = minutes from the dataset peak: first forecast from minute 2; the +10-min
  forecast from minute 10 if its input is complete and no next declaration came before; from the first next declaration t_decl
  (maximum more than 5 min after the peak, as build_goes_next) F(t) = F_prev(t) + max(F_new(t - t_max) - F_prev(t_max), 0) with
  F_prev the forecast in force just before. Scored minutes 2..179. Flares: forward flares whose own maximum the armed detector
  declared within 4 min (others counted).
- Family X4-A (Holm 2): all such flares (isolated and outside the rule, no exclusion), MAPE4, forecast in force - Kim setting.
  Family X4-B (Holm 2): forecast in force - Kim et al. model (GRU / FCN) with GOES input. Sentences: "scored as operated, OPIF is more
  accurate" if both negative with Holm p < 0.05.
- Family X4-C (Holm 2) = P15 out of sample: forward flares outside the rule with t_decl < 60 min, MAPE4 from t_decl, superposition -
  stitched with F_prev = the first forecast (exactly P15). "Replicated" if both negative with Holm p < 0.05.
- Reported: isolated / outside separately, components (first forecast -> +10 min -> superposition), rule D, X class, 0.1-0.8 nm
  against the observation, superposition - single (180 min), a check that the merged run reproduces P17 and the P15 numbers.
- If X3 adopts v2 the same runs and families are repeated with the harmonized inputs (tag x4h) and labelled v2; which version the
  manuscript uses follows the X3 rule, not these numbers.

### X5 — re-issue every 10 minutes (schedule fixed: +10, +20, +30 min; nothing is selected)
- Runs: as X4 with --issue-delay 20 and 30 (-> ..._d20_x4, ..._d30_x4).
- Family X5-A (Holm 2): rebuilt test flares, MAPE4 over minutes 20..179, issues at +10/+20/+30 - issue at +10 only (seeds paired).
  Adoption: both negative with Holm p < 0.05 -> the schedule becomes part of OPIF's issue rule. Family X5-B (Holm 2): the same on
  the forward isolated flares (forecast in force incl. superposition), "replicated" if both negative with Holm p < 0.05; it does
  not decide adoption.
- Reported: gain of each issue over the one before (lead >= k), rolling forecast in force - Kim setting.
