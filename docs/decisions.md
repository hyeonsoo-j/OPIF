# Decision log (docs/decisions.md)

Format: date — decision — rationale — alternatives considered.

Editorial note (2026-11-25, public release): notes about the working environment (network access, file transfer, who did what)
were removed from the entries of 2026-11-03 to 2026-11-20; the design, decision-rule and result items are unchanged. The unedited
log is kept with the project archive (server patch_v16). Entries from 2026-11-20 (P11/P12 results) on were added after that patch.

## 2026-11-03 — Starting point: the authors' public test material only; early protocol CV96
- **Decision.** Until the open-data rebuild of the training set (2026-11-05), the only data were the authors' public Zenodo
  material: scripts, metric tables, flare lists (NGDC/HEK) and the test arrays `X_real` (96x60) and `Y_true` (96x180x4). The test
  arrays were first used as a transcribed copy quantised to 1e-4 dex and checksum-verified (`external/zenodo/xy_chunk*.txt`,
  `scripts/decode_zenodo_xy.py`); the full-precision files differ from it by at most 0.0115 % (2026-11-04).
- **Rationale.** Analyses possible with the public test material only; no measurement is fabricated.
- **Consequence → protocol "CV96".** All training-based experiments (Phase 1 proxy reproduction,
  Phase 2 sensitivity tests, Phase 3 improvements) use a **10-fold nested cross-validation over
  the 96 Zenodo test events** (`src/data/cv96.py`): outer folds stratified by class and
  interleaved in time order (fold = rank mod 10, mimicking the paper's sequential allocation);
  inner train/val split 8:1 by the same rule. Every model sees ~78 training / 8 validation events
  (paper: 772 / 96) and is scored on out-of-fold predictions for all 96 events, so the scores are
  **not** a reproduction of the paper's numbers but a like-for-like *relative* comparison under a
  10x smaller training set. The authors' own per-event scores [zenodo] are analysed separately.
- **Alternatives.** Synthetic training data (rejected: results would not be about the Sun); leave-one-out (10x more compute,
  little gain); training on the 96 events and testing on the same events (leakage — rejected).
- Superseded on 2026-11-05 by protocol "full" on the open-data rebuild (below).

## 2026-11-03 — Event metadata for the 96 test events
- Event ids (`YYYYMMDD_<class>`) are matched to the catalogue; 4 ids are ambiguous (same class twice
  on one day). Two are resolved by the isolation rule (only one candidate passes it), two by the
  rise time seen in `X_real` (flag `ambiguous_resolved_by_rise_time`; 20040119_M1.0, 20131022_M1.0).
- Flare locations exist for 33/96 events only (NGDC rows with a position + HEK 2017–2023); the HEK
  records for 2012/2014/2015 have none. Location is therefore used only with a missing indicator.

## 2026-11-03 — Test set is 96 events (paper + Zenodo), not 94
- An early task description said 94; the Zenodo archive has 96 named test events (88 M, 8 X). We use 96.

## 2026-11-03 — Window alignment: input ends at the peak minute, output starts at the peak minute
- **Evidence [zenodo].** Power-law APE is 24.2396 % for *every* test event (= 1 − 2^−α with
  α = 0.4005) and LinearReg APE is ~1e-13, so y_true[0] == x_input[−1] exactly in the authors'
  data. We therefore define input = minutes [t_peak − 59, t_peak], output = [t_peak, t_peak + 179].
- **Consequence.** The "GOES X-ray input" and the FISM2 0.1–0.8 nm target are the same series at
  the shared minute. For the fallback data path, FISM2's own 0.1–0.8 nm band (which is built
  from GOES XRS) is an acceptable proxy for the GOES input; this is recorded as a deviation.

## 2026-11-03 — Power-law baseline follows the authors' script, not the paper's prose
- `A = last input X-ray value` for all four bands (authors' script), so EUV power-law predictions
  carry X-ray amplitude; α fitted on `y/y[0]` with `t = 1..180`, `(t+1)^−α`, bounds (0.01, 5).
  We implement exactly this as `powerlaw_authors`, and additionally a physically sensible
  `powerlaw_band` variant (A = band value at peak, which for EUV is unavailable in real time —
  so it is reported only as an oracle reference).

## 2026-11-03 — Flare list sources
- 2003-01 … 2017-04: NGDC GOES X-ray reports (M/X only; `goes-xrs-report_YYYY.txt`, 2015 from the
  "modifiedreplacedmissingrows" file). 2017-04 … 2023-03: HEK `FRM_NAME = SWPC` records
  (identical to NGDC where they overlap: 2003 → 2395 records / 180 M+X in both).
  Duplicated rows in the 2006 NGDC file are dropped.

## 2026-11-03 — Hyperparameters: use Table 3 + Zenodo scripts; depth typo for FCN-w1
- Table 3 lists FCN 9.0–9.9 nm as "[268, 1072, 268], depth 3"; 3 expansions would be 5 hidden
  layers. The hidden-dim vector is authoritative (depth 2 pattern [h1,h2,h1]).
- FCN-w0 uses [230, 922, 230] (int(180·1.28098)=230, int(720·1.28098)=922).

## 2026-11-03 — CV96 finding: paper-configured recurrent models collapse with ~78 training events
- **Observation [ours].** With the paper's preprocessing (raw log10, no standardisation) and Table-3
  hyper-parameters, GRU/LSTM/RNN trained on CV96 folds predict nearly the same curve for every
  event (cross-event CC of log10 w0 at 1 min after the peak: GRU −0.18; pooled CC w0 0.34 vs
  0.91 [zenodo]); FCN-w3 (BatchNorm, lr 2.4e-3) diverges in several folds (val MSE up to 2.6).
  FCN-w0 (anchor/residual form) and the power-law baseline do reproduce the authors' scores.
- **Decision.** Keep these runs as the faithful "paper-configuration" reproduction
  (`results/repro_cv96`), and test preprocessing as Phase-2 item 5: event peak normalisation
  (`target: peaknorm`: input and targets relative to the last input sample, the peak level fed
  as a standardised static feature) and global z-score (`standardize: true`).
- **Phase-3 base (greedy, by the pre-specified rule below; `results/improve/ledger.csv`, rows P2-5).**
  GRU: peak normalisation ADOPT vs paper preprocessing; z-score and hybrid normalisation are then
  *neutral* vs peak normalisation (MAPE4 17.35 / 17.83 vs 16.94, n.s.) → base **GRU-peaknorm**.
  FCN: peak normalisation ADOPT, and z-score ADOPT vs peak normalisation (MAPE4 16.37 vs 19.05,
  p = 1e-4) → base **FCN-z**. All Phase-3 GRU-family / modern-architecture variants are compared
  with GRU-peaknorm, FCN variants with FCN-z ("one change at a time";
  configs generated by `scripts/make_p3_configs.py --base peaknorm --base-fcn zscore`).

## 2026-11-03 — Pre-specified Phase-3 decision rule
- Primary metric: per-event MAPE averaged over the 4 bands (scale-free; closest to the log-MSE
  training loss). Secondary: per-event band-mean CC, pooled CC (paper metric), log10-RMSE.
- Test: two-sided Wilcoxon signed-rank on the 96 paired per-event primary values (3-seed mean);
  paired bootstrap 95 % CI (10 000 resamples). ADOPT if the primary improves with p < 0.05 and
  band-mean per-event CC does not degrade significantly; REJECT if significantly worse;
  otherwise neutral. No multiplicity correction across ideas (exploratory); stated in REPORT.
- Amplitude augmentation (I-3) is not applicable to peak-normalised inputs (the level is a separate
  feature); I-3 uses input-noise augmentation (0.01 dex) instead.

## 2026-11-03 — I-9 foundation models not executable
- The weights of Chronos/TimesFM/Moirai (`huggingface.co`) could not be downloaded in the analysis environment;
  the PyPI packages do not ship weights. I-9 is reported as not done; mirrors of weights on
  third-party GitHub repositories were not used (untrusted provenance).

## 2026-11-04 — Final model and I-10 scope
- The individually adopted GRU-line changes (45-min window, input noise, rise-time feature) did **not**
  combine (GRU-final vs GRU-peaknorm: MAPE4 16.81 vs 16.94, n.s.; per-event CC worse, p = 4e-4) and the
  GRU-final ensemble is not better than the FCN-z ensemble (16.31 vs 16.17, n.s.; CC worse). The final
  model is therefore the **FCN-z 5-seed ensemble** (paper FCN architectures/hyper-parameters, global
  z-score of log10 input and per-band targets, mean of 5 seeds in log space; 90 % intervals by
  cross-fold conformal prediction).
- I-10 was run on the best pipeline (FCN-z; per-fold, per-band TPE, 50 trials, inner validation only):
  MAPE4 16.24 vs 16.37 (p = 0.099, neutral) → not adopted. The queued GRU-final Optuna run (~2 h CPU) was
  cancelled because GRU-final itself was rejected.

## 2026-11-04 — Full-precision Zenodo packages
- The authors' packages `0_data.zip`, `1_tune_train.zip`, `2_evaluation.zip`, `3_figures.zip` were
  extracted to `external/zenodo/raw/` (path-traversal check, no scripts
  executed). `all_model_predictions_same_ytrue.npz` is read with `allow_pickle=False`; its `event_names`
  entry is a pickled object array and is **not** unpickled (untrusted) — the event order comes from the
  checksummed transcription and is confirmed numerically (max |Δ| 5.0e-5 dex = half the rounding step).
- Uses: evaluation-code validation on all 8 authors' models (machine precision), pooled-CC bootstrap,
  physics/lead-time/D-RAP analyses of the authors' predictions. The CV96 experiments were not re-run on
  the full-precision arrays (difference 0.0115 % ≪ model errors).
- The zips contain no training/validation data, so the CV96 protocol remains necessary.

## 2026-11-04 — Open-data rebuild of the training set
- **Decision.** Write downloaders (`scripts/download/`) for LaTiS `fism_flare_hr`, NOAA GOES XRS
  1-min science files and F10.7, run on a server with access to those hosts.
- **Calibration before bulk download.** The 96 Zenodo test events fix the authors' construction:
  `calibrate.py` picks the alignment shift (±20 min), the real-time peak rule, the 0.1-nm bin set and
  aggregation per band, and the input series (FISM2 0.1–0.8 nm vs GOES XRS-B, flags, ×0.7) by minimum
  log10 error; PASS requires < 0.01 dex median error and ≥ 85 % exact peak-rule agreement.
- **Observation [zenodo].** The authors' peak minute is the FISM2 0.1–0.8 nm maximum within ±15 min for
  86/96 events (10 events peak 1–3 min earlier), so no real-time rule may reproduce every alignment.
- **Protocol "full".** `src/data/pool.py` + `run.py --protocol full`: test = the authors' Zenodo arrays
  (indices 0..95), train/val = all other downloaded events passing the isolation rule, 8:1 within class
  in time order; results in `results/<exp>_full*/`. Options: input variant, leakage exclusion window.
- **Verification.** Offline mock servers built from the Zenodo arrays with a hidden rule: calibration
  recovers bins, aggregation, shifts, input and flag handling; build matches Zenodo to < 1e-5 dex;
  resume and no-overwrite tested. CV96 results unchanged (Power-law OOF identical).

## 2026-11-04 — Server bundle; GOES short-gap interpolation
- `deploy/server/` (shipped as `server_bundle_v1/`): numbered bash steps 0–6 (network check, venv setup +
  offline tests, smoke test in a separate download root, calibration with PASS gate, full download +
  versioned build `events_latis[_vN].npz`, full-protocol experiments E1–E5, results archive).
  Verified end to end against a local mock HTTP server before the first server run.
- GOES XRS input windows: interior gaps of <= 5 minutes (flagged/missing minutes) are interpolated
  log-linearly; longer gaps leave the variant unavailable. If an input variant is still missing for some
  test events, those events keep the Zenodo input and the count is printed (instead of aborting).
- Server URLs can be overridden with FISM_LATIS_URL / FISM_GOES_LEGACY_BASE / FISM_GOESR_BASE / FISM_F107_URL.

## 2026-11-05 — Real-server calibration: X-ray band not reproducible; score on two test sets
- **Evidence [ours, server download of the 96 test events].** LaTiS timestamps are on whole minutes and
  complete; EUV bands match the Zenodo targets to 0.2–1 % (median log offset w1 +0.002, w3 +0.0015 dex with
  10 bins = 0.1 nm x lower edges 9.0..9.9 / 30.0..30.9). The 0.1–0.8 nm band does not: Zenodo / public
  FISM2 (sum x 0.1 nm over 0.15..0.75 nm) is 10^0.144 ≈ 1.39 in the decay, ≈ 1.5–1.6 around the peak
  (time-varying, so not a bin/aggregation convention), and the authors' peak minute lies 1–2 min before
  the public-FISM2 maximum in most events. GOES XRS-B matches the Zenodo shape worse (median MAD 0.036 vs
  0.005 dex). Likely a different FISM2 version of the X-ray part (inference, not verified).
- **Build rules kept as auto-calibrated** (w0 'inner'+mean ≈ x1.43, EUV per calibration, peak = GOES-B
  argmax ±15 min, input = FISM2 w0): rebuilt test events then differ from Zenodo by median |Δ| 0.016 dex (X),
  0.013 / 0.005 / 0.009 / 0.002 dex (w0..w3); 96/96 test events rebuilt.
- **Protocol "full" now scores every model on two test sets** in one training run: the authors' Zenodo
  arrays (comparison with the paper; contains the construction mismatch) and the same 96 events rebuilt
  like the training data (`*_latis.csv`; like-for-like). Conclusions about models should rest on the
  rebuilt set; differences between the two sets measure the data-version effect.

## 2026-11-05 — Full-scale re-test of the Phase-3 ledger; final model kept
- **Leakage (C1).** Removing the 163 train/val flares within 24 h of a test flare costs 0.7–0.9 MAPE4 pt
  more than removing 163 random flares (GRU-pn +0.91, p < 1e-4, Holm 0.016; FCN-pn +0.65, p 0.03) ->
  the paper's interleaved time split is optimistic by about that amount; AR-level splits are recommended.
- **Ledger at full scale (rebuilt96; Holm over 44 tests).** Rejected: 15-min window, modern architectures
  (+0.67–0.85 vs FCN-z), FCN residual (+1.4), joint FCN (+1.2), static features for GRU (+1.0), FCN Optuna
  (+0.74–0.81, validation overfit). Neutral/small: GRU residual (−0.3), input noise (−0.2..−0.4), rise-time
  feature (−0.35), 30/45-min windows, combined GRU-final (−0.2 vs GRU-pn-ens5). Early forecast: peak error
  0.22–0.24 dex, w0 APE 41–47 % — unchanged conclusion.
- **Final model.** FCN-z 5-seed ensemble kept (MAPE4 13.78/13.41, APE 7.4 %). GRU-z-optuna 3-seed ensemble
  is best on CC4 (0.812) and MAPE4 (13.28/12.87) but not significantly better on MAPE4 (p 0.14–0.17) and
  worse on APE (+0.8, p < 0.01); proposed as a complementary member (average of both) for later work.
- **Applications on full-scale predictions.** D-RAP MAE 0.10 dB for FCN/FCN-z/GRU-pn (peak error ≤ 0.01 dB),
  0.11 dB for RF/GRU (peak 0.11 dB); adaptive cross-conformal 90 % coverage 0.89–0.90 (X-class w0 0.76–0.78).
  Validation predictions are not stored by the runner, so split conformal is left for the next run.

## 2026-11-09 — GPU follow-ups (G1–G4) and the final model
- Training now runs on the least-loaded healthy GPU by default (FISM_DEVICE=auto); CPU/GPU agreement measured on
  p3_ensemble: FCN-z seed-mean dMAPE4 −0.04/−0.07 (n.s.), GRU-peaknorm −0.36 (p < 0.001, GPU better) — within the seed
  spread, conclusions unchanged. GPU runs are repeatable (identical numbers across two runs).
- AR-level exclusion removes 47 % of the training events but costs GRU-pn only +0.23 MAPE4 (vs +1.28 for the ±24 h rule);
  the time-neighbour effect is therefore attributed to same-epoch events rather than AR identity (provisional: the
  size-matched random control for N=516 is still missing — 8_run_gpu_followups.sh could not read the base event count
  because run_logs/5_experiments.log was not in the new bundle folder; fixed to fall back to the log of step 8 itself).
- GRU-z Optuna with 100 trials / 5 seeds equals the paper hyper-parameters (dMAPE4 +0.04/+0.12, n.s.) and is worse than the
  30-trial result by 0.38 (p 0.02): the 30-trial edge was validation-selection noise. Optuna re-tuning: no gain (both models).
- Final model kept: FCN-z 5-seed ensemble (MAPE4 13.70/13.32, APE 7.5 %). Operational alternative: the average of the FCN-z
  and GRU-z ensembles (MAPE4 13.39/13.02, CC4 0.80, APE 7.7–8.0 %; vs FCN-z p = 0.10).

## 2026-11-09 — Closing runs R1–R3 (bundle v4 / step 9)
- AR-level exclusion vs size-matched random removal (516 events x3): GRU-pn −0.04/−0.23 (n.s.), FCN-pn +0.95/+0.67 (p 0.01/0.08).
  Same-AR flares are not a leakage source for GRU; the ±24 h effect (+0.9–1.0 beyond random) is attributed to same-epoch events.
  Draw-to-draw spread of the random removals is 0.9–1.8 MAPE4 pt — training-set composition matters as much as model choice.
- Split conformal (validation-calibrated, 122 events): adaptive 90 % intervals cover 0.89–0.97 on the test events for all four
  final candidates; X-class w0 0.78–0.85; D-RAP dB intervals 0.86–0.94. Recommended operational interval: conf-norm on the
  GRU-peaknorm ensemble or the FCN-z+GRU-z average.
- Operational recommendation: average of the FCN-z and GRU-z ensembles (MAPE4 −0.49 vs FCN-z, p ≈ 0.01; APE unchanged);
  single-model final remains the FCN-z 5-seed ensemble. The analysis glob bug (random-control pattern matched rnd163s1) is fixed.

## 2026-11-09 — Paper-1 (operational re-design) experiments added
- Code: `--input goes_conv|goes_convnn` (GOES XRS-A/B -> FISM2 0.1–0.8 nm converter, src/models/converter.py, fitted on
  the training events; validation RMSE printed), spec option `issue_delay` (input window ends k min after the peak;
  configs/paper1_delay.yaml), notebooks/peak_detector.py (causal k-minute-no-new-maximum rule on GOES-B, latency
  distribution), split_conformal_full.py `--cond peak|class`, notebooks/analyze_paper1.py, deploy/server/10_run_paper1.sh.
  Offline-tested on the mock bundle end to end; 28 tests pass (31 after patch_v10).
- Server run 2026-11-09 (patch_v9, WORKERS 8 on a shared GPU): P1/P2a hit CUDA out of memory and P2b died with
  "Cannot re-initialize CUDA in forked subprocess". Fixes: per-job OOM -> retry on the CPU; auto device choice needs >= 2 GB
  free and spreads workers; the FCN converter is fitted on the CPU in the parent. 29 tests.
- Rerun (patch_v9, WORKERS 4): P1/P2a/P3 complete; P2b died with "Unable to handle autograd's threading in combination
  with fork-based multiprocessing" and its workers had silently fallen back to the CPU. Root cause: fitting the FCN converter
  in the parent runs optimizer steps (torch.cuda.is_available() inside Adam poisons later forks for CUDA) and backward()
  (autograd starts its device threads, which forbids fork). **patch_v10:** the FCN converter is fitted in a separate
  'spawn' process and only the weights come back (converter.py); GPU choice reads free memory/utilisation from nvidia-smi
  matched by UUID (no CUDA context on every GPU, immune to CUDA_VISIBLE_DEVICES index shifts; the broken GPU is not
  enumerated by CUDA, so `CUDA_VISIBLE_DEVICES=0,1,3,4` had silently selected GPUs 0,1,4); `FISM_REQUIRE_GPU=1` (default
  in the bundle) waits for a free GPU instead of training on the CPU; OOM retries once on a re-selected GPU, then CPU;
  `FISM_MP_CONTEXT=spawn` escape hatch; `SKIP_GPUS=<nvidia-smi index>` builds a UUID-based CUDA_VISIBLE_DEVICES.
  Regression test runs the converter + forked workers in fresh interpreters.
- **patch_v11 (same day):** notebooks/split_conformal_full.py read the validation predictions of the GOES-input experiments
  against the DEFAULT event pool; an input variant drops the train/val events without that input, so the validation rows
  shift and the residuals were mis-aligned (GOES models: conf-norm coverage 0.99, width 1.3 dex in results_full_20261109_1520).
  The pool is now loaded per input (parsed from the exp id `_in-<input>`), with a check that the validation rows are that
  pool's validation split. P5/P6 rerun with the patch. 32 tests.
## 2026-11-11 — v6 all-GPU rerun adopted; replicate-aware testing; patch_v12
- **Base code = server_bundle_v6** (derived from v11): FCN converter fitted in a spawned child AND its forward
  pass in the parent in pure NumPy (scipy erf GELU), so the parent never imports torch before the workers fork; conformal pool per
  input. Reviewed line by line against v11 and kept; the additions on top are listed below. 33 tests.
- **The v6 clean run (results_full_20261111_0151) is the reference result set.** Verified independently: no failed step, no CPU
  fallback, all prediction files complete, summary and D-RAP tables recomputed from the arrays to 3e-14.
- **Testing protocol changed.** The paired sign-flip test on event MAPE4 conditions on the trained models; a 3-seed mean moves by
  +-0.3 pt (1 sigma) when the configuration is trained again (measured: CPU-era run vs v6 GPU run). Every comparison is now tested
  with a hierarchical bootstrap over test events (paired) and training replicates (notebooks/replicate_tests.py). Replicates:
  CPU-era + GPU seeds for E/C experiments (6), 5 seeds for P experiments, random-exclusion draws pooled. Rule: no claim for a
  difference below 0.5 pt from 3-seed means; a hyperparameter search is adopted only after the search itself has been repeated.
- **Withdrawn:** the recommendation of the FCN-z + GRU-z-optuna ensemble average as the operational model (its -0.5 pt came from
  one lucky 30-trial search; the repeated search selected other hyperparameters at the same validation loss and tested 1.2 pt worse).
  Final model unchanged: FCN-z 5-seed ensemble; GRU-z 5-seed ensemble is the equal-MAPE alternative.
- **Delayed-issuance models are scored on lead >= k only**, also for D-RAP (analyze_paper1.py, replicate_tests.py section 6,
  Fig. 8). The server table of the v6 run scored them on minutes 0..179, which include minutes given as input.
- **Conformal interval width** in conformal_split*.csv (`width_norm_*_dex`) is the full width (upper - lower), not the half-width;
  texts and the Fig. 7 axis label corrected.
- **patch_v12 (for server_bundle_v6):** env.sh counts cores without OMP_NUM_THREADS (the 10 h run had WORKERS=1: nproc obeys
  OMP_NUM_THREADS, which env.sh exports as 1 before the step scripts source it again); 6_pack_results.sh also packs
  data/processed/events_latis*.npz and events_test96_rebuilt.npz (validation targets, needed for interval plots);
  10_run_paper1.sh: P4b (detector v2, `--require-rise`) and `--save-intervals` on P5; peak_detector.py v2 rule;
  split_conformal_full.py `--save-intervals`; analyze_paper1.py lead >= k scoring; replicate_tests.py; paper1_figures.py.
## 2026-11-12 — patch_v12 run checked (results_full_20261112_1001); Fig. 2 with conformal intervals; detector v2
- The patch run (P4b, P5, P6; no training; 2 min 21 s; WORKERS 8, so the nproc fix works) is adopted. Compared file by file with
  the 0151 bundle: 1,583 files byte-identical (all prediction arrays; the conformal tables were recomputed to
  the same bytes); changed: paper1_drap.csv (lead >= k scoring, equals the locally corrected table to 1e-16) and logs; new: detector
  v2 tables, conformal_intervals_none.npz, data/processed/events_latis.npz and events_test96_rebuilt.npz.
- Interval arrays verified independently (centre = ensemble mean of the prediction arrays to 2e-7 dex; coverage and width recomputed
  from lo/hi equal the tables). The delivered dataset reproduces the split (988/122/96; GOES inputs 982/122/95), the stored validation
  rows and the converter validation RMSE (0.0894 / 0.0819 dex).
- **Fig. 2** now shows the operational forecast (GRU-z behind the FCN converter) with its 90 % conformal interval, the FISM2-input
  forecast of the same architecture and both input windows, on the rebuilt test set (median M-class and largest X-class event).
  `paper1_figures.py` uses data/processed/events_test96_rebuilt.npz (server file, has the GOES input) by default.
- **Detector v2 does not solve the premature declarations** (19.8 % -> 16.3 %): only 33 of the 123 window-edge events move to the
  correct peak. Read as a property of the flares (one in six has an earlier maximum above M1 within the preceding hour), not of the
  rule; the operational design therefore keeps the detector armed and re-issues. The end-to-end evaluation of that re-arming scheme
  is not done (it needs the GOES streams on the server).
- Counts corrected in the texts: 8 X-class test events (not 9), 9 X-class validation events (was "about ten").
## 2026-11-12 — patch_v13: armed peak detector (P4c)
- Why: the first-declaration rules (P4, P4b) stop at their first declaration; 16 % of the flares are declared at an earlier
  maximum. From the pre-peak GOES windows of the delivered dataset: in 221 of those 262 events the flux later exceeds the declared
  maximum before the dataset peak, in 32 it stays below but had fallen to half in between, in 8 neither. So a detector that keeps
  running should declare the flare's own maximum for about 98 % of the flares; the server run measures it with the full streams.
- Rule (notebooks/peak_detector.py detect_all): candidate = running maximum of the episode; declared when >= M1, no new maximum
  for k minutes, and >= rise_factor x the minimum of the episode BEFORE the maximum (so a decaying tail is never declared; the
  P4b rule compared with the running minimum of the whole stream and was satisfied by the decay itself, which caused its late
  declarations). A larger later maximum is declared again ('update'); a rise by rise_factor from the post-maximum minimum while
  still below the earlier maximum starts a new episode ('new').
- "Own peak declared" = a declaration whose maximum lies within +-5 min (--own-tol) of the dataset peak; latency = minute of the
  last such declaration. All declarations are written (peak_detector_declarations_v3.csv), so other definitions can be applied later.
- The median filter of this mode is causal (trailing 3 min). The centred filter of P4/P4b uses the next minute, so the "1 min
  median latency on a 3-min median" reported for them is not a real-time gain (real-time latency 2 min).
- `--save-streams` exports the XRS-A/B streams of all events for [peak-60, peak+180) (float64): detector settings can then be
  explored without the server, and the post-peak GOES minutes needed for GOES-driven delayed-issue models are available.
- Bundle: 10_run_paper1.sh step P4c; `LIGHT=1` packs only results/full_server and the logs (results_tables_<date>.tar.gz) for
  runs that train nothing; env.sh no longer fails under `set -e` when the repo zip is absent. 41 tests.
## 2026-11-12 — patch_v13 run checked (results_tables_20261112_1150); armed detector adopted in the paper
- Run: P4c only, 72 s, failed: none. The 25 existing tables and the interval arrays are byte-identical to the 1001 bundle.
- The exported streams reproduce the server's 21,841 declarations exactly, the v2 table completely and the v1 table except 18 of
  16,040 latencies (5 events): the 2026-11-10 code evaluated the declaration also on minutes without data, the current code skips
  them. All detector numbers in the texts are therefore recomputed from the streams with the current code
  (notebooks/detector_analysis.py -> peak_detector_rules.csv); v1 on-time 80.0 %, v2 82.4 % (unchanged to 0.1 pt).
- Reported as a trade-off, not as one tuned setting: rise factor 2 (the value fixed before the run) declares the flare's own
  maximum for 96.7 %, 1.5 for 98.4 %, 1.2 for 99.3 %, with 12.1 / 13.4 / 14.6 % of the flares having earlier declarations.
  The lower factors were evaluated after seeing the result for 2, on the same events; the text says so by giving all three.
- "End-to-end" score = existing GOES-driven predictions scored from the declaration minute on (test flares: all declared at +2 min;
  MAPE4 14.34 vs 14.31). Not done: retraining with input windows that end at the declared time; forecasts for the 398 flares that
  fail the benchmark's isolation rule (25 % of all M/X flares, never used for training or testing).
- Fig. 6d is now the outcome share per rule (five rules) instead of a latency histogram: the armed detector's latency is a single
  value (k), so a histogram carries no information.
## 2026-11-12 — patch_v14: delayed issue with real-time inputs (P7), forecasts for the flares outside the isolation rule (P8)
- Why P7: the gain of issuing k minutes after the peak (P3: -0.5..-1.0 pt at k=5, -1.2..-1.4 at k=10) was measured with the
  FISM2 input, whose minutes 1..k are the target itself and are not available in real time. The two-stage operation in the paper
  (issue at the declaration, re-issue later) therefore rested on an input the operational system does not have.
- Mechanism: `run.py --issue-delay k` (FISM_ISSUE_DELAY) shifts every input window in src/data/pool.py to minutes -59+k..k.
  FISM2 inputs take the 0.1-0.8 nm target minutes 1..k (identical to the spec option `issue_delay` of P3); GOES inputs take the
  GOES minutes 1..k from data/processed/events_goes_post.npz, built by scripts/build_goes_post.py from the streams exported by
  P4c with the gap rule of the input windows (log-linear interpolation over <= 5 missing minutes). The converters are fitted on
  the shifted windows (GOES minutes -59+k..k -> FISM2 minutes -59+k..k). Targets stay minutes 0..179; scores are read for lead >= k.
- Split: the train/val assignment is made on the events usable at the peak, for every delay; events without the minutes after
  the peak are dropped afterwards. Real dataset, GOES inputs: no event lost at k=2, 2 training events at k=5, 4 at k=10; the 122
  validation events and the 95 rebuilt test events are the same for every delay. (Re-deriving the 8:1 assignment after dropping
  events moves every later event between train and val; the converter's validation RMSE then changed from 0.088 to 0.071 at k=5
  only because other events were in the validation set.)
- P7 runs: k = 2, 5, 10 x {FISM2, GOES through the FCN converter, GOES XRS-B direct} x {GRU-z, FCN-z} x 5 seeds (90 trainings).
  The FISM2 arm with seeds 0-2 repeats P3 and checks the new mechanism on the server; seeds 3-4 are new. The linear converter is
  left out (the FCN converter is the operational candidate).
- Why P8: 398 of the 1,604 M/X flares with a GOES series (25 %) fail the isolation rule (another >= M1 flare within 60 min
  before or 180 min after the peak) and were never forecast. `run.py --predict-extra` (FISM_PREDICT_EXTRA) appends those with a
  complete input and target (395 for the FISM2 input, 393 for GOES) after the train/val rows; they are predicted, never fitted,
  and saved as oofN_<model>_s<seed>.npy with extra_rows.csv (pool index, dataset row, event). The peak-issued GRU-z / FCN-z are
  retrained with the same seeds for the FISM2 input and for GOES through the FCN converter (20 trainings); their test predictions
  must agree with the existing runs (p2_zscore_full_gpu5, p2_zscore_full_in-goes_convnn_p2nn), which checks the run.
- Analysis fixed before the run:
  P7 - MAPE4 on the rebuilt test set for lead >= k, delayed vs peak-issued model of the same input and architecture, hierarchical
  bootstrap over events (paired) and seeds; 18 comparisons, Holm-adjusted within this family. Secondary: band w0 alone, D-RAP
  absorption error on the same leads, conformal coverage and width of the delayed models. The paper keeps the re-issue step only
  if the GOES-driven delayed models improve on the GOES-driven peak-issued models (interval excluding 0); otherwise the text says
  that the gain needs the FISM2 input.
  P8 - MAPE4 of the flares outside the isolation rule against the test flares per input and architecture (bootstrap over events),
  split by the reason for failing the rule (earlier flare within 60 min / later flare within 180 min / both) and by class;
  coverage of the conformal intervals calibrated on the (isolated) validation events. Caveat to report: these flares come from the
  same years as the training flares; the subset whose [-60, +180] min span overlaps no train/val event is reported separately.
- Checked before delivery (real dataset): the peak-issued pools of the five inputs are bit-identical to the previous code (sha of
  X, Y, names, split); previous and current code give identical predictions (GRU-z, FCN-z, GRU-z-d5; 2 epochs, CPU);
  `--issue-delay 5` equals the spec option `issue_delay: 5`; `--predict-extra` leaves the test and validation predictions unchanged.
- Bundle: 10_run_paper1.sh steps P7 / P8 (`go_train` repeats a failed training call once with FISM_MP_CONTEXT=spawn; finished
  models are kept), `run.py --models` selects specs of a config, LIGHT=1 also packs the folders of the steps that trained
  (PACK_EXTRA), 11_verify_all_results.sh checks P7 / P8 once started. 46 tests.
## 2026-11-12 — patch_v14 run checked (results_tables_20261112_1355); P7 / P8 analysed as planned and adopted
- Run: P7 + P8, 28.5 min, 110 trainings on GPU (8 workers; 88 worker processes, all cuda), failed: none, no retry. The 30 existing
  tables are byte-identical to the 1150 bundle. FISM2 arm, seeds 0-2: 54/54 files bit-identical to P3. P8 validation predictions
  bit-identical to the existing peak-issued runs; test predictions within 2e-6 dex (inference batch now includes the extra rows).
  events_goes_post.npz, converter validation RMSE and the splits equal the local values.
- Analysis = notebooks/analyze_p7_p8.py, as fixed before the run. Its conformal routine reproduces the server's interval arrays to
  2.4e-7 dex; the headline numbers were recomputed with plain numpy (no project helpers) and agree to all printed digits.
- Decision rule applied: "keep the re-issue step only if the GOES-driven delayed models improve on the GOES-driven peak-issued
  models (interval excluding 0)". Outcome is mixed and is reported as such: at +10 min FCN-z improves with every input (Holm-adjusted
  p 0.002-0.02); GRU-z does not in MAPE4 (-0.68 [-1.83, 0.56] behind the FCN converter) but does in the 0.1-0.8 nm band (-6.0
  [-9.8, -2.2], adjusted p 0.03). Nothing at +2 min; nothing significant after adjustment at +5 min. The paper therefore states a
  sequence "first issue at detection with the peak-issued model, re-issue at +10 min", and no longer a 5-min update.
- The 5-seed FISM2 arm replaces the 3-seed P3 numbers for FCN-z / GRU-z in the texts. The GRU-z gain at +5 min that was reported as
  significant with 3 seeds (-0.77 [-1.52, -0.01]) is -0.62 [-1.39, 0.15] with 5 seeds; the text was corrected.
- Not pre-specified, labelled as such in the texts: delayed GOES-driven models vs the peak-issued FISM2-input model on the same
  leads (+0.4 / +0.3 pt at +10 min, intervals include 0).
- P8: the prevalence-weighted MAPE4 (about 16.0 % for the operational GRU-z) uses the share 398 / 1,604 and the seed-mean MAPE4 of
  the two groups (14.66 and 20.16); it is an estimate for flares with a complete input and target.
- Figures: new Fig. 9 (figures/paper1_v5/fig9_reissue_nonisolated.png); Fig. 8a now shows the GOES-driven delayed rows (P7) instead
  of the FISM2-input ones; Figs. 2-7 are byte-identical to v4. 47 tests (new: the analysis script on synthetic predictions).
## 2026-11-12 — recalibration of the intervals for all flares (design fixed before computing anything)
- Question: the 90 % intervals are calibrated on the 122 validation flares, which are all isolated. On the flares outside the
  isolation rule they cover 73-75 % of the 0.1-0.8 nm minutes (P8). Does a calibration set that represents all M/X flares restore the
  nominal coverage, and what does it cost in width? No training: the predictions of P8 (oofN_*, never used for fitting) are used.
- Which condition is allowed: whether a later flare will follow inside the 180-min window is not known at the issue time, so the
  intervals cannot be conditioned on the isolation status. One interval is calibrated for the whole flare population.
- Method: the existing conf-norm rule (per band x 30-min block, scores |r| / (sd + s0), 90 % quantile over the event-minutes of the
  calibration events) with event weights. Calibration events = the 122 validation flares (isolated) + flares outside the rule; the
  weights make the weighted share of the flares outside the rule equal to their share of all flares, p = 398 / 1,604 = 0.248 (each
  validation flare (1 - p) / 122, each flare outside the rule p / n). Weighted quantile = smallest score whose cumulative weight times
  n / (n + 1) reaches 0.90, which is the existing quantile when the weights are equal (checked in the code). s0 = median ensemble
  spread of the calibration events (unweighted).
- Evaluation without reuse: the flares outside the rule are grouped into clusters (successive peaks less than 24 h apart stay in one
  cluster), the clusters are assigned alternately to two folds in time order, and each fold is evaluated with intervals calibrated
  on the validation flares + the other fold. The isolated test flares are evaluated with the validation flares + all flares outside
  the rule. Reported: coverage and width (0.1-0.8 nm and four-band mean) for the test flares, the flares outside the rule (all, by
  reason, by 30-min block) and the population-weighted mean (1 - p) x test + p x outside, for the isolated-only and the all-flare
  calibration; four model / input combinations of P8, the operational GRU-z being the headline.
- Sensitivity, reported next to the main result: folds = first / second half of the clusters in time; unweighted pooling.
- What goes in the paper: the all-flare calibration is described as the operational calibration if the population-weighted
  0.1-0.8 nm coverage of the operational models lies in 0.88-0.92; the per-group coverages and the width are reported whatever they
  are (one interval for both groups is expected to over-cover the isolated and under-cover the other flares).
## 2026-11-12 — recalibration for all flares: result and decision
- Computed exactly as fixed above (notebooks/analyze_p7_p8.py -> paper1_p8_recal.csv, paper1_p8_recal_blocks.csv); 127 time clusters,
  folds 214 / 179 flares (GOES input). With equal weights the routine returns the existing intervals (asserted in the code). The
  headline numbers were recomputed with separate code (own weighted quantile, own folds) and agree to four decimals.
- Result (0.1-0.8 nm coverage, isolated-only -> all-flare weighted): population-weighted 0.895 -> 0.922 (operational GRU-z),
  0.879 -> 0.909 (operational FCN-z), 0.871 -> 0.907 and 0.868 -> 0.908 (FISM2 input); flares outside the rule 0.73-0.75 -> 0.78-0.80;
  isolated test flares 0.91-0.95 -> 0.95-0.97; population-weighted width +17.5 / +17.7 / +22.6 / +20.7 %.
- Adoption rule (population-weighted coverage of the operational models in 0.88-0.92): met by FCN-z (0.909), missed by GRU-z by
  0.002 (0.922). Applied as written: the all-flare calibration is NOT adopted as the operational calibration. It is reported as a
  result, because it shows what calibration can and cannot do: it restores the marginal coverage and cannot cover flares that have
  not happened at the issue time.
- Consequence for the text: the interval is stated to be valid until the detector declares the next flare; the remedy named in the
  paper is a new issue at that declaration. That re-issue scheme itself is still not evaluated (next optional step: score only the
  minutes before the next declaration).
- The calibration compared here is one interval for the whole population. A calibration conditional on something known at the issue
  time (e.g. an earlier flare within the last hour) was considered and not run: the under-coverage sits in the flares followed by
  another flare (0.69-0.71), which no quantity available at the issue time identifies.
## 2026-11-12 — re-issue at the next declaration: evaluation design (fixed before computing anything)
- Question: the text now says that a forecast (and its interval) is valid until the detector declares the next flare, and that a new
  forecast is issued then. How good are the forecasts over the minutes for which they are in force? No training; P8 predictions,
  the retained (isolated-flare) intervals and the exported GOES streams are used.
- Next declaration: the armed detector of P4c (k = 2, rise factor 2, raw XRS-B stream of [peak-60, peak+180)) is run on each flare;
  the next declaration is the first declaration whose maximum lies more than 5 min after the dataset peak (the definition of "another
  flare declared inside the window" used in P4c). T = its declaration minute relative to the dataset peak, 180 if there is none.
  The forecast issued at the peak is in force on minutes 0..T-1 ("valid minutes"); the later minutes belong to the next forecast.
- Scores on the valid minutes, pooled over event-minutes (each minute a forecast is in force counts once): MAPE4, MAPE of the
  0.1-0.8 nm band, coverage of the 90 % interval calibrated on isolated flares (0.1-0.8 nm and four-band mean). MAPE is computed per
  seed and averaged, coverage uses the 5-seed ensemble interval, as elsewhere. Groups: isolated test flares; flares outside the rule
  (all, by reason); all flares = the two groups combined with weights (share of the group) x (mean number of valid minutes), share of
  the flares outside the rule p = 398 / 1,604. Intervals: bootstrap over events (and seeds for MAPE). Flares without a GOES stream
  (1 test flare, 2 flares outside the rule for the FISM2 input) are left out. Reference: the same flares on all 180 minutes.
- Also reported: share of flares with a next declaration, median T, share of event-minutes in force; the last 10 valid minutes
  before the next declaration against the earlier valid minutes (the rise of the next flare precedes its declaration); 30-min
  blocks; rise factors 1.5 and 1.2 as sensitivity.
- Not evaluated here: the forecasts issued at the next declarations. A next flare that is a catalogued M/X flare is one of the flares
  already scored (as a test flare or a flare outside the rule, with its own valid minutes); declarations of maxima that are not in the
  catalogue have no forecast in this data set.
- Text rule: the paper says that re-issue restores the nominal coverage only if, for both operational models, the 0.1-0.8 nm
  coverage on valid minutes is >= 0.88 for all flares and >= 0.85 for the flares outside the rule. Otherwise it says that re-issue
  reduces but does not remove the loss and gives the numbers.
## 2026-11-12 — re-issue at the next declaration: result and decision
- Computed as fixed above (notebooks/analyze_p7_p8.py -> paper1_p8_reissue*.csv). The next declarations equal those of the server's
  declaration table (peak_detector_declarations_v3.csv, k = 2, raw) for all 488 flares; the pooled scores were recomputed with
  separate code and agree to four decimals. No flare had to be left out for a missing stream.
- A bug found while reading the first output and fixed before any number was used: the bootstrap of the full-window rows resampled a
  single event (the mask of the uncensored case had one row), so their intervals did not contain the point values. Point values
  were unaffected. The test now requires every interval to contain its point value.
- Result (0.1-0.8 nm coverage, all 180 min -> minutes in force): flares outside the rule 0.737 -> 0.829 and 0.730 -> 0.827 (operational
  GRU-z / FCN-z), 0.727 -> 0.843 and 0.745 -> 0.853 (FISM2 input); all flares 0.895 -> 0.936, 0.879 -> 0.918, 0.871 -> 0.917, 0.868 -> 0.908.
- Text rule applied as written: all flares >= 0.88 holds for both operational models, flares outside the rule >= 0.85 does not
  (0.829, 0.827). The paper says that re-issue removes more than half of the coverage loss of the flares outside the rule, not all of it.
- Added after seeing the tail table, and labelled descriptive: the minute-by-minute coverage aligned on the next declaration
  (paper1_p8_reissue_aligned.csv, Fig. 10b). It shows where the remaining loss is: the rise of the next flare, which precedes its
  declaration (2 min after its maximum) by 10-20 min.
- Not done: a rule that ends the forecast at the onset of the next rise (the armed detector already tracks the rise from the
  post-peak minimum); forecasts issued at declarations of maxima that are not catalogued flares.
- Figures: new Fig. 10 (figures/paper1_v6/fig10_reissue_validity.png); Figs. 2-9 byte-identical to v5.
## 2026-11-19 — three open points after the seminar deck: design fixed before computing (no server run)
Chosen on 2026-11-19: (1) evidence on the real-time data, (2) the rise of the next flare, (3) the X-class intervals. (1) is a
literature / documentation check and has no analysis design. (2) and (3) use the arrays of the 1355 bundle and the GOES streams only.
### (2) forecast ended at the onset of the next rise (notebooks/analyze_rise_xclass.py -> paper1_onset*.csv)
- Stream: raw 1-min XRS-B (peak_detector_streams.npz), as for the detector. Onset minute O_r of a forecast = first minute t >= 1 after
  the dataset peak with b_t >= r * min(b_0 .. b_t) (running minimum since the peak, the peak minute included); causal, no knowledge of
  what follows. r in {2, 1.5, 1.2} (the set of 2026-11-12).
- The forecast is in force on minutes 0 .. E_r - 1 with E_r = min(O_r, T), T = minute of the next declaration (armed detector, k = 2,
  rise factor 2: the rule of 2026-11-12, unchanged). After the onset no forecast is in force until a new one is issued.
- Scores as on 2026-11-12 (in_force(): pooled over event-minutes in force; coverage CI from an event bootstrap, MAPE CI from events
  and seeds; population combination with the share 398 / 1604 and the minutes in force), groups: isolated test flares, flares outside
  the rule (all / reason), all flares. Models GRU-z and FCN-z, operational input (GOES + FCN converter) and FISM2 input.
- Cost, reported next to every coverage: share of minutes in force; share of flares whose forecast is ended by an onset; and the
  0.1-0.8 nm coverage of the minutes that the onset rule discards (between E_r and T), separately for flares with and without a
  declared next flare. The second case shows how many good minutes are thrown away for rises that never become an M-class flare.
- Text rule: the onset rule replaces the declaration rule in the paper only if, for the largest r of the three that does so, both
  operational models reach a 0.1-0.8 nm coverage in force >= 0.85 for the flares outside the rule and >= 0.88 for all flares, AND
  the isolated test flares keep >= 90 % of their minutes in force (declaration rule: 97.6 %). Otherwise the declaration rule stays
  and the paper gives the trade-off.
### (3) X-class intervals (same script -> paper1_xclass*.csv)
- Events: X-class flares never used for fitting or calibration of the model under test: the test X flares and the X flares outside
  the isolation rule (25 in the data set; those with a complete GOES window for the operational input). Minutes in force under the
  declaration rule, so that a later flare is not counted as a miss of the class. Reference in every table: the M-class flares of the
  same group on the same kind of minutes. Band 0.1-0.8 nm (4-band coverage reported next to it).
- (A) descriptive, current intervals: coverage by class and 30-min block, share of the misses above / below the interval, coverage
  in bins of the peak class (M1-M2, M2-M5, M5-X1, >= X1), mean interval half-width against mean absolute error (dex) by class.
- (B) calibrations compared on these events: M0 current (conf-norm, 122 validation flares, no conditioning); M1 class-conditional
  on the validation flares (9 X); M2 peak-localized: weighted conformal quantile with weights exp(-d^2 / 2h^2), d = difference of
  log10 XRS-B at the peak between the calibration flare and the flare forecast, h = 0.3 dex (0.2 and 0.5 as sensitivity); M3
  class-conditional with a larger calibration set: validation flares + flares outside the rule (their minutes in force only), the
  flares outside the rule evaluated out-of-fold (time clusters of 2026-11-12, two folds), the test flares with all of them.
- "Class deficit" = coverage(M) - coverage(X), pooled over the test flares and the flares outside the rule, minutes in force.
  Text rule: a calibration is called a remedy only if, for both operational models, the deficit is <= 0.03, the M-class coverage of
  the isolated test flares stays within 0.88-0.96, and the X-class coverage CI (event bootstrap) is reported; the width change for
  X and M is given with it. Otherwise the paper keeps M0 and states the X-class deficit with its interval.
## 2026-11-19 — onset rule: first result, and one variant added after seeing it (descriptive)
- Computed as fixed above. Declaration-rule rows equal paper1_p8_reissue.csv exactly (24 rows). Onset r = 2: coverage in force of the
  flares outside the rule 0.829 -> 0.872 (operational GRU-z), 0.827 -> 0.868 (FCN-z), all flares 0.954 / 0.933; but the isolated test
  flares keep 83.1 % of their minutes in force (declaration 97.6 %): 42 % of them have a factor-2 rise from the post-peak minimum that
  never becomes an M-class flare, and the forecast covered 0.92 of the minutes given up there. Text rule applied as written: the
  coverage conditions hold for r = 2, the 90 % condition does not -> the declaration rule stays; the paper gives the trade-off.
- Added now, before computing it, and to be labelled as added afterwards: the same onset rule with a floor on the flux, i.e. onset =
  first minute with b_t >= 2 * running minimum AND b_t >= floor, floor in {C3, C5, M1} (3e-6, 5e-6, 1e-5 W m^-2), to see whether rises
  that stay small can be ignored. C5 is the one looked at first; the other two show the sensitivity. Same scores, same text rule.
- X-class tables computed as fixed above. On the minutes in force the X-class flares are not covered worse than the M-class ones
  (operational GRU-z 0.912 vs 0.860, FCN-z 0.888 vs 0.854; deficit M - X = -0.052 / -0.035), so by the text rule there is nothing to
  remedy and M0 stays. The pre-specified peak-class bins show the weak spot elsewhere: M5-X1 (45 flares) 0.75. Added now, before
  computing it and to be labelled descriptive: the coverage per peak-class bin for each calibration (does a peak-localized or
  class-conditional calibration repair M5-X1?).
## 2026-11-19 — patch_v15: design fixed before the run (P9 training with the flares outside the rule; P10 archive probe)
- Why: two questions a referee will ask. (i) The flares outside the isolation rule have MAPE4 ~20 % with models trained on isolated
  flares only: does training on them help? (ii) All GOES inputs so far are the science-quality archive (3-day latency): what does the
  operational archive look like? (ii) needs the file layout first, so this patch only probes it (P10, no analysis).
- P9 folds: the flares outside the rule that have a complete input and target, in time order, clustered with the 24-h gap rule of
  2026-11-12; fold = cluster index mod 2 (computed in src/data/pool.py, written to extra_rows.csv). Run f (0, 1): training rows = the
  isolated training flares + the flares outside the rule of fold f; validation rows unchanged (122 isolated flares, so early stopping and
  the interval calibration stay as they are); the converter stays fitted on the isolated training flares (identical to P8).
  GRU-z and FCN-z, seeds 0-4, inputs FISM2 and GOES + FCN converter: 2 x 2 x 2 x 5 = 40 GPU trainings.
- Scores: flares outside the rule out-of-fold only (fold 1 - f of run f); isolated test flares from both runs (mean of the two runs
  per seed). Baseline = the P8 runs (same seeds, same events). MAPE4 difference P9 - P8 with the hierarchical bootstrap over events
  (paired) and seeds (rt.hboot); Holm over the 8 comparisons (2 inputs x 2 models x {outside, test}). Next to it, descriptive: 0.1-0.8
  nm MAPE, MAPE4 and 0.1-0.8 nm interval coverage on the minutes in force (declaration rule, intervals calibrated on the validation
  flares), per reason for failing the rule.
- Text rule: the paper says that training on all flares helps only if, for BOTH operational models, MAPE4 of the flares outside the
  rule falls with adjusted p < 0.05 and the 95 % interval of the change for the isolated test flares does not lie entirely above 0.
  Then the operational numbers are re-stated with these models. Otherwise the paper reports the change and keeps the present models.
- The analysis script (notebooks/analyze_p9.py) is written when the results are back and follows this entry.

## 2026-11-20 — P9 result (patch_v15 run of 2026-11-20 09:42-09:52, results_tables_20261120_0952): training with the flares outside the rule does not help
- Run check: 40 trainings, all on GPU (32 trainer lines "device: cuda", none "cpu"; cuda:0-3), "finished. failed: none", the four P9
  folders PASS in 11_verify_all_results.sh. Training rows 1204 / 1167 (FISM2 input, fold 0 / 1) and 1196 / 1161 (GOES + FCN converter):
  988 + 216 / 179 and 982 + 214 / 179 as designed; validation rows unchanged (122). Folds in the result files equal those of
  src/data/pool.py and no 24-h time cluster is split between the folds (asserted in the script).
- Script: notebooks/analyze_p9.py, written after the run and following the entry of 2026-11-19. One reading had to be fixed while writing:
  "isolated test flares from both runs (mean of the two runs per seed)" = the mean of the two runs' event scores (MAPE4, errors, inside-the-
  interval flags), not a forecast averaged over the two runs (that would be a 2-model ensemble against a single baseline model).
  Test set of the family = the rebuilt test flares (95 with a GOES input, 96 with the FISM2 input), as in every operational table.
- Family of 8 (MAPE4 over all 180 min, P9 - P8, hierarchical bootstrap over events and seeds, n = 10000, Holm):
    GOES + FCN converter (operational)   outside the rule, out-of-fold (393)      isolated test flares (95)
      GRU-z   20.16 -> 20.22  +0.06 [-0.51, +0.68] p_adj 1.00     14.66 -> 15.51  +0.84 [+0.13, +1.62] p 0.022, p_adj 0.15
      FCN-z   20.56 -> 20.17  -0.39 [-0.87, +0.08] p_adj 0.61     15.42 -> 15.61  +0.19 [-0.26, +0.70] p_adj 1.00
    FISM2 input (benchmark)              outside (395)                            isolated test flares (96)
      GRU-z   18.29 -> 18.07  -0.22 [-0.73, +0.28] p_adj 1.00     13.47 -> 13.84  +0.37 [-0.23, +1.00] p_adj 1.00
      FCN-z   19.03 -> 18.95  -0.08 [-0.54, +0.37] p_adj 1.00     13.47 -> 14.12  +0.65 [+0.26, +1.05] p_adj 0.0096
  No comparison shows a fall for the flares outside the rule; the only adjusted-significant change is a rise for the isolated test
  flares (FCN-z, FISM2 input). 5-seed ensembles (not in the family): operational GRU-z test 14.31 -> 15.14 (+0.83 [+0.36, +1.31]),
  outside 19.88 -> 19.94; operational FCN-z test 15.24 -> 15.44, outside 20.39 -> 19.99 (-0.40 [-0.76, -0.03], unadjusted).
  zenodo96 (FISM2 input, not in the family): GRU-z +0.25 [-0.39, +0.86], FCN-z +0.63 [+0.23, +1.05].
- Text rule (both operational models: outside falls with adjusted p < 0.05 AND the test interval not entirely above 0): NOT met
  (GRU-z: outside +0.06, p_adj 1.00, test interval entirely above 0; FCN-z: outside -0.39, p_adj 0.61). The paper reports the change
  and keeps the present models (trained on the isolated flares). No operational number is re-stated.
- Descriptive, minutes in force (declaration rule), flares outside the rule, operational GRU-z / FCN-z: MAPE4 19.96 -> 20.26 / 20.29 ->
  19.97; 0.1-0.8 nm MAPE 44.4 -> 45.2 / 44.7 -> 43.9; 0.1-0.8 nm coverage 0.829 -> 0.842 / 0.827 -> 0.861 (FCN-z with intervals 14 % wider:
  0.683 -> 0.776 dex); all flares (population-weighted) coverage 0.936 -> 0.931 / 0.918 -> 0.921. By reason the change of MAPE4 (all 180
  min) of the operational models is within +-0.8 points (FISM2 input: 'both' -1.4 / -0.9, 41 flares); X class (25 flares) +1.9 / +0.8.
- Check that the added flares were used: on the flares a run was trained on (in-fold) MAPE4 is 18.2 / 18.4 against 20.2 / 20.6 without
  them, so the fit to those flares changed; the gain does not carry over to the other fold.
- Added after the result (post hoc, descriptive; paper1_p9_bias_posthoc.csv): signed error of log10 0.1-0.8 nm by 30-min block. For the
  flares outside the rule the under-prediction at 150-180 min shrinks from -0.219 to -0.176 dex (GRU-z) and -0.237 to -0.206 (FCN-z):
  the models raise the late part of every forecast a little. For the isolated test flares the same shift moves the bias from -0.032 to
  +0.002 (GRU-z) and adds error (0.1-0.8 nm MAPE 32.0 -> 34.4, +2.41 [+0.25, +4.90]). Reading: the error of these flares comes from a
  later flare that the 60 input minutes do not announce; more examples of it cannot be turned into a better forecast, only into a
  higher average tail. This supports handling them by the validity range and the re-issue, not by training.
- Independent re-computation (a separate script without project code): the 8 differences agree to 4 decimals, the
  intervals to the bootstrap noise (<= 0.03); MAPE in force of the operational models agrees to 3 decimals. The P8 rows of
  paper1_p9_inforce.csv equal the declaration rows of paper1_onset.csv exactly.

## 2026-11-20 — public-source check of the benchmark input and of real-time data
- The paper (Section 2.2 and the Availability Statement) says the input is real-time GOES 0.1-0.8 nm irradiance obtained from NOAA NCEI
  and the target is FISM2 from LISIRD. The authors' own package on Zenodo reads the input from files "input/w0/<split>/input_*_w0.txt"
  under their "fism2/data" tree, next to the outputs of the four bands (loader docstring: "log10(w0 X-ray flux), 60 timesteps"), and its
  README labels the array "GOES X-ray input sequences". In the arrays the last input value equals the first 0.1-0.8 nm target value for
  all 96 test flares, and the input follows the public FISM2 0.1-0.8 nm series (rms 0.032 dex) and not the NCEI science-quality XRS-B
  (rms 0.185 dex; ratio 0.71 an hour before the peak, 1.33 at the peak). What can be stated: the benchmark input is the FISM2 0.1-0.8 nm
  band (which FISM2 derives from GOES XRS-B), not the GOES XRS-B value a forecaster receives. Nothing more is claimed.
- FISM2 in real time: no public document found gives a latency or a real-time release of the FISM2 flare product (LASP space weather
  page, FISM2 ReadMe, 2021 Space Weather Workshop abstract, Woods et al. 2026 Solar Physics; the FISM2 paper pages could not be read).
  LASP only states that the flare product uses "GOES/XRS-B and its derivative" as proxies. The paper itself says FISM2 "does not
  currently provide operational real-time forecasts". Not established either way -> measured directly by the next patch (P12: the
  latest time stamp the public LaTiS service returns).
- GOES XRS in real time: NOAA's GOES-R XRS L2 ReadMe (6 Oct 2026): science-quality data "latency of three days or less"; operational
  data latency one day in the archive, with "significant issues that are not retroactively corrected" (static dark count against a
  time-dependent one in the science data). Users Guide: GOES 8-15 operational data carry the SWPC factors 0.7 (XRS-B) and 0.85 (XRS-A);
  GOES-R data do not. Woods et al. (2026) quote about 60 s latency for the operational XRS products used in real time.
- Related work found in the search: Yi et al. 2026 (arXiv 2608.20062) nowcast the PEAK flux of an ongoing flare from the preceding 60
  minutes of 1-min GOES 0.1-0.8 nm flux (attention LSTM), train on science-quality data and run on the SWPC real-time JSON feed. Same
  input convention and the same train-on-science / run-on-real-time practice as here; it stops at the peak, where this work starts.
  It gives no numbers for the difference between real-time and science-quality data.

## 2026-11-20 — patch_v16: design fixed before the run (P11 operational GOES inputs; P12 latest FISM2 time stamp)
- Why: every GOES input so far is NOAA's science-quality archive, released up to three days late. A forecaster receives the
  operational stream. NOAA archives it (P10 probe of 2026-11-20, 17 of 17 directories listed): GOES 16-18 daily files
  .../goesNN/l2/data/xrsf-l2-avg1m/YYYY/MM/dn_xrsf-l2-avg1m_gNN_dYYYYMMDD_v*.nc next to the science files; GOES 8-15 monthly files
  .../goes-space-environment-monitor/access/avg/YYYY/MM/goesNN/{netcdf,csv}/gNN_xrs_1m_YYYYMMDD_YYYYMMDD.{nc,csv}.
  The content of the GOES 8-15 files could not be inspected before the run, so the reader accepts the
  variable names of both generations, fetches the netCDF and the text file of each month (falling back to the text file if the netCDF
  file cannot be read), and the build step prints what it found; a wrong reading shows in the ratio table of (a).
- Operational input of a flare: the operational 1-min XRS-A/B of the satellite of its science-quality input, on the same minutes
  (dataset peak - 60 .. + 179). GOES 8-15: divided by the SWPC factors 0.7 (XRS-B) and 0.85 (XRS-A), which NOAA documents and a
  real-time user knows. Fill values and minutes with a non-zero quality flag are missing; interior gaps of <= 5 min are filled as in
  the dataset. Time stamps are used as archived ("as is"). Because the two archives may stamp a minute differently, the build step also
  estimates ONE integer lag per satellite (-2 .. +2 min, smallest median |dlog10| against the science input minutes; ties -> the lag
  nearest 0) from the isolated training/validation flares only (no test flare, no flare outside the rule) and writes "aligned" windows;
  if every lag is 0 they are not used.
- Run P11: GRU-z and FCN-z, GOES + FCN converter, seeds 0-4, trained exactly as P8 (science-quality inputs; converter fitted on the
  isolated training flares). The SAME trained model predicts the rebuilt test flares and the flares outside the rule with the
  science-quality input (oofL, oofN, as in P8) and with the operational input (twin rows -> oofO). 10 GPU trainings.
- Scores (script written when the results are back, following this entry):
  (a) inputs: share of flares with a complete operational window; log10 ratio operational / science over the 60 input minutes (median,
      rms, share of minutes with |d| > 0.05 dex) by satellite series (8-12, 13-15, 16-18); lag per satellite.
  (b) forecasts, family of 4: MAPE4 (all 180 min) operational - science input, same model and seed, flares with both inputs,
      2 models x {isolated test flares, flares outside the rule}; hierarchical bootstrap (events paired, seeds), Holm.
  (c) descriptive: 0.1-0.8 nm MAPE; minutes in force (declaration times of the science stream, as before): MAPE4 and coverage of the
      intervals (calibrated on the validation flares with science inputs); the detector on the operational stream (own peak declared,
      latency, earlier declarations) next to the science stream.
- Text rule: the paper says the forecasts hold with operational data if, for BOTH models, the upper end of the 95 % interval of the
  MAPE4 change on the isolated test flares, with as-is time stamps, is below +0.5 points (a quarter of the cost of replacing the FISM2
  input by GOES, +1.96). If only the aligned windows meet this, the paper says so and gives the lag as a time-stamp convention to apply.
  Otherwise the change is reported as the cost of real-time data, and a converter fitted on operational data is the follow-up.
- P12: latest time stamp of the public FISM2 flare product. The LaTiS service is asked for 0.1-0.2 nm in one 10-min window (12:00 UT)
  per day, going back from the run day by 0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180, 270, 365 days, then every day between
  the last empty and the first filled one. Result: the most recent day with data and its distance to the run day. No rule: a measured
  fact for the text (it answers whether the benchmark input could be had in real time).

## 2026-11-20 — P11 / P12 results (patch_v16 run, results_tables_20261120_1122) and decision
- (a) Inputs: a complete operational window exists for 90 of the 95 rebuilt test flares with a GOES window and 381 of the 393 flares
  outside the rule (15 of the 17 missing are GOES-13 months without operational files in the archive). XRS-B agrees with the
  science-quality value to rms 0.015-0.017 dex (median difference 0.000); the estimated lag is 0 min for all 9 satellites, so the
  aligned windows are not used. XRS-A differs more (rms about 0.15 dex; GOES 8-12 a constant 0.146 dex lower).
- (b) MAPE4 change, operational - science input, same model and seed, isolated test flares (90): GRU-z +0.17 [-0.13, +0.45],
  FCN-z +0.15 [-0.10, +0.38]; flares outside the rule: -0.05 for both. With independently resampled seeds the intervals widen to
  [-0.58, +0.97] and [-0.21, +0.49]; the pre-specified scoring pairs the seeds because both predictions of a seed come from the same
  weights.
- (c) 0.1-0.8 nm MAPE of the test flares +0.8 / +0.9 points (32.7 -> 33.5, 33.7 -> 34.4); coverage in force 0.959 -> 0.957 and
  0.936 -> 0.932; the detector on the operational stream declares the own peak for 96.3 % of 1,540 flares (science stream 96.6 %),
  with the same declaration minute for 95.0 %.
- Decision (text rule above): both upper ends are below +0.5 with as-is time stamps -> the paper states that the forecasts hold with
  the archived operational data, and that real-time gaps and late samples are not covered by this test.
- P12: the latest day with data in the public FISM2 flare product was 8.1 days before the run day (one measurement, 2026-11-20).

## 2026-11-25 — analyses requested by the internal review (no training); results
Designs as written in the review before computing; scripts `notebooks/si_*.py`, outputs in the Supporting Information.
- Assignment: the GOES-input pools drop the 6 flares without a GOES window before the 8:1 assignment -> 982 / 122; 867 training and
  7 validation flares are common with the FISM2-input pool (988 / 122). Disclosed in the paper; control experiment 1 below.
- Converter gain on the validation flares (same models; validation flares also stop the training, so not a clean test):
  FCN converter - GOES direct -0.36 [-0.90, +0.17] (test -0.76), GRU-z -0.00; test + validation (217) -0.54 [-0.94, -0.13].
  The paper no longer states "recovers about 40 %"; the test-flare gain is reported as found on the test flares.
- Level / shape: after removing one log10 offset per flare and band, GOES direct - FISM2 input drops from +2.05 to +0.14 (GRU-z) and
  +2.17 to +0.09 (FCN-z) points; the cost of the real-time input is a level, not a decay-shape, cost.
- Closed-form baselines on the 95 test flares, GOES input: training-mean profile 29.6, log regression on the last value and the
  window minimum 19.3, ridge regression of the 720 log targets on the 60 log inputs 16.6 (FISM2 input 29.8, 18.7, 15.0).
- Coverage at nominal 0.5 / 0.8 / 0.9 / 0.95 (0.1-0.8 nm, operational GRU-z): 0.51 / 0.85 / 0.95 / 0.97; FCN-z 0.49 / 0.84 / 0.93 / 0.96.
- Detector threshold on the list scale (A5; rule fixed in the review: keep the text if the own-peak share changes by < 2 points and
  coverage in force by < 0.02): own peak 96.7 -> 96.5 %, median latency 2 min unchanged, declarations not matching a listed M/X flare
  0.17 -> 0.07 per 4-h window, coverage in force changes <= 0.003 -> text kept, scale explained.
- Absorption reference scale (A2): with GOES XRS-B instead of the FISM2 band as the D-RAP input, the reference absorption itself
  changes by 0.09 dB on average (27 daytime test flares) and the forecast error becomes 0.16-0.17 dB -> Section 4.6 reads as error
  propagation, not as accuracy of an absorption forecast.
- Not done here: the detector on continuous GOES series (A1, needs full-day files); a time-extrapolation split (control 2) and an
  XRS-B target (control 3) are kept for the revision or follow-up work.

## 2026-11-25 — control experiment 1: design fixed before the run (FISM2 input with the GOES assignment)
- Why: the published comparison "GOES input - FISM2 input" (+1.96 [1.13, 2.82]) and "FCN converter - FISM2 input" (+1.20) mix the
  input with a slightly different train/validation assignment (6 flares removed before the round robin in the GOES pools).
- Run: `run.py --exp p2_zscore --protocol full --seeds 0,1,2,3,4 --split-like-goes --tag c1` (FISM2 input; `FISM_SPLIT_LIKE_GOES=1`
  assigns train/val among the flares with a GOES window only, which reproduces the GOES-pool assignment exactly; checked: 982 / 122,
  identical sets). Five architectures x five seeds, 25 GPU trainings (`deploy/server/12_run_control1.sh`).
- Family (Holm, 2): GOES direct - FISM2(c1), FCN converter - FISM2(c1); MAPE4 on the 95 rebuilt test flares with a GOES window;
  hierarchical bootstrap, flares paired, seeds of every model resampled independently, 10,000 replicates
  (`notebooks/control1_analysis.py`). Also: the benchmark-path interval re-calibrated on the now shared 122 validation flares.
- Decision rule: if the new GOES direct - FISM2 difference is within +-0.3 points of +1.96, the text keeps its sentence and only
  the numbers change; otherwise both values are reported and "about 2 points" is revised.

## 2026-11-25 — control experiment 1: result
- Run on the GPU server (4 GPUs, 25 trainings in 311 s; `deploy/server/12_run_control1.sh`). Assignment of the control run checked
  against the GOES pools by flare key: 982 / 122, identical sets.
- Pre-specified family (95 rebuilt test flares, Holm over 2): GOES direct - FISM2(c1) **+1.91 [+0.93, +2.85]**, Holm p = 0.0004
  (per architecture +1.80 to +2.15); FCN converter - FISM2(c1) +1.16 [+0.23, +2.02], Holm p = 0.014. Same assignment vs own
  assignment of the FISM2 input: +0.04 [-0.36, +0.46]. Output `results/full_server/control1.csv`.
- **Decision (rule above): within +-0.3 of +1.96 -> the sentence ("about 2 points") is kept, the numbers are updated** (paper:
  introduction, Section 4.2, Tables 1-2, limitations; Supporting Information Text S10, Table S9).
- Descriptive, not pre-specified (main-worker recheck from the server's per-event metrics and the forecasts): validation flares,
  now shared and paired, GOES direct - FISM2(c1) +2.63 [+1.52, +3.89], test + validation (217) +2.31 [+1.54, +3.14] (validation
  flares also stop the training); level / shape, ensembles: GRU-z +1.84 -> +0.09, FCN-z +1.77 -> +0.04 after removing one offset
  per flare and band; benchmark-path 90 % interval re-calibrated on the shared validation flares covers 0.911 (GRU-z) and 0.899
  (FCN-z) of the 0.1-0.8 nm test minutes (own assignment 0.919, 0.909).
- Data record: the forecasts are added as `predictions_fism2_input_goes_assignment.npz` (`scripts/build_zenodo_dataset.py`).
- Order of record and run: the design entry above was shipped to the server in `patch_v17.zip` (file `docs/decisions_append_20261125.md`,
  SHA-256 of the archive d29b1abeb28c3b80b73ae6f0d349f2aa7431d4827bf9307e97b808c182f43c43) before the run started. "Pre-specified"
  here means written into this log before the run, not registered with an external registry.
- Benchmark-path interval re-calibrated on the shared validation flares: planned in the design ("Also: ...") without a decision
  criterion, so it is a planned computation, not a test.

## 2026-11-25 — analysis A1, the detector on continuous series: design fixed before the run
- Why: the detector was evaluated only in the 4-h windows around listed M/X flares (paper limitation 2; internal review).
  Operational use needs the declaration rate on continuous data. No training.
- Data: two full years of the primary satellite, 2014 (GOES-15, maximum of cycle 24) and 2022 (GOES-16, rise of cycle 25).
  Primary product: the science-quality 1-min XRS-B files used everywhere in the paper (quality flags applied); secondary,
  descriptive: the archived operational 1-min product (GOES 8-15 SWPC scaling removed). Days without a file are gaps.
- Rule: the paper's armed detector unchanged (k = 2, r = 2, threshold 1e-5 W m-2, raw series). Sensitivity: catalogue-scale
  threshold 1.43e-5 for GOES-15.
- Matching: a declaration is matched if its maximum lies within +-5 min of the peak of a listed M/X flare (flare_catalogue.csv,
  all M/X flares, isolated or not). Unmatched declarations are classified in this order: gap (>= 10 missing minutes in the
  60 min before the maximum), spike (<= 2 minutes within +-10 min reach half the maximum), below_list_M1 (maximum below M1
  on the catalogue scale), near_listed (maximum within -60..+180 min of a listed peak), other.
- Report: data days, declarations per data day, share of listed M/X flares with data whose peak is declared, median latency,
  unmatched declarations per data day by class (`scripts/continuous_detector.py`, `deploy/server/13_run_detector_continuous.sh`).
- Decision rule (proposed by the internal review): primary product, threshold 1e-5: if unmatched declarations are <= 1 per data day in
  both years, the limitation sentence becomes a result sentence and an SI table is added; otherwise the numbers are reported
  as they are and the detector statements of the paper are weakened.

## 2026-11-25 — analysis A1, the detector on continuous series: result
- Output `results/full_server/continuous_detector_{summary,declarations,listed}.csv` (server run, no training). The summary
  re-derived from the two detail tables matches the server summary in every row (main-worker recheck).
- Primary (science-quality, threshold 1e-5): 2014 / GOES-15, 351 data days: 1.08 declarations per day, peaks of 215 of 219 listed
  M/X flares declared (98.2 %), median latency 2 min; unmatched 0.456 per day, of which 0.404 below M1 on the catalogue scale
  (list-scale C7.0-C10.0, median C8.1), gap + spike 0.017, near a listed flare 0.031, other 0.003. 2022 / GOES-16, 358 data days:
  0.54 per day, 182 of 192 (94.8 %), median latency 2 min; unmatched 0.031 per day (near a listed flare 0.025, other 0.006).
- **Decision (rule above): <= 1 unmatched declaration per data day in both years -> the limitation sentence becomes a result
  sentence (paper Section 4.3, limitation 2) and an SI table is added.**
- Sensitivity and secondary product: catalogue-scale threshold (2014) 0.037 unmatched per day with the same 215/219 declared;
  operational archive 1.07 / 0.54 per day, 0.457 / 0.031 unmatched per day, maximum minute identical for 364/378 (2014) and
  192/195 (2022) declarations. Of the 14 listed flares whose peak was not declared, 12 follow another declared flare by 17-130 min
  (no factor-2 rise above the preceding minimum).
- Record (added after the internal review of the result): `patch_v18.zip` SHA-256 d31e3c4efec71c6c20d4bcec3ba06c8611d3263a9d9da223064b717013fb1eb8;
  its design file equals the design entry above. The server log of the run (`run_logs/13_detector_continuous.log`) is not part of
  this repository. The `cls` label `spike` of `continuous_detector_declarations.csv` means "short maximum" (at most 2 minutes within
  +-10 min reach half the maximum), a shape class, not a data-error verdict; the paper calls it "short maximum". One of them
  (2014-01-28 15:26) is an M3.5 flare of the NOAA reports that is absent from the HEK list used for 2014 (the catalogue takes one
  source per year: HEK for 2012, 2014, 2015 and from 2017-04, NOAA reports otherwise). Counting it as listed: 216 of 220 peaks
  declared, 0.453 unmatched declarations per data day, gap + short maximum 0.014 per day; the decision does not change.
- The comment in `deploy/server/12_run_control1.sh` still says "pre-registered family"; the file is kept as it was run (it is part
  of `patch_v17.zip`, whose SHA-256 is given above). "Pre-specified" is the meaning.
- Server log of the run (kept with the project archive, not in this repository): 2014 science-quality files for 357 days, 8 days
  without a file in the NOAA directory (status "no file", not a download error; first 2014-01-25); the remaining ~6 days of the
  351.2 data days are empty or flagged minutes inside the files. 2014 operational archive: 12 monthly files; 2022: 365 daily files
  for both products. Run started after the patch was built (patch 06:25 UTC, run 06:28-06:34 UTC).

## 2026-11-27 — HF absorption compared with Kim et al. (descriptive, no training; written before the computation)
- Question (author request): the 10 MHz absorption over central Korea (37 N 127 E, D-RAP, src/eval/drap.py) of the Kim et al.
  models vs ours, on the isolated test flares and on the flares outside the isolation rule ("consecutive flares").
- Isolated: the authors' published predictions (Zenodo all_model_predictions_same_ytrue.npz, eight models) and our 5-seed
  ensembles (GRU-z, FCN-z; FISM2 input and GOES + FCN converter, peak-issued) on the authors' arrays; daytime test flares (solar
  zenith angle at the peak < 90 deg, 31 flares), daytime minutes of 0..179 min, per-flare MAE averaged over flares (as P6 and
  results/final/drap_summary_authors.csv, which the new script must reproduce).
- Consecutive: the authors' trained models are not public, so the Kim et al. setting is represented by our benchmark-input models
  (FISM2 input, issued at the catalogue peak, trained on isolated flares; P8 oofN, GRU-z and FCN-z, 5 seeds) and compared with
  the operational models (GOES + FCN converter, P8 oofN). Truth = FISM2 of each flare; flares in both P8 sets; daytime by the same
  rule. Two scorings: (i) all daytime minutes 0..179; (ii) daytime minutes in force (before the next declaration of the armed
  detector, k = 2, r = 2, streams of P4c, as in P8/P9). Primary statistic: per-flare MAE averaged over flares (flares without a
  daytime minute in force are left out of (ii)); minute-pooled MAE reported alongside.
- Reported: MAE (dB) with flare-resampling 95 % intervals (2,000) and the paired difference operational - benchmark input.
  No decision rule and no selection; every number computed is reported. Descriptive, outside the pre-specified comparison families,
  and labelled so in the paper.

## 2026-11-27 — patch_v19: design fixed before the run (P13 stitched re-issue on consecutive flares)
- Why (author request): the operational rule of the paper keeps a forecast in force until the armed detector declares the next
  maximum, and then a new forecast is issued. So far the flares outside the isolation rule were scored with the first forecast
  only (all 180 min, or only the minutes before the next declaration). P13 scores what the service would deliver over 3 h: the
  first forecast until the next declaration, then the forecast issued at that declaration.
- New inputs: `scripts/build_goes_next.py` takes, for every flare, the first maximum the armed detector (k = 2, r = 2, threshold
  1e-5, streams of P4c) declares in the same GOES stream with t_max more than 5 min after the flare's own peak, and cuts the
  60-min XRS-A/B window ending at t_max (gaps of <= 5 min filled as everywhere; incomplete windows dropped). It checks that the
  streams reproduce the flare's own input windows. Output: data/processed/events_goes_next.npz (has_next, t_decl, t_max, windows).
  The script reproduces the next-declaration times used in P8/P9 (488 rows) exactly.
- Run: `run.py --exp p2_zscore --protocol full --input goes_convnn --predict-extra --predict-next --tag p13`, GRU-z and FCN-z,
  seeds 0-4, trained exactly as P8 (GOES through the FCN converter, issued at the peak). The models also forecast from the next
  windows (oofX_*.npy, next_rows.csv: dataset_row, kind test/outside, t_decl, t_max). Training is unchanged by the extra rows.
- Stitched forecast of a flare: own forecast (oofN) for minutes 0 .. t_decl-1; from t_decl on, the next forecast (oofX) read at
  lead t - t_max (t_decl - t_max = 2 min, the detector's confirmation). Truth: the FISM2 bands of the first flare, minutes 0..179.
- Primary family (Holm, 2 comparisons): MAPE4 over minutes 0..179, stitched - single (oofN of the same run, same seeds),
  operational GRU-z and FCN-z, flares outside the isolation rule with a next declaration and complete inputs; hierarchical
  bootstrap (flares and seeds resampled, seeds paired), 10,000. Decision: "the new forecast at the next declaration reduces the
  3-h error of consecutive flares" if both differences are negative with Holm p < 0.05; otherwise the numbers are reported as
  they are and the paper does not claim it.
- Reported outside the family (descriptive): the minutes from t_decl on; strata t_decl < 60 / >= 60 min; mean log10 bias of
  0.1-0.8 nm from t_decl on; stitched - Kim setting (benchmark FISM2 input, peak-issued single forecast, P8 p2_zscore_full_p8 oofN);
  coverage of the stitched 90 % interval (0.1-0.8 nm, validation-calibrated as in the paper); 10 MHz absorption over central Korea
  (37 N 127 E, daytime flares, as the 2026-11-27 absorption entry); the test flares with a next declaration; reproducibility of the
  single forecasts against P8 (seed-mean MAPE4 difference) and the converter's validation RMSE of this run.
- Disclosure of a preview seen before this entry was written: an approximation with existing predictions only (123 flares
  outside the rule whose next declaration is another flare of the P8 sets; that flare's own P8 forecast used as the new forecast)
  gave, all 180 min, stitched 19.55 vs single 19.03 % (GRU-z) and 19.95 vs 19.66 % (FCN-z), i.e. no gain; from t_decl on
  19.81 vs 20.88 % and 20.17 vs 21.52 %; by t_decl (GRU-z) 0-30 min n = 14: 28.2 vs 21.8, 30-60 n = 52: 20.3 vs 18.9,
  60-120 n = 29: 18.1 vs 20.4, 120-180 n = 28: 15.3 vs 16.6; bias from t_decl on -0.307 -> -0.044 dex; absorption MAE (n = 63)
  0.177 -> 0.145 dB. The primary score was kept at all 180 minutes (what the service delivers) although the preview suggests it may
  not improve; no threshold, stratum or flare set was chosen from the preview. The 0-30 / 30-60 / 60-120 / 120-180 split of the
  preview is NOT a reported stratum; the reported strata are < 60 / >= 60 min as fixed above.
- Files: scripts/build_goes_next.py, src/data/pool.py (FISM_PREDICT_NEXT, FISM_GOES_NEXT), src/experiments/cv.py (next rows,
  oofX), run.py (--predict-next, --goes-next), notebooks/stitch_analysis.py, tests/test_goes_next.py,
  deploy/server/14_run_stitch.sh. Outputs: results/p2_zscore_full_in-goes_convnn_next_p13/, results/full_server/paper1_p13_stitch.csv,
  paper1_p13_stitch_events.csv.

## 2026-11-27 — P13 results (patch_v19 run) and decision
- Run: patch_v19.zip SHA-256 b86f30964444050daa111964be3d5891e44e453a89060555848dda6996f3ea1b; its design file equals the entry
  above. Server log kept with the project archive. Tests 4 passed; streams reproduce the input windows exactly; next windows for
  366 flares with a next declaration (355 complete); converter validation RMSE 0.0819 dex; the single forecasts equal P8 exactly.
- Primary family (276 flares outside the rule with a next declaration): MAPE4 over 180 min, stitched - single: GRU-z -0.13 pt
  [-1.09, 0.94], FCN-z -0.23 [-1.20, 0.89], Holm p = 1.0. **Decision (rule above): no reduction of the 3-h error is shown; the
  numbers are reported as they are and the paper does not claim it.**
- Reported outside the family (fixed above): from t_decl on 21.5 -> 19.0 % (GRU-z, -2.53 [-4.23, -0.76]) and 22.0 -> 19.3 %
  (FCN-z, -2.70 [-4.42, -0.91]); strata t_decl < 60 min (87): +3.16 / +3.05 pt (worse), >= 60 min (189): -1.64 / -1.75 pt;
  bias of 0.1-0.8 nm from t_decl -0.32 -> -0.05 dex; coverage of the 0.1-0.8 nm 90 % interval 0.71 -> 0.84; stitched - Kim
  setting (180 min) +1.02 [-0.07, 2.20] / +1.06 [0.00, 2.25]; 10 MHz absorption (138 daytime flares) Kim setting / single /
  stitched 0.178 / 0.181 / 0.144 dB (GRU-z), 0.175 / 0.183 / 0.145 dB (FCN-z); test flares with a next declaration (11):
  -1.19 / -1.62 pt.
- Computed after the run (notebooks/stitch_posthoc.py, descriptive): absorption stitched - Kim setting -0.034 dB [-0.058, -0.011]
  (GRU-z), -0.030 [-0.054, -0.008] (FCN-z) (flare resampling, 2,000); MAPE4 from t_decl, stitched - Kim setting -1.67 [-3.40, 0.08]
  / -1.68 [-3.45, 0.17]; MAPE4 per 30-min lead block (paper1_p13_blocks.csv).

## 2026-11-29 — patch_v21: design fixed before the run (P14 context inputs available at issue time)
- Why (author request: improve the point forecasts): the error of the operational GRU-z on the test flares is mostly level, not
  shape (MAPE4 14.3 %, level removed 6.0 %; the three EUV bands are nearly all level). FISM2 builds the EUV bands from a daily
  component driven by solar-activity proxies and a flare component driven by GOES XRS; the 60-min X-ray input carries no daily
  activity level. Physics-type alternatives were weighed first: decay after the peak is close to exponential (median R2 0.95 over
  the first hour) but its rate varies tenfold (half-decay 4-40 min, 10-90 %); rise time and peak explain 60 % of log half-decay
  time (10-fold CV) and the XRS-A/B ratio adds 1 % (0.60 -> 0.61); earlier physics-residual, feature and architecture variants
  (phase 3, C3/C4/C6/C8) changed MAPE4 by <= 0.4 pt or worsened it.
- Disclosure of numbers seen before this entry (validation flares only, operational GRU-z, 2026-11-27/28): the per-band level error
  correlates with log10 F10.7 at -0.54..-0.59 (EUV bands) and with the log10 24-h background at -0.07..-0.17; a leave-one-out linear
  correction of the level by [F10.7, 24-h background, peak] reduced MAPE4 from 17.0 to 14.3 % on the 100 validation flares with an
  F10.7 value. A post-hoc correction, not a trained model; the test flares were not looked at for this question.
- Data: F10.7 ('f107_adj', adjusted flux of the last measurement before the flare day, no look-ahead) was missing for the 283
  flares of 2003-2004 (NRCan table starts 2004-10-28). Filled from LISIRD penticton_radio_flux (LASP), fetched by the server on
  2026-11-28 (patch_v20 probe) and shipped as data/extras/f107_lisird_2002-12_2004-12.csv; identical to NRCan in the 165
  measurements both contain and reproduces the existing values of the 31 flares of 2004-10-28..12-31. scripts/add_f107_lisird.py
  writes data/processed/p14_events_f107.npz (only f107_adj changes; 0 isolated/test flares left without F10.7).
- Models: GRU-z and FCN-z (configs/p14_context.yaml = p2_zscore specs + static inputs [f107_log, bg_goes_b_24h], standardised
  with training-fold statistics), seeds 0-4, peak-issued; operational input (GOES + FCN converter, --predict-extra) and benchmark
  FISM2 input. Same training rows as the paper's runs; comparison runs: p2_zscore_full_in-goes_convnn_p2nn (test, validation,
  authors' arrays), p2_zscore_full_in-goes_convnn_p8 (flares outside the rule), p2_zscore_full_gpu5 (benchmark input).
- Primary family (Holm, 2): MAPE4 on the rebuilt test flares with a GOES window (95), context - base, operational GRU-z and FCN-z;
  hierarchical bootstrap (flares paired, seeds of the two runs resampled independently), 10,000. Decision: the context inputs
  become part of OPIF if both differences are negative with Holm p < 0.05; otherwise the numbers are reported and OPIF keeps its
  inputs. The test flares are scored once for this question.
- Reported outside the family: validation flares; per band total and level-removed error of the ensembles; flares outside the
  isolation rule; 10 MHz absorption over central Korea on the daytime test flares (flare resampling, 2,000); benchmark-input models;
  the authors' arrays. If adopted, which later results of the paper are rerun with the new inputs (re-issue, intervals, P13) is
  decided with the author after the result and written here before any rerun.
- Files: scripts/add_f107_lisird.py, data/extras/f107_lisird_2002-12_2004-12.csv, src/experiments/cv.py (static input f107_log),
  configs/p14_context.yaml, notebooks/p14_analysis.py, tests/test_p14_context.py, deploy/server/16_run_p14.sh.

## 2026-11-29 — P14 results (patch_v21 run) and decision
- Run: patch_v21.zip SHA-256 940edff5fdd51155a4d4494a0e45c9e25516c2882692243124ce894bed6a247a; its design file equals the entry
  above. F10.7 filled for 283 flares (31 overlapping values identical), 0 missing; tests 3 passed; converter validation RMSE
  0.0819 dex. The analysis first stopped (data/processed/zenodo_full.npz absent on the server); one line of
  notebooks/p14_analysis.py was changed to read the authors' arrays from src.data.cv96.load_test96() (zenodo_test_xy.npz, the file
  the training code uses; identical values) and the analysis was rerun without retraining.
- Primary family (95 rebuilt test flares with a GOES window, seed-mean MAPE4, context - base): operational GRU-z 14.66 -> 12.91 %,
  -1.76 pt [-3.26, -0.14], Holm p = 0.036; FCN-z 15.42 -> 12.96 %, -2.46 pt [-3.86, -1.06], Holm p = 0.0008.
  **Decision (rule above): the two context inputs become part of OPIF.**
- Reported outside the family: ensemble MAPE4 14.31 -> 12.68 (GRU-z), 15.24 -> 12.71 (FCN-z); the gain is in the level of the
  three EUV bands (9.0-9.9 nm 10.6 -> 8.2, 13.0-13.9 nm 10.2 -> 8.2, 30.0-30.9 nm 5.2 -> 3.5 %, GRU-z), level-removed errors
  unchanged, 0.1-0.8 nm almost unchanged (31.2 -> 30.9); validation -3.51 / -3.84 pt; flares outside the rule (393) 20.16 -> 17.46
  / 20.56 -> 17.88 %; authors' arrays (ensemble) 14.71 -> 13.21 / 15.60 -> 13.19 %; 10 MHz absorption, daytime test flares, 0.108
  -> 0.094 / 0.105 -> 0.093 dB (intervals touch 0); benchmark FISM2 input -0.47 [-1.63, 0.71] (GRU-z), -1.46 [-2.39, -0.57] (FCN-z).
- Which later results are rerun with the new inputs is decided with the author and written here before any rerun.

## 2026-11-29 — patch_v22: design fixed before the run (P16 the paper's model results with the context inputs)
- Why: P14 adopted the two context inputs (log10 F10.7, log10 24-h XRS-B background). The author decided (2026-11-29) that every
  result of the paper that depends on trained forecast models is recomputed with them, so that the paper has one OPIF.
- How: a copy of the repository (fism2_repro_ctx: same code; data/processed copied with events_latis.npz = the F10.7-filled events
  file of P14; data/download linked; results/full_server copied; results folders that are not retrained linked read-only) and
  FISM_CONTEXT_INPUTS=f107_log,bg_goes_b_24h, with which run.py adds both static inputs to every neural model. The paper's own
  steps are rerun with unchanged commands, seeds and folder names: G4 (benchmark input, 5 architectures), G1 (GRU-pn), P1 (GOES
  direct), P2a/P2b (linear / FCN converter), P3 (benchmark issue delays), P5 (split conformal), P6 (tables, absorption), P7 (issue
  delays per input), P8 (flares outside the rule), P9 (training with them), P11 (operational archive input), control 1, P13
  (stitched re-issue), and the analyses analyze_p7_p8, analyze_p9, analyze_p11, analyze_rise_xclass, detector_analysis,
  drap_vs_kim, replicate_tests (without --prev) and stitch_posthoc.
- Not rerun (no trained forecast model, or an evaluation-procedure experiment on the benchmark input): the peak detectors (P4,
  continuous series A1), the exclusion experiments (G2, SI S3), the reproduction of Kim et al. (CV96, Table S1), the probes.
- Unchanged choices: the converter (FCN), the detector (k = 2, r = 2), the re-issue time (+10 min), the conformal method, every
  pre-specified comparison family and decision rule of the earlier entries; they are re-evaluated with the new models and the
  results are reported as they come, including any that change direction. Nothing is reselected. The manuscript states that the
  context inputs were added after the first evaluation (P14) and gives the earlier operational numbers once for comparison.
- Files: run.py (FISM_CONTEXT_INPUTS), tests/test_p14_context.py (test_run_py_context_switch), notebooks/p14_analysis.py
  (authors' arrays from src.data.cv96.load_test96), deploy/server/17_run_ctx.sh.

## 2026-11-29 — P16 results (the paper's model results with the context inputs)
- Ran as designed (17_run_ctx.sh). Three analysis scripts that the server copy lacked (analyze_p11, drap_vs_kim, stitch_posthoc)
  were run off the server on the downloaded predictions with the same code. Comparisons with the Kim et al. setting use the
  original models without context (p2_zscore_full_p8, p2_zscore_full_gpu5), because that setting has no context inputs.
- The exclusion tables (exclusion_hboot, ledger_hboot) of the context run mix a retrained baseline (3 seeds) with exclusion runs
  that were not retrained; they are not used. The reproduction section keeps the earlier results (design: not rerun).
- Pre-specified families, re-evaluated (nothing reselected):
  control 1 (GOES - FISM2, same split): +0.16 pt [-0.36, 0.64], Holm 1.0 (before: +1.91, significant) -> the input cost is no
  longer shown; FCN converter - FISM2 +0.08 (before +1.16).
  re-issue at +10 min (operational): 4-band GRU-z -1.08 (Holm 0.062), FCN-z -1.78 (Holm 0.002); 0.1-0.8 nm -4.65 / -6.93 pt.
  P9 (training with the flares outside the rule): rule not met for either model (unchanged).
  P11 (operational archive input): rule met (+0.05 / +0.12 pt).
  P13 (stitched - single, 180 min, 276 flares): -0.34 [-1.29, 0.73] / -0.12 [-1.27, 1.24], Holm 0.998 -> no reduction (unchanged).
- Reported outside the families: operational ensemble MAPE4 12.68 (GRU-z) / 12.71 % (FCN-z) on the 95 test flares; GOES direct
  12.66 / 12.87, linear converter 12.78 / 13.02, FISM2 input 12.77 / 11.84 (the converter adds ~0 over GOES direct); authors'
  arrays, GOES - FISM2 per architecture -0.2 to +1.0 pt (before +1.4 to +2.4); the level-removed error is unchanged (about 6 %),
  the remaining gap is level. Flares outside the rule: 17.46 / 17.88 % (+4.5 / +4.9 pt over the test flares; before +5.5 / +5.1);
  0.1-0.8 nm coverage 0.73 over 180 min, 0.82 in the minutes in force. Stitched vs the Kim setting (276): -1.67 [-2.76, -0.52] /
  -1.66 [-2.91, -0.25]; single vs Kim -1.34 / -1.54; absorption (daytime 138) stitched 0.143 / 0.142, Kim 0.178 / 0.175 dB.
  Isolated daytime test flares (31): operational 0.101 / 0.101 dB. Conformal (operational): 0.1-0.8 nm coverage 0.92-0.93, width
  0.59-0.62 dex (before 0.64-0.66); X-class coverage GRU-z 0.86, FCN-z 0.76 (before 0.88 / 0.85).
- Post hoc (computed after the run, descriptive; p16_posthoc.py): OPIF with context - Kim setting on the 95 test flares, seed-mean
  MAPE4 -0.62 [-1.94, 0.80] (GRU-z), -0.58 [-1.72, 0.60] (FCN-z), Holm 0.64; before P14 +1.13 / +1.88 (significant).
- How the manuscript frames the changed results is decided with the author before main_v23.

## 2026-11-29 — framing of the manuscript after P16 (decided by the author)
- Diagnosis then fix: (1) with the models evaluated first (no context inputs), replacing the benchmark input with the X-ray
  observations available at issue time costs about 2 pt MAPE4, almost all of it in the level; (2) two context inputs known at issue
  time (F10.7, 24-h XRS-B background; P14, pre-specified rule met) remove most of that cost, and every model result of OPIF is
  given with them (P16). The order of the experiments is stated as it happened.
- The FCN converter stays the operational input path (chosen before P14/P16; nothing is reselected); the manuscript states that
  with the context inputs it gives no accuracy gain over GOES direct.
- The reproduction section and the exclusion experiments keep the earlier results (no context inputs; Kim et al. setting).

## 2026-11-30 — designs fixed before any run: P15, P17, P18, P19, P20, P21 (the author asked for all six; whether each enters the manuscript is decided by the author after the results)
General rules for all six: nothing here changes OPIF (inputs, converter, detector k = 2 / r = 2, +10-min re-issue, conformal method,
the trained configurations stay as in P16). No result of these experiments is used to select anything for OPIF unless a rule below
says so (only P15 has an adoption rule). Hierarchical bootstrap = flares paired, seeds resampled (independently for two different runs),
10,000 replicates; flare bootstrap = flares only. The Kim et al. setting is always the original model without context inputs.

### P15 — superposition re-issue for consecutive flares (no training; existing P16 predictions)
- Why: P13 (P16 rerun) showed that the stitched re-issue helps when the next declaration comes >= 60 min after the peak but not
  earlier (t_decl < 60 min: +2.4 / +3.6 pt). The new forecast's input window contains the earlier flare's peak and tail, and the
  model, trained on isolated flares, treats that tail as a steady background. This motivation comes from results already seen.
- Rule fixed now, before computing: for t >= t_decl, per seed and band in linear units,
  F_sup(t) = F_old(t) + max(F_new(t - t_max) - F_old(t_max), 0),
  i.e. the earlier flare keeps decaying as its own (old) forecast says, and the new flare adds only its excess above the old forecast
  at the new maximum. Before t_decl the old forecast is kept (same as the stitched forecast). No parameter.
- Data: ctx run, p2_zscore_full_in-goes_convnn_next_p13 (oofN = old, oofX = new, next_rows.csv), the 276 flares outside the rule
  with a next declaration (the P13 set), operational GRU-z and FCN-z.
- Primary family (Holm over 2, GRU-z and FCN-z): flares with t_decl < 60 min, MAPE4 over the minutes from t_decl,
  superposition - stitched (paired hierarchical bootstrap).
- Adoption rule: superposition replaces the stitched re-issue in OPIF's rule only if both primary differences are negative with Holm
  p < 0.05 AND, on all 276 flares, the 180-min difference superposition - stitched has a 95 % upper end below +0.3 pt for both models.
- Reported outside the family: all 276 (180 min and from t_decl), the >= 60-min stratum, mean log10 bias of the 0.1-0.8 nm band from
  t_decl, 10 MHz absorption over Korea (daytime), the 11 test flares with a next declaration.

### P17 — forward test on solar cycle 25 flares (frozen OPIF)
- Flares: M/X flares with catalogue peaks 2023-03-31 00:00 .. 2026-10-31 23:59 UTC from the HEK SWPC records (the source of
  2017-04 .. 2023-03), de-duplicated as in src/data/flare_list.py; the isolation rule is applied on the joined catalogue (old + new) so
  the boundary at 2023-03-31 is handled. A GOES-R XRS flare-summary list (xrsf-l2-flsum), if available, is used only as a check.
- Data: GOES-16/18/19 science-quality XRS 1-min (satellite per event chosen as before, calibrate.choose_goes), FISM2 fism_flare_hr
  from LISIRD as available at download (dataset version recorded), daily F10.7 from the NRCan table (refreshed), events built with the
  unchanged calibration.json (same band rules, peak rule, 24-h background). Downloaded once; the end date is fixed now.
- Models: retrained with the same code, seeds, data and training rows; the new rows are predicted only (never fitted). Training is
  deterministic on the server, so the retrained models must reproduce the P16 / P8 test predictions; check: seed-mean MAPE4 of the
  rebuilt test flares within 0.01 pt of the earlier run (reported; if not met, the forward results are still reported with that note).
- Arms (GRU-z and FCN-z, 5 seeds): OPIF (context inputs, GOES + FCN converter), Kim et al. setting (FISM2 input, no context, original
  code), OPIF before the context inputs (GOES + FCN converter, no context), benchmark input with context (secondary).
- Family A (Holm over 2): forward isolated flares with complete windows, seed-mean MAPE4, OPIF - Kim setting (hierarchical bootstrap,
  seeds independent). Statements fixed now: "not worse by more than 0.5 pt" if the 95 % upper end is < +0.5 for both models;
  "better" if both differences are negative with Holm p < 0.05.
- Family B (Holm over 2): the P14 decision on new flares, OPIF - OPIF before the context inputs; "replicated" if both differences are
  negative with Holm p < 0.05.
- Reported outside the families: ensemble MAPE4 per arm and band; level / shape split; 90 % interval coverage (0.1-0.8 nm and four
  bands; the intervals calibrated on the same validation flares as in the paper) with flare-bootstrap intervals; X-class coverage
  (all forward X flares, 180 min); flares outside the isolation rule (single forecast, OPIF vs Kim setting); 10 MHz absorption over
  Korea (daytime); by satellite. If the detector streams, post-peak minutes and next-declaration windows can be built for the forward
  flares with the existing scripts (peak_detector.py, build_goes_post.py, build_goes_next.py): declaration share and latency, the
  +10-min re-issue and the stitched re-issue, reported outside the families.

### P18 — which context input carries the gain (ablation)
- Arms (ctx code, F10.7-filled events, GOES + FCN converter, GRU-z and FCN-z, 5 seeds, GPU): F10.7 only, 24-h background only; the
  P16 OPIF (both) and the P16 operational models before the context inputs (none) are the references (retrained in the same run).
- Primary family (Holm over 4): VALIDATION flares (122), seed-mean MAPE4, single-input arm - both, per model.
- Reported outside the family: test (95) and forward flares; per band, level / shape. Reading fixed now (descriptive): an input
  "carries the gain" if dropping the other one changes the validation MAPE4 by less than 0.3 pt.

### P19 — real-time shadow run (archive now, replay later)
- From deployment (early December 2026) the server stores, every minute, the SWPC real-time GOES primary 1-min X-ray JSON (6-hour
  file) with the fetch time, once a day the 7-day file, the SWPC X-ray flare list JSON and the F10.7 JSON (gzip). Nothing is forecast
  live. Later OPIF (frozen; weights exported from a retraining that must reproduce the P16 test predictions) replays the archive:
  a forecast at minute t uses only snapshots fetched at or before t. Detector as in the paper on the received stream; forecasts at the
  declaration and +10 min; valid until the next declaration.
- Scoring against FISM2 fism_flare_hr once published (>= 14 days after a flare): MAPE4, 90 % interval coverage, 10 MHz absorption;
  and the difference to the same flares forecast from the science-quality input (as P11).
- Duration: until 2027-01-31, extended up to 2027-03-31 if fewer than 30 M/X flares with complete FISM2 windows were received.
  Descriptive only (small n): share of catalogue M/X flares declared, wall-clock latency, scores.

### P20 — EUV observations instead of FISM2
- Observations: SDO/EVE Level 2 MEGS-A spectra (2010-05-01 .. 2014-05-26) integrated over the three FISM2 EUV bands (9.0-9.9,
  13.0-13.9, 30.0-30.9 nm) at 1 min; GOES-R EXIS EUVS Level 2 1-min line irradiances (He II 30.4 nm and the nearest lines; 2017-) for
  the 30.0-30.9 nm band. Products and versions recorded at download.
- Flares: rebuilt test flares and forward flares in these periods; flares outside the rule reported separately.
- Quantities per flare and band over the 180 min (log space): FISM2 target vs observation and OPIF forecast vs observation, after
  removing one log offset per flare and band (calibration-independent shape error), and the correlation of the log time profiles; the
  relative enhancement (peak / pre-flare) of observation, FISM2 and forecast. Main descriptive comparison: shape error OPIF-obs minus
  FISM2-obs (flare bootstrap). Reported as is.

### P21 — hyper-parameter re-search with the context inputs
- Optuna TPE on the train / validation split of the operational path with context (FISM_INPUT=goes_convnn, configs/p14_context.yaml):
  GRU-z 50 trials (one study), FCN-z 40 trials for each of the four band networks; tuning budget 100 epochs / early stop 15 / plateau
  8 (as the earlier re-tuning); objective = validation loss; final fits with seeds 0-4.
- No adoption (fixed now): OPIF keeps its configuration. Reported: tuned - OPIF on the test flares (95) and, as the only clean test,
  on the forward flares (Holm over 2 there).

## 2026-11-30 — P15 results (superposition re-issue; notebooks/p15_superposition.py on the P16 predictions)
- Primary family (t_decl < 60 min, 87 flares, MAPE4 from t_decl, superposition - stitched): GRU-z 18.75 -> 15.39 %, -3.36 pt
  [-5.71, -1.36]; FCN-z 20.30 -> 15.74 %, -4.56 pt [-7.45, -2.15]; Holm p = 0.0002 for both.
- All 276 flares, 180 min, superposition - stitched: -0.85 [-1.53, -0.27] (GRU-z), -1.15 [-1.98, -0.45] (FCN-z); upper ends below
  +0.3. **Decision (rule above): the superposition re-issue replaces the stitched re-issue in OPIF.**
- Reported outside the family: superposition - single forecast over 180 min -1.18 [-1.75, -0.58] / -1.27 [-1.89, -0.55] (the stitched
  re-issue did not reduce it: -0.34 / -0.12, Holm 0.998); t_decl >= 60 min: superposition - stitched +0.08 / +0.10 (intervals include 0);
  mean log10 bias of 0.1-0.8 nm from t_decl -0.087 / -0.100 dex (stitched -0.047 / -0.053, single -0.297 / -0.320); 10 MHz absorption
  (138 daytime) 0.133 / 0.133 dB vs stitched 0.143 / 0.142 dB (-0.0095 [-0.0196, -0.0009], -0.0094 [-0.0202, -0.0002]); 11 test flares
  with a next declaration 17.08 vs 16.99 / 17.35 vs 17.35 %.
- The rule was motivated by the P13 strata (seen before the design). Added now, before P17 runs: on the forward flares outside the
  isolation rule (if their next-declaration windows can be built), superposition - stitched and superposition - single are reported
  outside the P17 families as an out-of-sample check.

## 2026-11-30 — patch_v23: stage A of P17-P21 (what runs now; written before any of these runs)
- Stage A (deploy/server/18_stageA.sh): probe of the public servers; HEK SWPC M/X records 2023-03-25 .. 2026-11-02 and the forward
  catalogue (2023-03-31 .. 2026-10-31, isolation rule on the joined catalogue); forward downloads into a separate root
  data/download_fwd (calibration.json copied unchanged; F10.7 table refreshed); data/processed/events_forward.npz
  (build_events.py --stage forward); the armed detector on the forward flares (descriptive); GPU: P17 (four arms), P18 (two arms),
  P21 (Optuna; GRU-z and FCN-z in two folders, p21_optuna_ctx_gru and p21_optuna_ctx_fcn, run side by side).
- Reproduction check on the server: predictions of the retrained P17 models vs the P8 folders of fism2_repro and of the P16 copy
  (scripts/p23_repro_check.py; 0 = identical). The pre-registered criterion (seed-mean MAPE4 of the rebuilt test flares within
  0.01 pt) is computed in the analysis. Before this patch: the P8 folders reproduce the gpu5 / p2nn test predictions exactly
  (max |d log10| < 1e-6, all seeds).
- Not in stage A: the +10-min re-issue and next-declaration windows of the forward flares (forward rows are added only for the
  forecast issued at the peak; the delayed and next-declaration inputs of the forward flares need a later patch, built only if the
  author wants these extras; the P15 out-of-sample check waits for it). P20 EUV downloads follow the probe (product names, URLs).
  P19: the archiver (scripts/rt_archive.py) starts with this patch in its own tmux session; the replay is stage C.

## 2026-11-30 — P17 / P18 / P21 results (stage A run of patch_v23; notebooks/p23_forward_analysis.py, p23_posthoc_fism2.py)
- Stage A: forward catalogue 1,734 M/X flares (90 X), 910 passing the isolation rule (51 X); all FISM2 and GOES downloads complete;
  1,725 forward flares with a GOES window (905 isolated). calibration.json unchanged (status field CHECK, as for the dataset).
- Reproduction: every retrained arm reproduces the earlier predictions (max |d log10| 1.4e-6); seed-mean MAPE4 of the rebuilt test
  flares differs by 0.000 pt -> criterion met.
- P17 family A (905 forward isolated flares, OPIF - Kim setting): GRU-z -0.05 [-2.44, +3.98], FCN-z -0.62 [-2.64, +2.76], Holm 1.0 ->
  **neither pre-registered statement holds** (upper ends above +0.5; not better).
- P17 family B (OPIF - before the context inputs): -4.01 [-4.81, -3.00], -4.40 [-4.91, -3.88], Holm < 0.001 -> **replicated**.
- Post hoc (NOT pre-registered; the rule was chosen after seeing the largest per-flare differences): on some days the FISM2 flare
  product does not contain the flare (FISM2 0.1-0.8 nm at the peak > 0.5 dex below GOES XRS-B, flat FISM2 series; e.g. 2023-12-31 X5.0,
  all flares of 2024-12-29/30 and 2025-02-03): 80 forward flares (24 isolated); 14 in the dataset (none among the test flares). The Kim
  setting has the same defect in its input and target. Without the 24: OPIF - Kim setting -2.79 [-3.53, -2.02] / -3.05 [-3.54, -2.55]
  (Holm < 0.001); threshold 1.0 dex: -2.43 / -2.75; X class (48): -2.52 / -3.31.
- P17 descriptive: 5-seed ensemble MAPE4 OPIF 14.29 / 14.48, Kim setting 14.44 / 15.20, before context 18.46 / 19.06, FISM2 input +
  context 11.91 / 11.62 (FISM2 + context - Kim setting -2.55 / -3.58). Coverage of the 90 % intervals (OPIF, 0.1-0.8 nm): forward isolated
  0.93 / 0.91, X class 0.75 / 0.72, outside the rule 0.76 / 0.75. Absorption (464 daytime): OPIF - Kim setting -0.005 / +0.005 dB.
  Detector (k = 2): own maximum declared within 4 min for 96.2 % of the forward isolated flares (dataset 98.4 %).
- P18 primary (validation, Holm over 4): F10.7 only - both +0.50 [-0.20, +1.18] / +0.23 [-0.28, +0.66] (Holm 0.32 / 0.33); 24-h
  background only - both +2.40 [+1.21, +3.67] / +2.90 [+1.66, +4.31] (Holm 0.0006 / < 0.001). Pre-registered reading (< 0.3 pt for both
  models) is met by neither input; F10.7 alone recovers 86 / 94 % of the validation gain of the two inputs, the background alone 32 / 24 %.
- P21 (forward, Holm over 2): tuned - OPIF +0.16 [-0.51, +0.97] / +0.15 [-0.22, +0.52], Holm 0.82; rebuilt test +0.27 / +0.75 (FCN-z
  p = 0.016). OPIF keeps its configuration (as decided before the run).
- Whether any of this enters the manuscript is the author's decision.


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


## 2026-11-30 — patch_v25: forward forecasts of the Kim et al. models through the merged file (X1-A, X4-B); no design change
Written by the monitor session and appended here before the runs of this patch.
What happened: 19_run_extra.sh (patch_v24) ran on 2026-11-30, 16:34-17:01 server time. In fism2_repro, run.py --predict-forward
finished without writing forward forecasts (no oofF_*, no forward_rows.csv) in the two X1 runs and in the test run of
tests/test_x_extra.py, although the pool listed the forward flares ("+ 1725 forward flares") and the same switch had written
them in fism2_repro at noon (P17: p2_zscore_full_fwd_p17, p2_zscore_full_in-goes_convnn_fwd_p17) and wrote them in fism2_repro_ctx
during the same script (..._fwd_x3s). The cause is not known from the files that came back; 20_run_extra_fix.sh (step DIAG) writes
the fingerprints of run.py, src/data/pool.py and src/experiments/cv.py of both copies to run_logs/x25_code_state.txt.
Consequences in patch_v24: X1-A and X4-B had no forecasts of the Kim et al. models; the analysis stopped in part x1 with an
uncaught FileNotFoundError, so the tables of X1, X4 and X5 were not written. X2 and X3 were complete (X3: not adopted, hence no V2).
Seen before this entry was written: the tables of X2 and X3; the rebuilt-test scores of the first X1 runs (summary_latis.csv,
oofL_*: X1-B and the reference values of the Kim et al. models with FISM2 input); X4-A, X4-C, X5-A and X5-B computed by the
monitor on the downloaded prediction arrays with the corrected analysis script (same code, 10,000 replicates; the server
run of this patch recomputes them). Not seen: any forward forecast of the Kim et al. models, i.e. X1-A and X4-B.
Changes (families, sets, scores, statistics and sentences of X1-X5 are unchanged):
- X1 route: the Kim et al. models (configs/repro_cv96.yaml; FCN, RNN, LSTM, GRU, Transformer; seeds 0-4; no context) are retrained
  in fism2_repro on x_events_mergedo.npz = the events file of the first X1 runs + the forward flares appended as rows with
  selected = False (scripts/x_build_inputs.py append), with --predict-extra: GOES XRS-B input -> repro_cv96_full_in-goes_b_x1m,
  FISM2 input -> repro_cv96_full_x1m. This is the route of X4 / X5; the train / validation / test rows are those of the first
  runs. Acceptance: the reruns reproduce the rebuilt-test forecasts of the first X1 runs (run_logs/x25_repro_check.csv and the
  rows "X1 check" of x1_paper_goes.csv; maximum |dlog10| of the order 1e-6, as for X4 against P17). If they do not, X1-A and
  X4-B are reported with that difference stated and the test numbers of BOTH runs.
- Fallback, used only if the merged route leaves no forward forecasts: the same models in fism2_repro_ctx with the context
  inputs switched off and --predict-forward (-> repro_cv96_full[_in-goes_b]_fwd_x1c), same acceptance check.
- notebooks/x_extra_analysis.py: forward forecasts of the Kim et al. models are read from the first complete source
  (..._fwd_x1, ..._x1m, ..._fwd_x1c) and the source is written in the note of the row; X1-B no longer depends on forward
  forecasts; a part that fails no longer stops the later parts.
- Added after the first results, reported only (no family, no sentence; each row says so in its note): OPIF against the
  Kim et al. models with their own FISM2 input (the published setting) and against every one of their five architectures
  with GOES input, on the rebuilt test flares and the forward isolated flares, with intervals; X4 on the X-class flares
  without the flares that FISM2 lacks (rule D); X4-C without those flares; the maximum difference between the reruns and
  the first runs ("X1 check").
- tests/test_x_extra.py: 12 tests (new: the 'append' builder, the three sources of the Kim et al. forecasts, a failing part).
  The tests run in fism2_repro_ctx, because one of them needs --predict-forward to write its forecasts.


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


## 2026-12-02 — patch_v28: X6 (= P20) fixed in detail before any EUV observation is downloaded; reading of the FISM2 publication delay; results of patch_v27 recorded
Written by the monitor session after the results of patch_v27 (results_x27/, 2026-12-02 10:47 server time) and appended here
before the downloads of this patch. The author asked for the next experiment (2026-12-02); X6 is the P20 entry of 2026-11-30
with the additions of the design file of 2026-11-30 (X6). Nothing here changes OPIF. Descriptive only: no
family, no adoption rule. No flare with a catalogue peak from 2026-11-01 on is scored.

### Results of patch_v27 (for the record; tables in results_x27/)
- X11-A (level calibration with recent flares, exploratory): -1.88 [-2.18, -1.61] / -1.87 [-2.13, -1.62] pt -> "reduces".
  X11-B (OPIF vs Kim et al. models with GOES input, both calibrated): -2.47 [-3.06, -1.64] / -2.72 [-3.20, -2.25] -> "OPIF is
  more accurate". X11-C (calibrated OPIF vs Kim setting): no statement.
- X12 (retraining with 563 forward isolated flares of 2023-04..2024-12): X12-A +0.51 [-0.10, +1.20] / +0.26 [-0.15, +0.70],
  X12-B +0.73 [-0.11, +1.63] / +1.33 [+0.67, +2.11] -> no statement holds; by the reading fixed in advance, two more years of
  flares did not help and periodic retraining is not recommended.
- X13 (other networks): X13-A +0.15 [+0.07, +0.23] / -0.05 [-0.33, +0.38], X13-B -0.05 / -0.08 -> no statement holds; OPIF stays
  GRU-z / FCN-z; S-F is not run.

### FISM2 publication delay (evidence collected 2026-12-02; no experiment)
- No document read states a delay: FISM2 ReadMe (2020), the LASP space weather page, the README of github.com/sdo-eve/FISM, the
  abstract of Chamberlin et al. (2020). The full text of that paper could not be retrieved.
- Directory listings of the LASP server (lasp.colorado.edu/eve/data_access/evewebdata/fism/, read 2026-12-02): newest daily file
  FISM_daily_2026334 (2026-11-30), newest 60-second flare file FISM_60sec_2026327 (2026-11-23), both written 2026-12-01. Every
  2026 file from day 175 (2026-06-24) on carries the stamp 2026-12-01; older files carry a stamp exactly 160 days after their
  data date. Reading: the daily product is about 1 day and the flare product about 8 days behind real time, and the last ~160
  days are written again every day, so recent values are provisional.
- Own probe of 2026-11-30 10:06 (run_logs, probe_p23_report.txt): fism_flare_hr returned values for 2026-11-20 12:00, i.e. the
  flare product was at most 10 days behind.
- Consequences noted for later decisions: (1) the latency of 7 days assumed in X11 is shorter than the delay seen (about 8
  days); the monitor proposes 14 days for S-E (X11 with 14 days on the forward flares: -1.84 [-2.14, -1.57] / -1.84 [-2.10,
  -1.59]); the author decides. (2) The FISM2 targets of the forward flares peaking after about 2026-06-22 were provisional when
  downloaded (2026-11-30). A re-download after 2027-04-09 (160 days after 2026-10-31) and a comparison with the stored targets
  is proposed (not designed yet). (3) scripts/x_fism2_latency.py records the same reading on every run (step LATENCY).

### X6 - EUV bands against observations (P20 of 2026-11-30, details fixed here)
- Seen before this was written: no EUV observation of any flare (the probe of 2026-11-30 listed file names and one file
  header only). Known from earlier experiments: in the EUV bands the forecast error against FISM2 is almost entirely a level
  per flare (shape error 0.8 / 2.8 / 0.4 % after removing it).
- Observations and reduction (scripts/x_fetch_euv.py):
  (a) SDO/EVE Level 2 spectra, files EVS_L2_YYYYDDD_HH_vvv_rr.fit.gz (10 s, 0.02 nm), MEGS-A period 2010-05-01 .. 2014-05-26.
      Band irradiance = sum of the irradiance over the bins with lo <= wavelength < hi, times the bin width, for 9.0-9.9,
      13.0-13.9 and 30.0-30.9 nm. A spectrum counts for a band when every bin of the band is finite and not the missing value
      (-1); a minute has a value when at least 3 of its spectra count (mean of them). The FLAGS column is recorded, not used.
  (b) GOES-R EXIS EUVS Level 2 one-minute files (euvs-l2-avg1m_science; euvs-l2-avg1m where no science file exists), variable
      irr_304 (He II 30.4 nm line) with irr_304_flag = 0 (good_quality), for the 30.0-30.9 nm band, from 2017-02-07. Satellite =
      the one of the flare's XRS input when it is GOES-16/17/18/19, otherwise or with fewer than 150 good minutes the next of
      16, 18, 19, 17; the one with the most good minutes is used. Source (science / operational) is recorded per flare.
  Minutes -60 .. +179 from the catalogue peak minute are stored; minute 0 is the peak minute, as for the targets.
- Flares: (a) EVE - the rebuilt test flares (31 in the period) and the validation flares in the period (reported separately;
  the validation flares were used for early stopping and for the intervals, never for fitting); (b) EUVS - the forward flares
  (isolated; isolated without the flares of rule D; outside the rule) and the test / validation flares from 2017-02-07.
  A flare and band enter with at least 150 observed minutes of the 180 and finite values on both sides.
- Quantities per flare and band, log10, on the observed minutes (notebooks/x_euv_analysis.py):
  shape error = RMS of (A - observation) after removing its mean (dex); correlation of the two log profiles; offset = mean of
  (A - observation) (for EUVS a line is compared with a band, so only the spread of the offset is read); decay amplitude =
  maximum of the 5-min running mean minus the mean of minutes 150-179 (dex). The P20 entry named "relative enhancement (peak /
  pre-flare)"; the events files hold no FISM2 EUV values before the peak, so the amplitude inside the 180 minutes replaces it.
  A = FISM2 target; OPIF forecast (mean of the 5 seeds; GRU-z and FCN-z); forecasts of the Kim setting, of the Kim et al. model
  with GOES input (same architecture) and of OPIF without the context inputs.
- Reported (flare bootstrap, 10,000): the main descriptive comparison of P20 - shape error OPIF-vs-observation minus
  FISM2-vs-observation; the same for the correlation; shape error OPIF minus each comparison arm (design file addition);
  decay amplitude FISM2 - observation and OPIF - observation; the level offset and its spread. The level calibration of X11
  does not enter: a constant per flare and band cancels in every quantity except the offset.
- How it will be read (fixed now): if FISM2 itself is far from the observed shape (shape error of FISM2 against the observation
  comparable to or larger than that of the forecast against FISM2), the EUV skill of every model in this benchmark is a
  statement about reproducing FISM2, and the paper says so with these numbers; if FISM2 is close to the observed shape, the
  forecast-against-observation numbers are reported as the independent check that Kim et al. list as future work.
- Volume: about 70 flares x 4-5 hourly EVE files of about 20 MB (not kept), about 650 daily EUVS files.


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

## 2026-12-09 — Outcomes of patch_v29 / patch_v30 and IEEE TGRS finalization

- **patch_v29 outcomes (`results_x29`)**:
  - **X6L-A confirmed** (pre-registered GOES-R EUVS He II 30.4 nm level accuracy, 904 new isolated flares): OPIF minus PAPER-GOES = `-0.0260` `[-0.0274, -0.0245]` dex (`GRU-z`, 6.4% vs 13.0%) and `-0.0206` `[-0.0218, -0.0194]` dex (`FCN-z`, 6.9% vs 12.1%), both Holm `p = 0.0002`.
  - **X1c-A confirmed** (GOES input cost across all 5 Kim et al. architectures on 905 new isolated flares): `+4.10` to `+5.70` %p (`+2.1` to `+3.4` %p excluding the 24 FISM2 defect flares; `+1.5` to `+3.4` %p on 95 test flares), all Holm `p < 0.001`.
  - **X6b note**: Earth-eclipse minutes on SDO/EVE (`T059`, `V00554`) are filtered via the 0.3 dex median rule (`x6b_*.csv`).
- **patch_v30 (`X30`, `results_x30`)**: Extracted per-flare and lead-curve summary CSVs from frozen server predictions for publication figures; no model retraining.
- **Manuscript & deferral**: Target journal finalized as *IEEE Transactions on Geoscience and Remote Sensing (TGRS)* (10-page standalone format, 16 figures, 2 tables; D-RAP 10 MHz section omitted from the main manuscript to focus on multi-band irradiance forecasting and independent satellite EUV validation). Sealed post-2026-11-01 flares (`X7`) and real-time shadow replay (`P19`) remain deferred as future operational validation.
