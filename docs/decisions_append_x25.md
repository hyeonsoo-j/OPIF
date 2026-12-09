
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
