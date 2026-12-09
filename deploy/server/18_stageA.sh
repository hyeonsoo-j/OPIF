#!/usr/bin/env bash
# Step 18 - paper-1 stage A of P17-P21 (designs: docs/decisions.md, 2026-11-30). Run inside tmux; downloads take hours, then GPU.
#   bash 18_stageA.sh                       every step (finished downloads and finished models are kept on a rerun)
#   ONLY="PROBE HEK" bash 18_stageA.sh      selected steps
# Steps
#   CODE   copy the changed code of patch_v23 into fism2_repro_ctx/ (the P16 copy; nothing else there changes)
#   PROBE  scripts/probe_p23.py: what HEK, LISIRD, NGDC (GOES-19 XRS, flare summary, EXIS EUVS), LASP (SDO/EVE) and SWPC offer
#          -> fism2_repro/results/probe_p23/report.txt (small requests; used to write the EUV download of P20)
#   HEK    HEK SWPC M/X records 2023-03-25 .. 2026-11-02 -> external/flare_list/hek_swpc_mx_2023_2026.csv,
#          forward catalogue 2023-03-31 .. 2026-10-31 with the isolation rule on the joined catalogue -> data/processed/flare_catalogue_forward.csv
#   DL     forward downloads into a SEPARATE root data/download_fwd (calibration.json copied, unchanged): F10.7 table (refreshed),
#          GOES XRS 1-min science (GOES-16/18/19), FISM2 fism_flare_hr. Resumes; rerun the step if some requests failed.
#   BUILD  data/processed/events_forward.npz (build_events.py --stage forward; same rules as the dataset), copied to the ctx copy
#   DET    armed peak detector (k = 2, r = 2 as in the paper) on the forward flares -> results/full_server_fwd/ (no training)
#   P17    GPU: GRU-z / FCN-z, 5 seeds, retrained exactly as before and predicting the forward flares (oofF_*):
#          fism2_repro:     FISM2 input (Kim et al. setting)       -> results/p2_zscore_full_fwd_p17
#                           GOES + FCN converter, no context        -> results/p2_zscore_full_in-goes_convnn_fwd_p17
#          fism2_repro_ctx: GOES + FCN converter + context (OPIF)   -> results/p2_zscore_full_in-goes_convnn_fwd_p17
#                           FISM2 input + context (secondary)       -> results/p2_zscore_full_fwd_p17
#   P18    GPU, fism2_repro_ctx, GOES + FCN converter: F10.7 only (_fwd_p18f107), 24-h background only (_fwd_p18bg)
#   P21    GPU, fism2_repro_ctx: Optuna TPE with the context inputs, GRU-z 50 trials, FCN-z 40 trials per band network
#          -> results/p21_optuna_ctx_gru, results/p21_optuna_ctx_fcn (the two run side by side)
#   CHECK  do the retrained models reproduce the earlier test predictions (P8 / P16 folders)? -> run_logs/p23_repro_check.csv
#   PACK   -> p23_stageA_results.tar.gz (no model weights)
# The real-time archive of P19 is NOT started here: see RUN_stageA_ko.md (own tmux session, runs for months).
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"
[ -d "$SRC/scripts/download" ] || die "fism2_repro missing"
[ -d "$DST/results" ] || die "fism2_repro_ctx missing - P16 (17_run_ctx.sh) must have run"
exec > >(tee -a "$LOGDIR/18_stageA.log") 2>&1
log "stage A start (ONLY=${ONLY:-all})"
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
failed=()
go() { local id="$1"; shift; log "=== $id: $*"; if ! run "$PY" "$@"; then failed+=("$id"); log "!!! $id failed"; fi; }
go_train() {
  local id="$1"; shift; log "=== $id: $*"
  if run "$PY" "$@"; then return 0; fi
  log "!!! $id failed - once more with FISM_MP_CONTEXT=spawn (finished models are kept)"
  if env FISM_MP_CONTEXT=spawn "$PY" "$@"; then return 0; fi
  failed+=("$id"); log "!!! $id failed"
}
EV_O="$(REPO="$SRC" latest_events)"                      # the events file of the earlier runs in fism2_repro (as 10_run_paper1.sh)
EV_C="$DST/data/processed/events_latis.npz"              # the F10.7-filled events file of P16 (as 17_run_ctx.sh)
FWDROOT="$SRC/data/download_fwd"; FWD="$SRC/data/processed/events_forward.npz"
SEEDS5="${SEEDS5:-0,1,2,3,4}"
log "events: original $EV_O | ctx $EV_C | forward $FWD"

if want CODE; then
  for f in run.py src/data/pool.py src/data/flare_list.py src/experiments/cv.py scripts/tune_optuna.py scripts/probe_p23.py \
           scripts/rt_archive.py scripts/p23_repro_check.py scripts/download/common.py scripts/download/fetch_fism2.py \
           scripts/download/fetch_goes_xrs.py scripts/download/build_events.py scripts/download/fetch_hek_forward.py \
           tests/test_p23_forward.py docs/decisions.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

cd "$SRC"
if want PROBE; then go PROBE scripts/probe_p23.py; fi

if want HEK; then
  go HEK-fetch scripts/download/fetch_hek_forward.py --start 2023-03-25 --end 2026-11-02
  log "=== HEK-catalogue"; run "$PY" -m src.data.flare_list --forward || failed+=("HEK-catalogue")
fi

if want DL; then
  [ -f data/processed/flare_catalogue_forward.csv ] || die "forward catalogue missing - run the HEK step"
  mkdir -p "$FWDROOT"; [ -f "$FWDROOT/calibration.json" ] || cp -p data/download/calibration.json "$FWDROOT/calibration.json"
  cmp -s data/download/calibration.json "$FWDROOT/calibration.json" || die "calibration.json of the forward root differs from data/download"
  go DL-f107 scripts/download/fetch_extras.py --root "$FWDROOT"
  go DL-goes scripts/download/fetch_goes_xrs.py --stage forward --root "$FWDROOT" --workers "${DL_WORKERS_GOES:-3}"
  go DL-fism2 scripts/download/fetch_fism2.py --stage forward --root "$FWDROOT" --workers "${DL_WORKERS:-2}"
fi

if want BUILD; then
  if [ -f "$FWD" ]; then log "BUILD: $FWD exists - kept (move it away to rebuild)"
  else go BUILD scripts/download/build_events.py --stage forward --root "$FWDROOT" --out "$FWD"; fi
  [ -f "$FWD" ] && cp -p "$FWD" "$DST/data/processed/events_forward.npz"
  [ -f data/processed/flare_catalogue_forward.csv ] && cp -p data/processed/flare_catalogue_forward.csv "$DST/data/processed/"
fi

if want DET; then
  [ -f "$FWD" ] || die "no $FWD - run BUILD"
  go DET notebooks/peak_detector.py --events "$FWD" --root "$FWDROOT" --out results/full_server_fwd --rearm --save-streams --tag _v3
fi

COMMON=(--exp p2_zscore --protocol full --workers "$WORKERS" --seeds "$SEEDS5" --models GRU-z,FCN-z --predict-forward --forward-events "$FWD")
if want P17 || want P18 || want P21; then [ -f "$FWD" ] || die "no $FWD - run BUILD"; fi
if want P17; then
  ( cd "$SRC" && unset FISM_CONTEXT_INPUTS
    go_train P17-kim run.py "${COMMON[@]}" --events "$EV_O" --tag p17
    go_train P17-noctx run.py "${COMMON[@]}" --events "$EV_O" --input goes_convnn --tag p17
    echo "${failed[*]:-}" > "$LOGDIR/.p23_failed_a" )
  ( cd "$DST" && export FISM_CONTEXT_INPUTS="f107_log,bg_goes_b_24h"
    go_train P17-opif run.py "${COMMON[@]}" --events "$EV_C" --input goes_convnn --tag p17
    go_train P17-fismctx run.py "${COMMON[@]}" --events "$EV_C" --tag p17
    echo "${failed[*]:-}" > "$LOGDIR/.p23_failed_b" )
  failed+=($(cat "$LOGDIR/.p23_failed_a" "$LOGDIR/.p23_failed_b" 2>/dev/null))
fi
if want P18; then
  ( cd "$DST"
    FISM_CONTEXT_INPUTS="f107_log" go_train P18-f107 run.py "${COMMON[@]}" --events "$EV_C" --input goes_convnn --tag p18f107
    FISM_CONTEXT_INPUTS="bg_goes_b_24h" go_train P18-bg run.py "${COMMON[@]}" --events "$EV_C" --input goes_convnn --tag p18bg
    echo "${failed[*]:-}" > "$LOGDIR/.p23_failed_c" )
  failed+=($(cat "$LOGDIR/.p23_failed_c" 2>/dev/null))
fi
if want P21; then
  cd "$DST"
  export FISM_INPUT=goes_convnn FISM_PREDICT_FORWARD=1 FISM_FORWARD_EVENTS="$FWD"; unset FISM_CONTEXT_INPUTS
  T=(scripts/tune_optuna.py --protocol full --events "$EV_C" --config p14_context --seeds 0 1 2 3 4 --workers 1)
  log "=== P21: GRU-z (50 trials) and FCN-z (40 trials per band) side by side; logs run_logs/18_p21_gru.log, 18_p21_fcn.log"
  if [ "$DRY_RUN" != "1" ]; then
    "$PY" "${T[@]}" --spec GRU-z --family gru --trials 50 --exp-id p21_optuna_ctx_gru > "$LOGDIR/18_p21_gru.log" 2>&1 & pg=$!
    "$PY" "${T[@]}" --spec FCN-z --family fcn --trials 40 --exp-id p21_optuna_ctx_fcn > "$LOGDIR/18_p21_fcn.log" 2>&1 & pf=$!
    wait $pg || { failed+=("P21-gru"); log "!!! P21 GRU-z failed (run_logs/18_p21_gru.log)"; }
    wait $pf || { failed+=("P21-fcn"); log "!!! P21 FCN-z failed (run_logs/18_p21_fcn.log)"; }
    tail -n 3 "$LOGDIR/18_p21_gru.log" "$LOGDIR/18_p21_fcn.log"
  fi
  unset FISM_INPUT FISM_PREDICT_FORWARD FISM_FORWARD_EVENTS
fi

if want CHECK; then
  cd "$SRC"
  go CHECK scripts/p23_repro_check.py --out "$LOGDIR/p23_repro_check.csv" \
     --pair "$SRC/results/p2_zscore_full_fwd_p17=$SRC/results/p2_zscore_full_p8" \
     --pair "$SRC/results/p2_zscore_full_in-goes_convnn_fwd_p17=$SRC/results/p2_zscore_full_in-goes_convnn_p8" \
     --pair "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17=$DST/results/p2_zscore_full_in-goes_convnn_p8" \
     --pair "$DST/results/p2_zscore_full_fwd_p17=$DST/results/p2_zscore_full_p8"
fi

if want PACK; then
  cd "$BUNDLE_DIR"
  L=()
  for p in fism2_repro/results/probe_p23 fism2_repro/results/full_server_fwd fism2_repro/data/processed/events_forward.npz \
           fism2_repro/data/processed/flare_catalogue_forward.csv fism2_repro/external/flare_list/hek_swpc_mx_2023_2026.csv \
           fism2_repro/external/flare_list/hek_swpc_mx_2023_2026.log.csv fism2_repro/data/download_fwd/logs \
           fism2_repro/data/download_fwd/extras/f107_daily.csv fism2_repro/data/download_fwd/calibration.json \
           fism2_repro/results/p2_zscore_full_fwd_p17 fism2_repro/results/p2_zscore_full_in-goes_convnn_fwd_p17 \
           fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_fwd_p17 fism2_repro_ctx/results/p2_zscore_full_fwd_p17 \
           fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_fwd_p18f107 fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_fwd_p18bg \
           fism2_repro_ctx/results/p21_optuna_ctx_gru fism2_repro_ctx/results/p21_optuna_ctx_fcn \
           run_logs/18_stageA.log run_logs/18_p21_gru.log run_logs/18_p21_fcn.log run_logs/p23_repro_check.csv; do
    [ -e "$p" ] && L+=("$p") || log "pack: not found (skipped) $p"
  done
  run tar czhf p23_stageA_results.tar.gz --exclude='*.pt' "${L[@]}" && ls -lh p23_stageA_results.tar.gz && sha256sum p23_stageA_results.tar.gz
fi
log "stage A finished. failed: ${failed[*]:-none}"
