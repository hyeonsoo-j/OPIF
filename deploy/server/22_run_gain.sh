#!/usr/bin/env bash
# Step 22 - patch_v27: raising the accuracy of OPIF (design: fism2_repro/docs/decisions_append_x27.md). Run inside tmux.
#   bash 22_run_gain.sh                           every step (finished models are kept on a rerun)
#   ONLY="ANALYZE PACKLIGHT" bash 22_run_gain.sh  selected steps (ONLY=ANALYZE,PACKLIGHT is accepted too)
# GPU for steps X12 and X13 (25 small models in all); everything else reads saved forecasts.
# No existing file of src/, no run.py and no existing result folder is changed.
# Steps
#   RECORD    appends docs/decisions_append_x27.md to fism2_repro/docs/decisions.md once (before the runs)
#   CODE      copies the new files into fism2_repro_ctx
#   TEST      pytest tests/test_x_gain.py in fism2_repro_ctx (5 tests; one trains a tiny model)
#   BUILD     scripts/x_build_recent.py -> fism2_repro_ctx/data/processed/x_events_recent.npz, x_recent_rows.csv
#             (dataset + forward flares; the forward isolated flares before 2025-01-01 join the training pool)
#   X12       fism2_repro_ctx, OPIF (GRU-z, FCN-z; 5 seeds; FCN converter, context inputs) on x_events_recent.npz,
#             --predict-extra -> p2_zscore_full_in-goes_convnn_x12
#   X13       fism2_repro_ctx, the other networks of configs/p2_zscore.yaml (LSTM-z, RNN-z, Transformer-z; 5 seeds) in the
#             pipeline of OPIF on x_events_merged.npz, --predict-extra -> p2_zscore_full_in-goes_convnn_x13
#   ANALYZE   notebooks/x_gain_analysis.py: x11 (level calibration with recent flares; no training), x12, x13 -> results_x27/
#   PACKLIGHT -> x27_tables.tar.gz (tables, decisions, logs; under 1 MB)
#   PACK      -> x27_results.tar.gz (+ the prediction arrays of the two new runs; no model weights)
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"; OUT="$BUNDLE_DIR/results_x27"; PROC="$DST/data/processed"
EV_C="$PROC/events_latis.npz"; FWD="$SRC/data/processed/events_forward.npz"
[ -d "$SRC/scripts/download" ] || die "fism2_repro missing"
[ -f "$SRC/notebooks/x_gain_analysis.py" ] || die "fism2_repro/notebooks/x_gain_analysis.py missing - unzip patch_v27.zip in $BUNDLE_DIR first"
[ -f "$SRC/notebooks/x_more_analysis.py" ] && [ -f "$SRC/notebooks/x_extra_analysis.py" ] || die "x_more_analysis.py / x_extra_analysis.py missing - patch_v25 and patch_v26 must be unpacked"
[ -d "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" ] || die "fism2_repro_ctx/results/..._fwd_p17 missing - stage A of patch_v23 must have run"
[ -f "$PROC/x_events_merged.npz" ] && [ -f "$PROC/x_merged_rows.csv" ] || die "$PROC/x_events_merged.npz or x_merged_rows.csv missing - 19_run_extra.sh (patch_v24, step BUILD) must have run"
for f in "$EV_C" "$FWD"; do [ -f "$f" ] || die "missing input: $f"; done
mkdir -p "$OUT"; rm -f "$LOGDIR/22_run_gain.done"
ONLY="${ONLY:-}"; ONLY="${ONLY//,/ }"
exec > >(tee -a "$LOGDIR/22_run_gain.log") 2>&1
log "patch_v27 start (ONLY=${ONLY:-all})"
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
sub_failed() { failed+=($(cat "$LOGDIR/.x27_failed_$1" 2>/dev/null)); }     # failures of a subshell step
SEEDS5="${SEEDS5:-0,1,2,3,4}"; CTXIN="f107_log,bg_goes_b_24h"; BEFORE="2025-01-01"
EVR="$PROC/x_events_recent.npz"

if want RECORD; then
  DEC="$SRC/docs/decisions.md"; APP="$SRC/docs/decisions_append_x27.md"
  if [ ! -f "$APP" ]; then failed+=("RECORD"); log "!!! missing $APP"
  elif grep -q 'patch_v27: designs fixed before any run' "$DEC" 2>/dev/null; then log "decisions.md already holds the patch_v27 entry"
  elif [ "$DRY_RUN" = "1" ]; then log "(dry run) would append $APP to $DEC"
  else cat "$APP" >> "$DEC" && log "appended to decisions.md: docs/decisions_append_x27.md"; fi
fi

if want CODE; then
  for f in notebooks/x_gain_analysis.py notebooks/x_more_analysis.py notebooks/x_extra_analysis.py scripts/x_build_recent.py scripts/x_build_inputs.py \
           tests/test_x_gain.py tests/test_x_extra.py docs/decisions_append_x27.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

if want TEST; then ( failed=(); cd "$DST" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST && go TEST -m pytest -q tests/test_x_gain.py; echo "${failed[*]:-}" > "$LOGDIR/.x27_failed_t" ); sub_failed t; fi

if want BUILD; then
  ( failed=(); cd "$DST" && go BUILD scripts/x_build_recent.py --events "$EV_C" --forward "$FWD" --out-dir "$PROC" --before "$BEFORE"
    echo "${failed[*]:-}" > "$LOGDIR/.x27_failed_b" )
  sub_failed b
fi

if want X12; then
  if [ -f "$EVR" ] || [ "$DRY_RUN" = "1" ]; then
    ( failed=(); cd "$DST" && export FISM_CONTEXT_INPUTS="$CTXIN" && unset FISM_GOES_POST
      go_train X12-recent run.py --exp p2_zscore --protocol full --workers "$WORKERS" --seeds "$SEEDS5" --models GRU-z,FCN-z \
          --events "$EVR" --input goes_convnn --predict-extra --tag x12
      echo "${failed[*]:-}" > "$LOGDIR/.x27_failed_x" )
    sub_failed x
  else failed+=("X12"); log "!!! X12: $EVR missing (step BUILD)"; fi
fi

if want X13; then
  ( failed=(); cd "$DST" && export FISM_CONTEXT_INPUTS="$CTXIN" && unset FISM_GOES_POST
    go_train X13-networks run.py --exp p2_zscore --protocol full --workers "$WORKERS" --seeds "$SEEDS5" --models LSTM-z,RNN-z,Transformer-z \
        --events "$PROC/x_events_merged.npz" --input goes_convnn --predict-extra --tag x13
    echo "${failed[*]:-}" > "$LOGDIR/.x27_failed_n" )
  sub_failed n
fi

if want ANALYZE; then
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    go ANALYZE "$SRC/notebooks/x_gain_analysis.py" --orig "$SRC" --ctx "$DST" --out "$OUT" --part x11 x12 x13
    echo "${failed[*]:-}" > "$LOGDIR/.x27_failed_a" )
  sub_failed a
fi

LIGHT=(results_x27 run_logs/22_run_gain.log fism2_repro_ctx/data/processed/x_recent_rows.csv)
FULL=(fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_x12 fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_x13)
pack() {
  local name="$1"; shift; cd "$BUNDLE_DIR"; local L=()
  for p in "$@"; do [ -e "$p" ] && L+=("$p"); done
  run tar czhf "$name" --exclude='*.pt' "${L[@]}" && sha256sum "$name" | tee "$name.sha256" && ls -lh "$name"
}
log "finished the runs. failed so far: ${failed[*]:-none}"
if want PACKLIGHT; then pack x27_tables.tar.gz "${LIGHT[@]}"; fi
if want PACK; then pack x27_results.tar.gz "${LIGHT[@]}" "${FULL[@]}"; fi
log "patch_v27 finished. failed: ${failed[*]:-none}"
echo "failed: ${failed[*]:-none}" > "$LOGDIR/22_run_gain.done"
