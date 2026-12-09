#!/usr/bin/env bash
# Step 21 - patch_v26: more experiments after X1-X5 (design: fism2_repro/docs/decisions_append_x26.md). Run inside tmux.
#   bash 21_run_more.sh                         every step (finished models are kept on a rerun)
#   ONLY="ANALYZE PACKLIGHT" bash 21_run_more.sh    selected steps (ONLY=ANALYZE,PACKLIGHT is accepted too)
# GPU for step X10 only (two runs of the Kim et al. configuration, about 15 minutes); everything else reads saved forecasts.
# No existing file of src/, no run.py and no existing result folder is changed.
# Steps
#   DIAG      reads only: is src/experiments/cv.py of fism2_repro still the version without forward saving? -> run_logs/x26_code_state.txt
#   RECORD    appends docs/decisions_append_x26.md to fism2_repro/docs/decisions.md once (before the runs)
#   CODE      copies the new files into fism2_repro_ctx
#   TEST      pytest tests/test_x_more.py in fism2_repro_ctx (5 tests; one trains tiny models)
#   X10       fism2_repro_ctx, configuration of Kim et al. (FCN, RNN, LSTM, GRU, Transformer; 5 seeds), GOES XRS-B input, merged
#             events file, --predict-extra: with the two context inputs of OPIF -> repro_cv96_full_in-goes_b_x10,
#             control without them -> repro_cv96_full_in-goes_b_x10c
#   CHECK     the control reproduces the test forecasts of the X1 runs in fism2_repro -> run_logs/x26_repro_check.csv
#   ANALYZE   notebooks/x_more_analysis.py: x2c (central comparison against the observation), x10, x9 (where the difference
#             comes from), x8 (X-class intervals) -> results_x26/
#   PACKLIGHT -> x26_tables.tar.gz (tables, decisions, logs; under 1 MB)
#   PACK      -> x26_results.tar.gz (+ the prediction arrays of the two new runs; no model weights)
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"; OUT="$BUNDLE_DIR/results_x26"; PROC="$DST/data/processed"
[ -d "$SRC/scripts/download" ] || die "fism2_repro missing"
[ -f "$SRC/notebooks/x_more_analysis.py" ] || die "fism2_repro/notebooks/x_more_analysis.py missing - unzip patch_v26.zip in $BUNDLE_DIR first"
[ -f "$SRC/notebooks/x_extra_analysis.py" ] || die "fism2_repro/notebooks/x_extra_analysis.py missing - patch_v25 must be unpacked"
[ -d "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" ] || die "fism2_repro_ctx/results/..._fwd_p17 missing - stage A of patch_v23 must have run"
[ -d "$SRC/results/repro_cv96_full_in-goes_b_x1m" ] || die "fism2_repro/results/repro_cv96_full_in-goes_b_x1m missing - 20_run_extra_fix.sh (patch_v25) must have run"
[ -f "$PROC/x_events_merged.npz" ] && [ -f "$PROC/x_merged_rows.csv" ] || die "$PROC/x_events_merged.npz or x_merged_rows.csv missing - 19_run_extra.sh (patch_v24, step BUILD) must have run"
mkdir -p "$OUT"; rm -f "$LOGDIR/21_run_more.done"
ONLY="${ONLY:-}"; ONLY="${ONLY//,/ }"
exec > >(tee -a "$LOGDIR/21_run_more.log") 2>&1
log "patch_v26 start (ONLY=${ONLY:-all})"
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
sub_failed() { failed+=($(cat "$LOGDIR/.x26_failed_$1" 2>/dev/null)); }     # failures of a subshell step
SEEDS5="${SEEDS5:-0,1,2,3,4}"; ARCHS="FCN,RNN,LSTM,GRU,Transformer"; CTXIN="f107_log,bg_goes_b_24h"
X10="$DST/results/repro_cv96_full_in-goes_b_x10"; X10C="$DST/results/repro_cv96_full_in-goes_b_x10c"

if want DIAG; then
  { echo "code state at $(date '+%F %T')  (patch_v23: cv.py a62f4e232c862735, 25469 bytes, 4 lines with 'forward')"
    for R in "$SRC" "$DST"; do
      f="$R/src/experiments/cv.py"
      echo "$(sha256sum "$f" | cut -c1-16)  $(stat -c %s "$f") bytes  modified $(stat -c %y "$f" | cut -c1-19)  lines with 'forward': $(grep -c forward "$f")  ${f#$BUNDLE_DIR/}"
    done
    if cmp -s "$SRC/src/experiments/cv.py" "$DST/src/experiments/cv.py"; then echo "cv.py: the two copies are identical"
    else echo "cv.py: the two copies DIFFER - in fism2_repro, run.py --predict-forward saves no forward forecasts (see patch_v25); this patch does not need it"; fi
  } 2>&1 | tee "$LOGDIR/x26_code_state.txt"
fi

if want RECORD; then
  DEC="$SRC/docs/decisions.md"; APP="$SRC/docs/decisions_append_x26.md"
  if [ ! -f "$APP" ]; then failed+=("RECORD"); log "!!! missing $APP"
  elif grep -q 'patch_v26: designs fixed before any run' "$DEC" 2>/dev/null; then log "decisions.md already holds the patch_v26 entry"
  elif [ "$DRY_RUN" = "1" ]; then log "(dry run) would append $APP to $DEC"
  else cat "$APP" >> "$DEC" && log "appended to decisions.md: docs/decisions_append_x26.md"; fi
fi

if want CODE; then
  for f in notebooks/x_more_analysis.py notebooks/x_extra_analysis.py scripts/x_build_inputs.py tests/test_x_more.py tests/test_x_extra.py docs/decisions_append_x26.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

if want TEST; then ( failed=(); cd "$DST" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST && go TEST -m pytest -q tests/test_x_more.py; echo "${failed[*]:-}" > "$LOGDIR/.x26_failed_t" ); sub_failed t; fi

if want X10; then
  ( failed=(); cd "$DST" && unset FISM_GOES_POST
    P=(--exp repro_cv96 --protocol full --events "$PROC/x_events_merged.npz" --workers "$WORKERS" --seeds "$SEEDS5" --models "$ARCHS" --predict-extra --input goes_b)
    export FISM_CONTEXT_INPUTS="$CTXIN"
    go_train X10-context run.py "${P[@]}" --tag x10
    unset FISM_CONTEXT_INPUTS
    go_train X10-control run.py "${P[@]}" --tag x10c
    echo "${failed[*]:-}" > "$LOGDIR/.x26_failed_x" )
  sub_failed x
fi

if want CHECK; then
  cd "$SRC"
  if [ -d "$X10C" ] || [ "$DRY_RUN" = "1" ]; then
    go CHECK scripts/p23_repro_check.py --models "$ARCHS" --out "$LOGDIR/x26_repro_check.csv" --pair "$X10C=$SRC/results/repro_cv96_full_in-goes_b_x1m"
  else log "CHECK: $X10C missing - nothing to compare"; fi
fi

if want ANALYZE; then
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    go ANALYZE "$SRC/notebooks/x_more_analysis.py" --orig "$SRC" --ctx "$DST" --out "$OUT" --part x2c x10 x9 x8
    echo "${failed[*]:-}" > "$LOGDIR/.x26_failed_a" )
  sub_failed a
fi

LIGHT=(results_x26 run_logs/21_run_more.log run_logs/x26_code_state.txt run_logs/x26_repro_check.csv)
FULL=(fism2_repro_ctx/results/repro_cv96_full_in-goes_b_x10 fism2_repro_ctx/results/repro_cv96_full_in-goes_b_x10c)
pack() {
  local name="$1"; shift; cd "$BUNDLE_DIR"; local L=()
  for p in "$@"; do [ -e "$p" ] && L+=("$p"); done
  run tar czhf "$name" --exclude='*.pt' "${L[@]}" && sha256sum "$name" | tee "$name.sha256" && ls -lh "$name"
}
log "finished the runs. failed so far: ${failed[*]:-none}"
if want PACKLIGHT; then pack x26_tables.tar.gz "${LIGHT[@]}"; fi
if want PACK; then pack x26_results.tar.gz "${LIGHT[@]}" "${FULL[@]}"; fi
log "patch_v26 finished. failed: ${failed[*]:-none}"
echo "failed: ${failed[*]:-none}" > "$LOGDIR/21_run_more.done"
