#!/usr/bin/env bash
# Step 20 - patch_v25: completes the extra experiments X1-X5 of patch_v24 (19_run_extra.sh). Run inside tmux. GPU for X1M only.
#   bash 20_run_extra_fix.sh                        every step (finished models are kept on a rerun)
#   ONLY="ANALYZE PACKLIGHT" bash 20_run_extra_fix.sh   selected steps (ONLY=ANALYZE,PACKLIGHT is accepted too)
# Why: on 2026-11-30 (afternoon) run.py --predict-forward finished in fism2_repro WITHOUT writing forward forecasts (no oofF_*,
# no forward_rows.csv), although the same command had written them there at noon (P17) and still does in fism2_repro_ctx.
# X1-A and X4-B therefore had no forecasts of the Kim et al. models, and the analysis of patch_v24 stopped before X4 / X5.
# Here the forward forecasts of the Kim et al. models are made through the merged events file and --predict-extra (the route
# of X4 / X5, which does not need --predict-forward), the analysis no longer stops at a missing piece, and the state of the
# code in both copies is written down. No existing file of src/, no run.py and no existing result folder is changed.
# Steps
#   DIAG      reads only: fingerprints of run.py, src/data/pool.py, src/experiments/cv.py in both copies -> run_logs/x25_code_state.txt
#   RECORD    appends docs/decisions_append_x25.md to fism2_repro/docs/decisions.md once (before the runs)
#   CODE      copies the changed files of this patch into fism2_repro_ctx
#   TEST      pytest tests/test_x_extra.py in fism2_repro_ctx (12 tests; one trains a tiny model)
#   X1M       fism2_repro: x_events_mergedo.npz (dataset + forward flares as rows outside the isolation rule), then the models of
#             Kim et al. (FCN, RNN, LSTM, GRU, Transformer; 5 seeds) on it with --predict-extra:
#             GOES XRS-B input -> repro_cv96_full_in-goes_b_x1m, FISM2 input -> repro_cv96_full_x1m
#   X1C       only if X1M left no forward forecasts (or FORCE_X1C=1): the same models in fism2_repro_ctx without context inputs,
#             --predict-forward -> repro_cv96_full[_in-goes_b]_fwd_x1c
#   CHECK     the reruns reproduce the test forecasts of the first X1 runs -> run_logs/x25_repro_check.csv
#             (reported only: first X1 run against the E1 run of early November -> run_logs/x25_repro_check_e1.csv)
#   ANALYZE   notebooks/x_extra_analysis.py, all parts -> results_x24/ (tables and decisions of X1-X5)
#   PACKLIGHT -> x25_tables.tar.gz (tables, decisions, logs; under 1 MB)
#   PACK      -> x25_results.tar.gz (+ the prediction arrays of the new runs; no model weights)
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"; OUT="$BUNDLE_DIR/results_x24"
[ -d "$SRC/scripts/download" ] || die "fism2_repro missing"
[ -d "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" ] || die "fism2_repro_ctx/results/..._fwd_p17 missing - stage A of patch_v23 (18_stageA.sh) must have run"
[ -f "$SRC/notebooks/x_extra_analysis.py" ] || die "fism2_repro/notebooks/x_extra_analysis.py missing - unzip patch_v25.zip in $BUNDLE_DIR first"
mkdir -p "$OUT"; rm -f "$LOGDIR/20_run_extra_fix.done"
ONLY="${ONLY:-}"; ONLY="${ONLY//,/ }"
exec > >(tee -a "$LOGDIR/20_run_extra_fix.log") 2>&1
log "patch_v25 start (ONLY=${ONLY:-all})"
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
sub_failed() { failed+=($(cat "$LOGDIR/.x25_failed_$1" 2>/dev/null)); }     # failures of a subshell step
EV_O="$(REPO="$SRC" latest_events)"                      # events file of the earlier runs in fism2_repro (as 19_run_extra.sh)
FWD="$SRC/data/processed/events_forward.npz"
EVM_O="$SRC/data/processed/x_events_mergedo.npz"; ROWS_O="$SRC/data/processed/x_merged_rowso.csv"
SEEDS5="${SEEDS5:-0,1,2,3,4}"; ARCHS="FCN,RNN,LSTM,GRU,Transformer"
for f in "$EV_O" "$FWD"; do [ -f "$f" ] || die "missing input: $f"; done
log "events: original $EV_O | forward $FWD"
X1G="$SRC/results/repro_cv96_full_in-goes_b"; X1F="$SRC/results/repro_cv96_full"       # + _fwd_x1 (first runs), _x1m (merged file)
C1G="$DST/results/repro_cv96_full_in-goes_b_fwd_x1c"; C1F="$DST/results/repro_cv96_full_fwd_x1c"
# forward forecasts present? $1 = folder, $2 = file prefix, $3 = table of the rows, $4 = least number of rows
has_fwd() { [ "$(ls "$1"/"$2"_*_s*.npy 2>/dev/null | wc -l)" -ge 25 ] && [ -f "$1/$3" ] && [ "$(wc -l < "$1/$3")" -gt "$4" ]; }

if want DIAG; then
  { echo "code state at $(date '+%F %T')  (expected = the files of patch_v23.zip, which both copies held during stage A)"
    echo "expected: 9bf326371f14e43b  9281 bytes  run.py | 8a50411dcbd4584e  33949 bytes  src/data/pool.py | a62f4e232c862735  25469 bytes  src/experiments/cv.py"
    for R in "$SRC" "$DST"; do
      echo "== $R"
      for f in run.py src/data/pool.py src/experiments/cv.py; do
        if [ -f "$R/$f" ]; then
          echo "$(sha256sum "$R/$f" | cut -c1-16)  $(stat -c %s "$R/$f") bytes  modified $(stat -c %y "$R/$f" | cut -c1-19)  lines with 'forward': $(grep -c forward "$R/$f")  $f"
        else echo "MISSING  $f"; fi
      done
      ls -l --time-style=long-iso "$R"/src/experiments/__pycache__/cv.*.pyc 2>/dev/null | awk '{print "   bytecode:", $6, $7, $8}'
      [ -d "$R/.git" ] && { echo "   git: $(git -C "$R" log -1 --format='%h %ci' 2>/dev/null)"; git -C "$R" status --short 2>/dev/null | head -10 | sed 's/^/   git status: /'; }
    done
    for f in run.py src/data/pool.py src/experiments/cv.py; do
      if cmp -s "$SRC/$f" "$DST/$f"; then echo "$f: the two copies are identical"
      else echo "$f: the two copies DIFFER (< fism2_repro, > fism2_repro_ctx; first 60 lines of the difference)"; diff "$SRC/$f" "$DST/$f" | head -60; fi
    done
    echo "forward forecasts written by --predict-forward (count of oofF_*.npy):"
    for d in "$SRC"/results/*_fwd_* "$DST"/results/*_fwd_*; do
      [ -d "$d" ] && echo "   $(ls "$d"/oofF_*.npy 2>/dev/null | wc -l)  $(stat -c %y "$d" | cut -c1-16)  ${d#$BUNDLE_DIR/}"
    done
  } 2>&1 | tee "$LOGDIR/x25_code_state.txt"
fi

if want RECORD; then
  DEC="$SRC/docs/decisions.md"; APP="$SRC/docs/decisions_append_x25.md"
  if [ ! -f "$APP" ]; then failed+=("RECORD"); log "!!! missing $APP"
  elif grep -q 'patch_v25: forward forecasts of the Kim et al. models through the merged file' "$DEC" 2>/dev/null; then log "decisions.md already holds the patch_v25 entry"
  elif [ "$DRY_RUN" = "1" ]; then log "(dry run) would append $APP to $DEC"
  else cat "$APP" >> "$DEC" && log "appended to decisions.md: docs/decisions_append_x25.md"; fi
fi

if want CODE; then
  for f in scripts/x_build_inputs.py notebooks/x_extra_analysis.py tests/test_x_extra.py docs/decisions_append_x25.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

# the tests run in the ctx copy: one of them needs --predict-forward to write its forecasts, which fism2_repro did not do (see DIAG)
if want TEST; then ( failed=(); cd "$DST" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST && go TEST -m pytest -q tests/test_x_extra.py; echo "${failed[*]:-}" > "$LOGDIR/.x25_failed_t" ); sub_failed t; fi

if want X1M; then
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    go X1M-build scripts/x_build_inputs.py append --events "$EV_O" --forward "$FWD" --out-dir "$SRC/data/processed" --tag o
    if [ -f "$EVM_O" ] || [ "$DRY_RUN" = "1" ]; then
      P=(--exp repro_cv96 --protocol full --events "$EVM_O" --workers "$WORKERS" --seeds "$SEEDS5" --models "$ARCHS" --predict-extra --tag x1m)
      go_train X1M-goes run.py "${P[@]}" --input goes_b
      go_train X1M-fism run.py "${P[@]}"
    else log "!!! $EVM_O missing - the runs on the merged file are skipped"; fi
    echo "${failed[*]:-}" > "$LOGDIR/.x25_failed_m" )
  sub_failed m
fi

NEED_C=0
{ has_fwd "${X1G}_x1m" oofN extra_rows.csv 1000 && has_fwd "${X1F}_x1m" oofN extra_rows.csv 1000; } || \
{ has_fwd "${X1G}_fwd_x1" oofF forward_rows.csv 1000 && has_fwd "${X1F}_fwd_x1" oofF forward_rows.csv 1000; } || NEED_C=1
[ "$DRY_RUN" = "1" ] && NEED_C=0
[ "${FORCE_X1C:-0}" = "1" ] && NEED_C=1
if want X1C && [ "$NEED_C" = "1" ]; then
  log "=== X1C: no forward forecasts of the Kim et al. models in fism2_repro - the same models in the ctx copy, without context inputs"
  ( failed=(); cd "$DST" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    P=(--exp repro_cv96 --protocol full --events "$EV_O" --workers "$WORKERS" --seeds "$SEEDS5" --models "$ARCHS" --predict-forward --forward-events "$FWD" --tag x1c)
    go_train X1C-goes run.py "${P[@]}" --input goes_b
    go_train X1C-fism run.py "${P[@]}"
    echo "${failed[*]:-}" > "$LOGDIR/.x25_failed_c" )
  sub_failed c
elif want X1C; then log "X1C not needed (forward forecasts of the Kim et al. models exist in fism2_repro)"; fi

if want CHECK; then
  cd "$SRC"; PAIRS=()
  for p in "${X1G}_x1m=${X1G}_fwd_x1" "${X1F}_x1m=${X1F}_fwd_x1" "$C1G=${X1G}_fwd_x1" "$C1F=${X1F}_fwd_x1"; do
    [ -d "${p%%=*}" ] && PAIRS+=(--pair "$p")
  done
  if [ "${#PAIRS[@]}" -gt 0 ] || [ "$DRY_RUN" = "1" ]; then go CHECK scripts/p23_repro_check.py --models "$ARCHS" --out "$LOGDIR/x25_repro_check.csv" "${PAIRS[@]}"
  else log "CHECK: no rerun folder to compare"; fi
  if [ -d "$X1F" ] && [ -d "${X1F}_fwd_x1" ]; then          # reported only: E1 was made with the code of early November (seeds 0-2)
    log "=== CHECK-E1 (reported only, never counted as a failure): first X1 run with FISM2 input against the E1 run"
    run "$PY" scripts/p23_repro_check.py --models "$ARCHS" --seeds 0,1,2 --out "$LOGDIR/x25_repro_check_e1.csv" --pair "${X1F}_fwd_x1=$X1F" || log "CHECK-E1 could not be made"
  fi
fi

if want ANALYZE; then
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    go ANALYZE "$SRC/notebooks/x_extra_analysis.py" --orig "$SRC" --ctx "$DST" --out "$OUT" --part x2 x1 x3 x4 --tag x4
    [ -d "$DST/results/p2_zscore_full_in-goes_convnn_next_x4h" ] && go ANALYZE-V2 "$SRC/notebooks/x_extra_analysis.py" --orig "$SRC" --ctx "$DST" --out "$OUT" --part x4 --tag x4h
    echo "${failed[*]:-}" > "$LOGDIR/.x25_failed_a" )
  sub_failed a
fi

LIGHT=(results_x24 run_logs/20_run_extra_fix.log run_logs/x25_code_state.txt run_logs/x25_repro_check.csv run_logs/x25_repro_check_e1.csv
       run_logs/19_run_extra.log run_logs/x24_repro_check.csv fism2_repro/data/processed/x_merged_rowso.csv fism2_repro_ctx/data/processed/x_merged_rows.csv)
FULL=(fism2_repro/results/repro_cv96_full_in-goes_b_x1m fism2_repro/results/repro_cv96_full_x1m
      fism2_repro_ctx/results/repro_cv96_full_in-goes_b_fwd_x1c fism2_repro_ctx/results/repro_cv96_full_fwd_x1c
      fism2_repro/data/processed/x_events_mergedo.npz)
pack() {
  local name="$1"; shift; cd "$BUNDLE_DIR"; local L=()
  for p in "$@"; do [ -e "$p" ] && L+=("$p"); done
  run tar czhf "$name" --exclude='*.pt' "${L[@]}" && sha256sum "$name" | tee "$name.sha256" && ls -lh "$name"
}
log "finished the runs. failed so far: ${failed[*]:-none}"
if want PACKLIGHT; then pack x25_tables.tar.gz "${LIGHT[@]}"; fi
if want PACK; then pack x25_results.tar.gz "${LIGHT[@]}" "${FULL[@]}"; fi
log "patch_v25 finished. failed: ${failed[*]:-none}"
echo "failed: ${failed[*]:-none}" > "$LOGDIR/20_run_extra_fix.done"
