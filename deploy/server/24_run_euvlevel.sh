#!/usr/bin/env bash
# Step 24 - patch_v29: X6b (X6 without the SDO eclipse minutes), X6L (level of the EUV forecasts against the observation),
# X1c (cost of the real-time input for the models of Kim et al., with intervals).
# Design: fism2_repro/docs/decisions_append_x29.md (appended to docs/decisions.md by step RECORD, before the analysis). Run inside tmux.
#   bash 24_run_euvlevel.sh                              every step
#   ONLY="ANALYZE PACKLIGHT" bash 24_run_euvlevel.sh     selected steps (ONLY=ANALYZE,PACKLIGHT is accepted too)
#   PARTS="x6l x1c" bash 24_run_euvlevel.sh              selected parts of the analysis (default: x6b x6l x1c)
# No GPU, no training, no download: the reduced observations of patch_v28 and the forecasts already on disk are read.
# No existing file is changed.
# Steps
#   RECORD    appends docs/decisions_append_x29.md to fism2_repro/docs/decisions.md once
#   CODE      copies the new files into fism2_repro_ctx
#   TEST      pytest tests/test_x_euv_level.py in fism2_repro_ctx (3 tests, synthetic files)
#   ANALYZE   notebooks/x_euv_level.py -> results_x29/
#   PACKLIGHT -> x29_tables.tar.gz (tables and the log; below 1 MB)
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"; OUT="$BUNDLE_DIR/results_x29"; PROC="$DST/data/processed"
[ -f "$SRC/notebooks/x_euv_level.py" ] || die "fism2_repro/notebooks/x_euv_level.py missing - unzip patch_v29.zip in $BUNDLE_DIR first"
[ -f "$SRC/notebooks/x_euv_analysis.py" ] || die "fism2_repro/notebooks/x_euv_analysis.py missing - patch_v28 must be unpacked"
[ -f "$SRC/notebooks/x_more_analysis.py" ] || die "fism2_repro/notebooks/x_more_analysis.py missing - patch_v26 must be unpacked"
[ -d "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" ] || die "fism2_repro_ctx/results/..._fwd_p17 missing - stage A of patch_v23 must have run"
mkdir -p "$OUT"; rm -f "$LOGDIR/24_run_euvlevel.done"
ONLY="${ONLY:-}"; ONLY="${ONLY//,/ }"; PARTS="${PARTS:-x6b x6l x1c}"; PARTS="${PARTS//,/ }"
exec > >(tee -a "$LOGDIR/24_run_euvlevel.log") 2>&1
log "patch_v29 start (ONLY=${ONLY:-all}, PARTS=$PARTS)"
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
failed=()
go() { local id="$1"; shift; log "=== $id: $*"; if ! run "$PY" "$@"; then failed+=("$id"); log "!!! $id failed"; fi; }
sub_failed() { failed+=($(cat "$LOGDIR/.x29_failed_$1" 2>/dev/null)); }     # failures of a subshell step

if want RECORD; then
  DEC="$SRC/docs/decisions.md"; APP="$SRC/docs/decisions_append_x29.md"
  if [ ! -f "$APP" ]; then failed+=("RECORD"); log "!!! missing $APP"
  elif grep -q 'patch_v29: X6b' "$DEC" 2>/dev/null; then log "decisions.md already holds the patch_v29 entry"
  elif [ "$DRY_RUN" = "1" ]; then log "(dry run) would append $APP to $DEC"
  else cat "$APP" >> "$DEC" && log "appended to decisions.md: docs/decisions_append_x29.md"; fi
fi

if want CODE; then
  for f in notebooks/x_euv_level.py notebooks/x_euv_analysis.py notebooks/x_extra_analysis.py notebooks/x_more_analysis.py tests/test_x_euv_level.py tests/test_x_extra.py docs/decisions_append_x29.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

if want TEST; then
  ( failed=(); cd "$DST" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST && go TEST -m pytest -q -p no:warnings tests/test_x_euv_level.py
    echo "${failed[*]:-}" > "$LOGDIR/.x29_failed_s" ); sub_failed s
fi

if want ANALYZE; then
  if [ ! -f "$PROC/x_euvobs_euvs.npz" ] && [ ! -f "$PROC/x_euvobs_eve.npz" ] && [ "$DRY_RUN" != "1" ]; then
    log "note: no reduced EUV observation in $PROC (patch_v28) - x6b and x6l will be skipped, x1c still runs"
  fi
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    # shellcheck disable=SC2086
    go ANALYZE "$SRC/notebooks/x_euv_level.py" --orig "$SRC" --ctx "$DST" --out "$OUT" --obs-dir "$PROC" --clean-dir "$PROC/x_euvobs_clean" --part $PARTS
    echo "${failed[*]:-}" > "$LOGDIR/.x29_failed_s" ); sub_failed s
fi

LIGHT=(results_x29 run_logs/24_run_euvlevel.log)
log "finished the steps. failed so far: ${failed[*]:-none}"
if want PACKLIGHT; then
  cd "$BUNDLE_DIR"; L=(); for p in "${LIGHT[@]}"; do [ -e "$p" ] && L+=("$p"); done
  run tar czhf x29_tables.tar.gz "${L[@]}" && sha256sum x29_tables.tar.gz | tee x29_tables.tar.gz.sha256 && ls -lh x29_tables.tar.gz
fi
log "patch_v29 finished. failed: ${failed[*]:-none}"
echo "failed: ${failed[*]:-none}" > "$LOGDIR/24_run_euvlevel.done"
