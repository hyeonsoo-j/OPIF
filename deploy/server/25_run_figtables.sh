#!/usr/bin/env bash
# Step 25 - patch_v30: export compact per-flare and per-minute CSV tables for manuscript figures (main_v25 / si_v25).
# Design: fism2_repro/docs/decisions_append_x30.md (appended to docs/decisions.md by step RECORD, before ANALYZE).
# No GPU, no training, no download: reads forecasts already on disk (~5-10 s). Sealed flares (>= 2026-11-01) excluded.
#   bash 25_run_figtables.sh
#   ONLY="ANALYZE PACKLIGHT" bash 25_run_figtables.sh
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"; OUT="$BUNDLE_DIR/results_x30"
[ -f "$SRC/notebooks/x_fig_tables.py" ] || die "fism2_repro/notebooks/x_fig_tables.py missing - unzip patch_v30.zip in $BUNDLE_DIR first"
[ -f "$SRC/notebooks/x_gain_analysis.py" ] || die "fism2_repro/notebooks/x_gain_analysis.py missing - patch_v27 must be unpacked"
[ -d "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" ] || die "fism2_repro_ctx/results/..._fwd_p17 missing - stage A of patch_v23 must have run"
mkdir -p "$OUT"; rm -f "$LOGDIR/25_run_figtables.done"
ONLY="${ONLY:-}"; ONLY="${ONLY//,/ }"; PARTS="${PARTS:-flares obs cal}"; PARTS="${PARTS//,/ }"
exec > >(tee -a "$LOGDIR/25_run_figtables.log") 2>&1
log "patch_v30 start (ONLY=${ONLY:-all}, PARTS=$PARTS)"
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
failed=()
go() { local id="$1"; shift; log "=== $id: $*"; if ! run "$PY" "$@"; then failed+=("$id"); log "!!! $id failed"; fi; }
sub_failed() { failed+=($(cat "$LOGDIR/.x30_failed_$1" 2>/dev/null)); }

if want RECORD; then
  DEC="$SRC/docs/decisions.md"; APP="$SRC/docs/decisions_append_x30.md"
  if [ ! -f "$APP" ]; then failed+=("RECORD"); log "!!! missing $APP"
  elif grep -q 'patch_v30 (figure tables)' "$DEC" 2>/dev/null; then log "decisions.md already holds the patch_v30 entry"
  elif [ "$DRY_RUN" = "1" ]; then log "(dry run) would append $APP to $DEC"
  else cat "$APP" >> "$DEC" && log "appended to decisions.md: docs/decisions_append_x30.md"; fi
fi

if want CODE; then
  for f in notebooks/x_fig_tables.py tests/test_x_fig_tables.py docs/decisions_append_x30.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

if want TEST; then
  ( failed=(); cd "$DST" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST && go TEST -m pytest -q -p no:warnings tests/test_x_fig_tables.py
    echo "${failed[*]:-}" > "$LOGDIR/.x30_failed_s" ); sub_failed s
fi

if want ANALYZE; then
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    # shellcheck disable=SC2086
    go ANALYZE "$SRC/notebooks/x_fig_tables.py" --orig "$SRC" --ctx "$DST" --out "$OUT" --part $PARTS
    echo "${failed[*]:-}" > "$LOGDIR/.x30_failed_s" ); sub_failed s
fi

LIGHT=(results_x30 run_logs/25_run_figtables.log)
log "finished the steps. failed so far: ${failed[*]:-none}"
if want PACKLIGHT; then
  cd "$BUNDLE_DIR"; L=(); for p in "${LIGHT[@]}"; do [ -e "$p" ] && L+=("$p"); done
  run tar czhf x30_tables.tar.gz "${L[@]}" && sha256sum x30_tables.tar.gz | tee x30_tables.tar.gz.sha256 && ls -lh x30_tables.tar.gz
fi
log "patch_v30 finished. failed: ${failed[*]:-none}"
echo "failed: ${failed[*]:-none}" > "$LOGDIR/25_run_figtables.done"
