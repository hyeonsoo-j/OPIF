#!/usr/bin/env bash
# Step 23 - patch_v28: X6 (= P20) the EUV bands against observations, and a reading of the FISM2 publication delay.
# Design: fism2_repro/docs/decisions.md 2026-11-30 (P20) and docs/decisions_append_x28.md. Run inside tmux.
#   bash 23_run_euv.sh                            every step (downloads are cached; a rerun continues where it stopped)
#   ONLY="ANALYZE PACKLIGHT" bash 23_run_euv.sh   selected steps (ONLY=ANALYZE,PACKLIGHT is accepted too)
#   EVE_GROUPS=test bash 23_run_euv.sh            SDO/EVE for the rebuilt test flares only (default: test,val)
# No GPU, no training. Needs the internet (lasp.colorado.edu, data.ngdc.noaa.gov). No existing file is changed.
# Steps
#   RECORD    appends docs/decisions_append_x28.md to fism2_repro/docs/decisions.md once (before any download)
#   CODE      copies the new files into fism2_repro_ctx
#   TEST      pytest tests/test_x_euv.py in fism2_repro_ctx (4 tests, synthetic files, no network)
#   LATENCY   scripts/x_fism2_latency.py: newest FISM2 daily / flare file on the LASP server -> results_x28/fism2_latency_log.csv
#   FLARES    scripts/x_fetch_euv.py flares -> data/processed/x_euv_flares.csv
#   EVE       SDO/EVE Level 2 spectra (about 20 MB per hour and flare-hour; reduced to one-minute band values, raw files not kept)
#   EUVS      GOES-R EUVS Level 2 one-minute He II 30.4 nm irradiance (one file per day)
#   ANALYZE   notebooks/x_euv_analysis.py -> results_x28/
#   PACKLIGHT -> x28_tables.tar.gz (tables, logs, the reduced observations; a few MB)
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"; OUT="$BUNDLE_DIR/results_x28"; PROC="$DST/data/processed"; CACHE="$DST/data/download_euv"
[ -d "$SRC/scripts/download" ] || die "fism2_repro missing"
[ -f "$SRC/scripts/x_fetch_euv.py" ] || die "fism2_repro/scripts/x_fetch_euv.py missing - unzip patch_v28.zip in $BUNDLE_DIR first"
[ -f "$SRC/notebooks/x_extra_analysis.py" ] || die "fism2_repro/notebooks/x_extra_analysis.py missing - patch_v25 must be unpacked"
[ -d "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" ] || die "fism2_repro_ctx/results/..._fwd_p17 missing - stage A of patch_v23 must have run"
mkdir -p "$OUT" "$CACHE"; rm -f "$LOGDIR/23_run_euv.done"
ONLY="${ONLY:-}"; ONLY="${ONLY//,/ }"
exec > >(tee -a "$LOGDIR/23_run_euv.log") 2>&1
log "patch_v28 start (ONLY=${ONLY:-all})"
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
failed=()
go() { local id="$1"; shift; log "=== $id: $*"; if ! run "$PY" "$@"; then failed+=("$id"); log "!!! $id failed"; fi; }
sub_failed() { failed+=($(cat "$LOGDIR/.x28_failed_$1" 2>/dev/null)); }     # failures of a subshell step
EVE_GROUPS="${EVE_GROUPS:-test,val}"; EUVS_GROUPS="${EUVS_GROUPS:-test,val,fwd}"; FL="$PROC/x_euv_flares.csv"

if want RECORD; then
  DEC="$SRC/docs/decisions.md"; APP="$SRC/docs/decisions_append_x28.md"
  if [ ! -f "$APP" ]; then failed+=("RECORD"); log "!!! missing $APP"
  elif grep -q 'patch_v28: X6' "$DEC" 2>/dev/null; then log "decisions.md already holds the patch_v28 entry"
  elif [ "$DRY_RUN" = "1" ]; then log "(dry run) would append $APP to $DEC"
  else cat "$APP" >> "$DEC" && log "appended to decisions.md: docs/decisions_append_x28.md"; fi
fi

if want CODE; then
  for f in scripts/x_fetch_euv.py scripts/x_fism2_latency.py notebooks/x_euv_analysis.py notebooks/x_extra_analysis.py tests/test_x_euv.py tests/test_x_extra.py docs/decisions_append_x28.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

step() {   # step <ID> <args of python, run in fism2_repro_ctx>
  local id="$1"; shift
  ( failed=(); cd "$DST" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST && go "$id" "$@"; echo "${failed[*]:-}" > "$LOGDIR/.x28_failed_s" ); sub_failed s
}
if want TEST; then step TEST -m pytest -q -p no:warnings tests/test_x_euv.py; fi
if want LATENCY; then step LATENCY scripts/x_fism2_latency.py --out "$OUT/fism2_latency_log.csv"; fi
if want FLARES; then step FLARES scripts/x_fetch_euv.py flares --orig "$SRC" --ctx "$DST" --out "$FL"; fi
if want EVE; then
  if [ -f "$FL" ] || [ "$DRY_RUN" = "1" ]; then step EVE scripts/x_fetch_euv.py eve --flares "$FL" --cache "$CACHE" --out "$PROC/x_euvobs_eve.npz" --groups "$EVE_GROUPS"
  else failed+=("EVE"); log "!!! EVE: $FL missing (step FLARES)"; fi
fi
if want EUVS; then
  if [ -f "$FL" ] || [ "$DRY_RUN" = "1" ]; then step EUVS scripts/x_fetch_euv.py euvs --flares "$FL" --cache "$CACHE" --out "$PROC/x_euvobs_euvs.npz" --groups "$EUVS_GROUPS"
  else failed+=("EUVS"); log "!!! EUVS: $FL missing (step FLARES)"; fi
fi
if want ANALYZE; then
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    go ANALYZE "$SRC/notebooks/x_euv_analysis.py" --orig "$SRC" --ctx "$DST" --out "$OUT" --obs-dir "$PROC"
    echo "${failed[*]:-}" > "$LOGDIR/.x28_failed_s" ); sub_failed s
fi

LIGHT=(results_x28 run_logs/23_run_euv.log fism2_repro_ctx/data/processed/x_euv_flares.csv fism2_repro_ctx/data/processed/x_euvobs_eve.npz
       fism2_repro_ctx/data/processed/x_euvobs_euvs.npz fism2_repro_ctx/data/download_euv/errors.csv)
log "finished the steps. failed so far: ${failed[*]:-none}"
if want PACKLIGHT; then
  cd "$BUNDLE_DIR"; L=(); for p in "${LIGHT[@]}"; do [ -e "$p" ] && L+=("$p"); done
  run tar czhf x28_tables.tar.gz "${L[@]}" && sha256sum x28_tables.tar.gz | tee x28_tables.tar.gz.sha256 && ls -lh x28_tables.tar.gz
fi
log "patch_v28 finished. failed: ${failed[*]:-none}"
echo "failed: ${failed[*]:-none}" > "$LOGDIR/23_run_euv.done"
