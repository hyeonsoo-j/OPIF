#!/usr/bin/env bash
# Step 19 - extra experiments X1-X5 (patch_v24; design: fism2_repro/docs/decisions_append_x24.md). Run inside tmux. GPU only.
#   bash 19_run_extra.sh                       every step (finished models are kept on a rerun)
#   ONLY="X2 PACKLIGHT" bash 19_run_extra.sh   selected steps (ONLY=X2,PACKLIGHT is accepted too)
# No existing file, folder or module is changed: new scripts, new input files (x_*), new result folders (*_x1, *_x3s, *_x4, *_x4h).
# Steps
#   CODE      copy the new files into fism2_repro_ctx (the builder and the analysis themselves run from fism2_repro)
#   TEST      pytest tests/test_x_extra.py (7 tests; one trains a tiny model)
#   X2        no training: 0.1-0.8 nm forecasts of the existing P17 runs against the GOES XRS-B observation
#   X1        fism2_repro: configuration of Kim et al. (configs/repro_cv96.yaml: FCN, RNN, LSTM, GRU, Transformer), 5 seeds,
#             GOES XRS-B input (-> repro_cv96_full_in-goes_b_fwd_x1) and FISM2 input (-> repro_cv96_full_fwd_x1), forward flares predicted
#   X3        fism2_repro_ctx: OPIF on the harmonized events (GOES 8-15 on the GOES-R scale) -> p2_zscore_full_in-goes_convnn_fwd_x3s;
#             adoption rule on the VALIDATION flares -> results_x24/x3_decision.json
#   BUILD     merged inputs (dataset + forward flares, post-peak minutes 1..30, next-declaration windows) for X4 / X5
#   X4        fism2_repro_ctx, OPIF on the merged file: first forecast + next-declaration forecasts (-> ..._next_x4), +10 min (-> ..._d10_x4)
#   X5        +20 and +30 min (-> ..._d20_x4, ..._d30_x4)
#   V2        only if X3 adopted the scale arm (or FORCE_V2=1): BUILD / X4 / X5 again with the harmonized inputs (tag x4h)
#   CHECK     the retrained models reproduce the earlier test predictions -> run_logs/x24_repro_check.csv
#   ANALYZE   notebooks/x_extra_analysis.py -> results_x24/ (tables and decisions of X1-X5)
#   PACKLIGHT -> x24_tables.tar.gz (tables, decisions, logs; a few MB)
#   PACK      -> x24_results.tar.gz (+ the prediction arrays of the new runs; no model weights)
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"; OUT="$BUNDLE_DIR/results_x24"
[ -d "$SRC/scripts/download" ] || die "fism2_repro missing"
[ -d "$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" ] || die "fism2_repro_ctx/results/..._fwd_p17 missing - stage A of patch_v23 (18_stageA.sh) must have run"
mkdir -p "$OUT"; rm -f "$LOGDIR/19_run_extra.done"
ONLY="${ONLY:-}"; ONLY="${ONLY//,/ }"                   # ONLY=X2,PACKLIGHT works as well as ONLY="X2 PACKLIGHT"
exec > >(tee -a "$LOGDIR/19_run_extra.log") 2>&1
log "extra experiments start (ONLY=${ONLY:-all})"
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
EV_O="$(REPO="$SRC" latest_events)"                      # events file of the earlier runs in fism2_repro
EV_C="$DST/data/processed/events_latis.npz"              # F10.7-filled events file of P16
FWD="$SRC/data/processed/events_forward.npz"
ST_E="$SRC/results/full_server/peak_detector_streams.npz"; ST_F="$SRC/results/full_server_fwd/peak_detector_streams.npz"
PROC="$DST/data/processed"; SEEDS5="${SEEDS5:-0,1,2,3,4}"; CTXIN="f107_log,bg_goes_b_24h"
for f in "$EV_O" "$EV_C" "$FWD" "$ST_E" "$ST_F"; do [ -f "$f" ] || die "missing input: $f"; done
log "events: original $EV_O | ctx $EV_C | forward $FWD"
ana() { ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST && go "ANALYZE-$1" "$SRC/notebooks/x_extra_analysis.py" --orig "$SRC" --ctx "$DST" --out "$OUT" "${@:2}"; echo "${failed[*]:-}" > "$LOGDIR/.x24_failed_ana" ); failed+=($(cat "$LOGDIR/.x24_failed_ana" 2>/dev/null)); }

if want CODE; then
  for f in scripts/x_build_inputs.py notebooks/x_extra_analysis.py tests/test_x_extra.py docs/decisions_append_x24.md; do
    if [ -f "$SRC/$f" ]; then mkdir -p "$(dirname "$DST/$f")"; cmp -s "$SRC/$f" "$DST/$f" || { cp -p "$SRC/$f" "$DST/$f"; log "copied to ctx: $f"; }
    else failed+=("CODE:$f"); log "!!! missing $SRC/$f"; fi
  done
fi

if want TEST; then ( failed=(); cd "$SRC" && go TEST -m pytest -q tests/test_x_extra.py; echo "${failed[*]:-}" > "$LOGDIR/.x24_failed_t" ); failed+=($(cat "$LOGDIR/.x24_failed_t" 2>/dev/null)); fi

if want X2; then ana X2 --part x2; fi

if want X1; then
  ( failed=(); cd "$SRC" && unset FISM_CONTEXT_INPUTS FISM_GOES_POST
    P=(--exp repro_cv96 --protocol full --events "$EV_O" --workers "$WORKERS" --seeds "$SEEDS5" --models FCN,RNN,LSTM,GRU,Transformer
       --predict-forward --forward-events "$FWD" --predict-extra --tag x1)
    go_train X1-goes run.py "${P[@]}" --input goes_b
    go_train X1-fism run.py "${P[@]}"
    echo "${failed[*]:-}" > "$LOGDIR/.x24_failed_1" )
  failed+=($(cat "$LOGDIR/.x24_failed_1" 2>/dev/null))
fi

if want X3; then
  ( failed=(); cd "$DST" && export FISM_CONTEXT_INPUTS="$CTXIN" && unset FISM_GOES_POST
    go X3-harm "$SRC/scripts/x_build_inputs.py" harm --events "$EV_C" --out "$PROC/x_events_harm.npz"
    go_train X3-scale run.py --exp p2_zscore --protocol full --workers "$WORKERS" --seeds "$SEEDS5" --models GRU-z,FCN-z \
        --events "$PROC/x_events_harm.npz" --input goes_convnn --predict-forward --forward-events "$FWD" --tag x3s
    echo "${failed[*]:-}" > "$LOGDIR/.x24_failed_3" )
  failed+=($(cat "$LOGDIR/.x24_failed_3" 2>/dev/null))
  ana X3 --part x3
fi

# merged inputs and the runs on them; $1 = file suffix ("" or h), $2 = run tag (x4 or x4h), $3 = extra builder flag
merged_runs() {
  local sfx="$1" tag="$2" hflag="${3:-}"
  local EVM="$PROC/x_events_merged$sfx.npz" POST="$PROC/x_goes_post_merged$sfx.npz" NEXT="$PROC/x_goes_next_merged$sfx.npz"
  if want BUILD || [ ! -f "$EVM" ]; then
    ( failed=(); cd "$DST" && go "BUILD$sfx" "$SRC/scripts/x_build_inputs.py" merged --events "$EV_C" --forward "$FWD" --streams "$ST_E" --fwd-streams "$ST_F" \
        --out-dir "$PROC" --tag "$sfx" $hflag $( [ -z "$sfx" ] && echo --check-post "$PROC/events_goes_post.npz" --check-next "$PROC/events_goes_next.npz" )
      echo "${failed[*]:-}" > "$LOGDIR/.x24_failed_b" ); failed+=($(cat "$LOGDIR/.x24_failed_b" 2>/dev/null))
  fi
  [ -f "$EVM" ] || { log "!!! $EVM missing - the runs on the merged file are skipped"; failed+=("BUILD$sfx"); return; }
  ( failed=(); cd "$DST" && export FISM_CONTEXT_INPUTS="$CTXIN" FISM_GOES_POST="$POST"
    M=(--exp p2_zscore --protocol full --workers "$WORKERS" --seeds "$SEEDS5" --models GRU-z,FCN-z --events "$EVM" --input goes_convnn --predict-extra --tag "$tag")
    if want X4; then
      go_train "X4-first$sfx" run.py "${M[@]}" --predict-next --goes-next "$NEXT"
      go_train "X4-d10$sfx" run.py "${M[@]}" --issue-delay 10
    fi
    if want X5; then for k in 20 30; do go_train "X5-d$k$sfx" run.py "${M[@]}" --issue-delay "$k"; done; fi
    echo "${failed[*]:-}" > "$LOGDIR/.x24_failed_m" )
  failed+=($(cat "$LOGDIR/.x24_failed_m" 2>/dev/null))
}
if want BUILD || want X4 || want X5; then merged_runs "" x4; fi

ADOPT="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['adopt'])" "$OUT/x3_decision.json" 2>/dev/null || echo unknown)"
log "X3 decision: $ADOPT"
RUN_V2=0; { [ "$ADOPT" = "scale" ] || [ "${FORCE_V2:-0}" = "1" ]; } && RUN_V2=1
if want V2 && [ "$RUN_V2" = "1" ]; then
  log "=== V2: the merged runs with the harmonized inputs (tag x4h)"
  ( failed=(); ONLY="BUILD X4 X5"; merged_runs h x4h --harmonize; echo "${failed[*]:-}" > "$LOGDIR/.x24_failed_v" ); failed+=($(cat "$LOGDIR/.x24_failed_v" 2>/dev/null))
fi

if want CHECK; then
  cd "$SRC"
  go CHECK scripts/p23_repro_check.py --out "$LOGDIR/x24_repro_check.csv" \
     --pair "$DST/results/p2_zscore_full_in-goes_convnn_next_x4=$DST/results/p2_zscore_full_in-goes_convnn_fwd_p17" \
     --pair "$DST/results/p2_zscore_full_in-goes_convnn_d10_x4=$DST/results/p2_zscore_full_in-goes_convnn_d10_p7"
fi

if want ANALYZE; then
  ana ALL --part x2 x1 x3 x4 --tag x4
  [ -d "$DST/results/p2_zscore_full_in-goes_convnn_next_x4h" ] && ana V2 --part x4 --tag x4h
fi

LIGHT=(results_x24 run_logs/19_run_extra.log run_logs/x24_repro_check.csv fism2_repro_ctx/data/processed/x_merged_rows.csv
       fism2_repro_ctx/data/processed/x_merged_rowsh.csv)
FULL=(fism2_repro/results/repro_cv96_full_in-goes_b_fwd_x1 fism2_repro/results/repro_cv96_full_fwd_x1
      fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_fwd_x3s
      fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_next_x4 fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_d10_x4
      fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_d20_x4 fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_d30_x4
      fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_next_x4h fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_d10_x4h
      fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_d20_x4h fism2_repro_ctx/results/p2_zscore_full_in-goes_convnn_d30_x4h
      fism2_repro_ctx/data/processed/x_events_merged.npz fism2_repro_ctx/data/processed/x_goes_post_merged.npz
      fism2_repro_ctx/data/processed/x_goes_next_merged.npz fism2_repro_ctx/data/processed/x_events_harm.npz)
pack() {
  local name="$1"; shift; cd "$BUNDLE_DIR"; local L=()
  for p in "$@"; do [ -e "$p" ] && L+=("$p") || log "pack: not found (skipped) $p"; done
  run tar czhf "$name" --exclude='*.pt' "${L[@]}" && sha256sum "$name" | tee "$name.sha256" && ls -lh "$name"
}
log "finished the runs. failed so far: ${failed[*]:-none}"
if want PACKLIGHT; then pack x24_tables.tar.gz "${LIGHT[@]}"; fi
if want PACK; then pack x24_results.tar.gz "${LIGHT[@]}" "${FULL[@]}"; fi
echo "failed: ${failed[*]:-none}" > "$LOGDIR/19_run_extra.done"
log "extra experiments finished. failed: ${failed[*]:-none}"
