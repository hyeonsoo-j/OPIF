#!/usr/bin/env bash
# Step 16 - P14, context inputs available at issue time (design: docs/decisions.md, 2026-11-29). GPU; 20 trainings
# (GRU-z, FCN-z x 5 seeds, operational GOES + FCN converter input and benchmark FISM2 input), usually 10-30 min.
#   bash 16_run_p14.sh          (inside tmux; needs results/p2_zscore_full_in-goes_convnn_p2nn, p2_zscore_full_gpu5 and
#                                 p2_zscore_full_in-goes_convnn_p8 from steps 5-10)
# 1. scripts/add_f107_lisird.py: daily F10.7 for the flares of 2003-2004 from the shipped LISIRD table -> data/processed/p14_events_f107.npz
#    (a new file; events_latis.npz is not changed)
# 2. run.py --exp p14_context: the z-score models with log10 F10.7 and log10 24-h XRS-B background as static inputs
# 3. notebooks/p14_analysis.py: pre-specified family (Holm, 2) and the reported comparisons -> results/full_server/paper1_p14_context.csv
set -uo pipefail
source "$(dirname "$0")/env.sh"
need_repo
exec > >(tee -a "$LOGDIR/16_p14.log") 2>&1
cd "$REPO"
EVENTS="${EVENTS:-$(latest_events)}"
[ -n "$EVENTS" ] && [ -f "$EVENTS" ] || [ "$DRY_RUN" = "1" ] || die "no data/processed/events_latis*.npz"
NE="data/processed/p14_events_f107.npz"
for need in p2_zscore_full_in-goes_convnn_p2nn p2_zscore_full_gpu5 p2_zscore_full_in-goes_convnn_p8; do
  ls results/$need/oofL_GRU-z_s4.npy >/dev/null 2>&1 || ls results/$need/oofN_GRU-z_s4.npy >/dev/null 2>&1 || [ "$DRY_RUN" = "1" ] \
    || die "results/$need missing (steps 5-10)"
done
"$PY" -c 'import torch; print("torch", torch.__version__, "cuda:", torch.cuda.is_available(), "visible devices:", torch.cuda.device_count())'
log "dataset: $EVENTS -> $NE   workers: $WORKERS   device: $FISM_DEVICE"
run "$PY" scripts/add_f107_lisird.py --events "$EVENTS" --lisird data/extras/f107_lisird_2002-12_2004-12.csv --out "$NE" || die "F10.7 fill failed"
run "$PY" -m pytest -q tests/test_p14_context.py || die "tests failed"
train() {
  if ! run "$PY" "$@"; then
    log "!!! training failed - once more with FISM_MP_CONTEXT=spawn (finished models are kept)"
    env FISM_MP_CONTEXT=spawn "$PY" "$@" || die "training failed: $*"
  fi
}
train run.py --exp p14_context --protocol full --events "$NE" --workers "$WORKERS" --seeds 0,1,2,3,4 --input goes_convnn --predict-extra --tag p14
train run.py --exp p14_context --protocol full --events "$NE" --workers "$WORKERS" --seeds 0,1,2,3,4 --tag p14
run "$PY" notebooks/p14_analysis.py --results results --events "$NE" || die "analysis failed"
log "finished. results: results/p14_context_full_in-goes_convnn_p14/, results/p14_context_full_p14/, results/full_server/paper1_p14_context.csv"
