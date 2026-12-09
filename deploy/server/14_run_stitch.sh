#!/usr/bin/env bash
# Step 14 - P13, stitched re-issue on consecutive flares (design: docs/decisions.md, 2026-11-27 "stitched re-issue").
# GPU; 10 trainings (GRU-z, FCN-z x 5 seeds), the same models as P8 (GOES through the FCN converter, issued at the peak).
#   bash 14_run_stitch.sh          (inside tmux, after steps 1-10; needs results/full_server/peak_detector_streams.npz,
#                                    results/p2_zscore_full_p8 and results/p2_zscore_full_in-goes_convnn_p8)
# 1. scripts/build_goes_next.py: for every flare, the first maximum the armed detector declares later in the same GOES
#    stream (t_max more than 5 min after the flare's own peak) and the 60-min XRS-A/B window ending at that maximum
#    -> data/processed/events_goes_next.npz
# 2. run.py --predict-next: the P8 models also forecast from those windows (oofX_*.npy, next_rows.csv)
# 3. notebooks/stitch_analysis.py: own forecast until the next declaration, then the new forecast;
#    pre-specified family (Holm), strata, absorption -> results/full_server/paper1_p13_stitch*.csv
set -uo pipefail
source "$(dirname "$0")/env.sh"
need_repo
exec > >(tee -a "$LOGDIR/14_stitch.log") 2>&1
cd "$REPO"
EVENTS="${EVENTS:-$(latest_events)}"
[ -n "$EVENTS" ] && [ -f "$EVENTS" ] || [ "$DRY_RUN" = "1" ] || die "no data/processed/events_latis*.npz"
ST="results/full_server/peak_detector_streams.npz"; NX="data/processed/events_goes_next.npz"
[ -f "$ST" ] || [ "$DRY_RUN" = "1" ] || die "$ST missing (step 10, P4c)"
for need in p2_zscore_full_p8 p2_zscore_full_in-goes_convnn_p8; do
  ls results/$need/oofN_GRU-z_s0.npy >/dev/null 2>&1 || [ "$DRY_RUN" = "1" ] || die "results/$need missing (step 10, P8)"
done
"$PY" -c 'import torch; print("torch", torch.__version__, "cuda:", torch.cuda.is_available(), "visible devices:", torch.cuda.device_count())'
log "dataset: $EVENTS   workers: $WORKERS   device: $FISM_DEVICE"
run "$PY" scripts/build_goes_next.py --events "$EVENTS" --streams "$ST" --out "$NX" || die "build_goes_next failed"
run "$PY" -m pytest -q tests/test_goes_next.py || die "tests failed"
ARGS=(run.py --exp p2_zscore --protocol full --events "$EVENTS" --workers "$WORKERS" --seeds 0,1,2,3,4 --models GRU-z,FCN-z
      --input goes_convnn --predict-extra --predict-next --goes-next "$NX" --tag p13)
if ! run "$PY" "${ARGS[@]}"; then
  log "!!! training failed - once more with FISM_MP_CONTEXT=spawn (finished models are kept)"
  env FISM_MP_CONTEXT=spawn "$PY" "${ARGS[@]}" || die "training failed"
fi
run "$PY" notebooks/stitch_analysis.py --results results --events "$EVENTS" || die "analysis failed"
log "finished. results: results/p2_zscore_full_in-goes_convnn_next_p13/, results/full_server/paper1_p13_stitch.csv, _events.csv"
