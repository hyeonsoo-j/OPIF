#!/usr/bin/env bash
# Step 17 - P16: the paper's model results again, with the context inputs of P14 (design: docs/decisions.md, 2026-11-29 "P16").
# GPU; about 320 trainings, usually 1-2 h, then the analyses. Run inside tmux. Nothing in fism2_repro/ is changed.
#   bash 17_run_ctx.sh
# 1. fism2_repro_ctx/ = the same code (copied), data/processed copied with events_latis.npz = the F10.7-filled events file of P14,
#    data/download linked, results/full_server copied, and every results folder that is NOT retrained linked read-only
#    (detector, exclusion and reproduction experiments).
# 2. FISM_CONTEXT_INPUTS=f107_log,bg_goes_b_24h: run.py adds both static inputs to every neural model.
# 3. Training steps with the paper's own scripts and folder names: 8 (G1 GRU-pn, G4 benchmark input), 10 (P1, P2a, P2b, P3, P7, P8,
#    P9, P11, and the analyses P5 conformal, P6 tables), 12 (control 1), 14 (P13); then the remaining analyses.
set -uo pipefail
BUNDLE_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="$BUNDLE_DIR/fism2_repro"; DST="$BUNDLE_DIR/fism2_repro_ctx"
[ -f "$SRC/data/processed/p14_events_f107.npz" ] || { echo "ERROR: run 16_run_p14.sh first (p14_events_f107.npz missing)"; exit 1; }
mkdir -p "$BUNDLE_DIR/run_logs"; exec > >(tee -a "$BUNDLE_DIR/run_logs/17_ctx.log") 2>&1
echo "[$(date '+%F %T')] P16 start"
RERUN='^(p2_zscore_full_gpu5|p3_ensemble_full_gpu|p2_zscore_full_in-goes_b_p1|p2_zscore_full_in-goes_conv_p2|p2_zscore_full_in-goes_convnn_p2nn|paper1_delay_full|p2_zscore_full_splitgoes_c1|.*_p7|.*_p8|.*_p9|.*_p11|.*_p13|p14_.*|full_server)$'
if [ ! -d "$DST" ]; then
  mkdir -p "$DST/data/processed" "$DST/results" "$DST/logs"
  (cd "$SRC" && tar cf - --exclude=./data --exclude=./results --exclude=./logs .) | (cd "$DST" && tar xf -)
  for e in "$SRC"/data/*; do [ "$(basename "$e")" = processed ] || ln -s "$e" "$DST/data/$(basename "$e")"; done
  for f in "$SRC"/data/processed/*; do b=$(basename "$f"); [ "$b" = events_latis.npz ] || [ "$b" = p14_events_f107.npz ] || cp -a "$f" "$DST/data/processed/$b"; done
  cp "$SRC/data/processed/p14_events_f107.npz" "$DST/data/processed/events_latis.npz"
  cp -a "$SRC/results/full_server" "$DST/results/full_server"
  for d in "$SRC"/results/*; do b=$(basename "$d"); [[ "$b" =~ $RERUN ]] || ln -s "$d" "$DST/results/$b"; done
  echo "copy made: $DST"; ls -l "$DST/results" | awk '{print $9, $10, $11}' | head -60
else
  echo "using the existing $DST (finished models are kept)"
fi
export REPO="$DST" FISM_CONTEXT_INPUTS="f107_log,bg_goes_b_24h" EVENTS="$DST/data/processed/events_latis.npz" LIGHT=1
ONLY="G1 G4" bash "$BUNDLE_DIR/8_run_gpu_followups.sh"
ONLY="P1 P2 P3 P5 P6 P7 P8 P9 P11" bash "$BUNDLE_DIR/10_run_paper1.sh"
bash "$BUNDLE_DIR/12_run_control1.sh"
bash "$BUNDLE_DIR/14_run_stitch.sh"
source "$BUNDLE_DIR/env.sh"; cd "$DST"
for nb in "analyze_p7_p8.py --results results" "analyze_p9.py --results results" "analyze_p11.py --results results" \
          "analyze_rise_xclass.py --results results" "detector_analysis.py --results results" "drap_vs_kim.py --results results" \
          "replicate_tests.py --results results" "stitch_posthoc.py --results results"; do
  log "=== notebooks/$nb"; "$PY" notebooks/$nb || log "!!! $nb failed"
done
grep -h "context inputs" "$BUNDLE_DIR"/run_logs/*.log | sort | uniq -c | head -5
log "P16 finished. results: $DST/results"
