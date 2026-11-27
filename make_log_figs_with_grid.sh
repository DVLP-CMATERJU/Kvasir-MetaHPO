#!/usr/bin/env bash
# Rebuild the log-space convergence, confusion-matrix and Grad-CAM figures
# with grid search included.
# Grid search does not depend on the search space, so its
# existing run is reused as they are; nothing is retrained.
#
# usage: bash make_log_figs_with_grid.sh <LINEAR_RUNS_DIR> <LOG_RUNS_DIR> <KVASIR_DIR> [GPU]
#   LINEAR_RUNS_DIR : runs folder of the first (linear-space) study, has grid_pre_holdout/
#   LOG_RUNS_DIR    : runs folder of the log-space study (random/hho/woa_*_holdout)
#   KVASIR_DIR      : Kvasir-SEG folder (same one used for training)
set -euo pipefail
LIN=$(realpath "$1"); LOG=$(realpath "$2"); DATA=$(realpath "$3"); GPU=${4:-0}
HERE=$(cd "$(dirname "$0")" && pwd)
POLYP=${POLYP_DIR:-$HERE}          # folder with make_figures.py and polyp_hpo.py
TMP=$HERE/combined_runs; OUT=$HERE/figures_log_with_grid
rm -rf "$TMP"; mkdir -p "$TMP" "$OUT"
for d in "$LOG"/*_holdout; do ln -s "$d" "$TMP/$(basename "$d")"; done
for m in grid; do
  for e in pre scratch; do
    [ -d "$LIN/${m}_${e}_holdout" ] && ln -sfn "$LIN/${m}_${e}_holdout" "$TMP/${m}_${e}_holdout"
  done
done
echo "runs used:"; ls "$TMP"
python "$POLYP/make_figures.py" --runs "$TMP" --out "$OUT" --data-root "$DATA" --gpu "$GPU"
echo; echo "Send me these files from $OUT:"
ls "$OUT"/convergence_pre.* "$OUT"/confusion_pre.* "$OUT"/qualitative_pre.* 2>/dev/null
