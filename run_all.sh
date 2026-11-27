#!/usr/bin/env bash
# Runs all 10 experiments (5 methods x pretrained/scratch) on 2 GPUs in parallel.
#   GPU 0 : pretrained ResNet-34 U-Net   (baseline, woa, hho, random, grid)
#   GPU 1 : from-scratch ResNet-34 U-Net (same order)
# Each GPU runs its 5 jobs one after another. Survives logout (nohup).
#
# usage:  bash run_all.sh /path/to/Kvasir-SEG            (start)
#         tail -f logs/runs_gpu0.log logs/runs_gpu1.log (watch)
# second experiment set in its own folder, e.g. log-scale search space:
#   OUT=runs_logspace METHODS="woa hho random grid" bash run_all.sh DATA --no-amp --space paper
#         bash stop_all.sh                              (stop)
set -euo pipefail
DATA="${1:?usage: bash run_all.sh /path/to/Kvasir-SEG [extra args for polyp_hpo.py]}"; shift || true
EXTRA="$*"
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
OUT="${OUT:-runs}"; mkdir -p logs "$OUT"

# download/cache the ImageNet ResNet-34 weights once, before the two GPU jobs start
[ "${SKIP_WEIGHT_CHECK:-0}" = 1 ] || $PY - <<'PYEOF' || { echo "Could not load ImageNet weights (no internet?). See README."; exit 1; }
import segmentation_models_pytorch as smp
smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=1)
print("ImageNet ResNet-34 weights OK")
PYEOF
METHODS="${METHODS:-baseline woa hho random grid}"

queue () {   # $1 = gpu, $2 = pretrained flag
  for m in $METHODS; do
    tag="${m}_$([ "$2" = 1 ] && echo pre || echo scratch)"
    if ls "$OUT"/${tag}_*/result.json >/dev/null 2>&1; then echo "skip $tag (done)"; continue; fi
    echo "=== $(date '+%F %T')  GPU$1  start $tag"
    $PY -u polyp_hpo.py --method "$m" --pretrained "$2" --gpu "$1" \
        --data-root "$DATA" --out "$OUT" $EXTRA > "logs/${OUT}_${tag}.log" 2>&1 \
      && echo "=== $(date '+%F %T')  GPU$1  done  $tag" \
      || echo "=== $(date '+%F %T')  GPU$1  FAILED $tag (see logs/${OUT}_${tag}.log)"
  done
  echo "=== $(date '+%F %T')  GPU$1 queue finished"
}

export -f queue; export METHODS OUT DATA EXTRA PY
nohup bash -c "queue 0 1" > logs/${OUT}_gpu0.log 2>&1 & echo $! >  logs/pids
nohup bash -c "queue 1 0" > logs/${OUT}_gpu1.log 2>&1 & echo $! >> logs/pids
echo "Started. PIDs: $(tr '\n' ' ' < logs/pids)"
echo "Watch:  tail -f $(pwd)/logs/${OUT}_gpu0.log $(pwd)/logs/${OUT}_gpu1.log"
echo "Per-job detail: $(pwd)/logs/${OUT}_<method>_<pre|scratch>.log"
echo "Summary when done:  $PY summarize.py $OUT"
