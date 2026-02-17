#!/usr/bin/env bash
# Grid sweep over lr, weight_decay, seed. Example:
#   ./scripts/run_sweep.sh task=synthetic method=lora

set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

TASK="${1:-synthetic}"
METHOD="${2:-lora}"
LR_LIST="${3:-1e-4,3e-4,1e-3}"
WD_LIST="${4:-0.0,0.01,0.1}"
SEED_LIST="${5:-0,1,2,3,4,5,6,7,8,9}"

for lr in $(echo "$LR_LIST" | tr ',' ' '); do
  for wd in $(echo "$WD_LIST" | tr ',' ' '); do
    for seed in $(echo "$SEED_LIST" | tr ',' ' '); do
      echo "Running task=$TASK method=$METHOD optim.lr=$lr optim.weight_decay=$wd seed=$seed"
      python -m src.main task="$TASK" method="$METHOD" optim.lr="$lr" optim.weight_decay="$wd" seed="$seed" || true
    done
  done
done
echo "Sweep done. Aggregate: python -m src.post.aggregate --runs_dir runs"
