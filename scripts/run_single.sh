#!/usr/bin/env bash
# Run a single experiment. Example:
#   ./scripts/run_single.sh task=synthetic method=lora optim.lr=1e-4 optim.weight_decay=0.01 seed=0

set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
python -m src.main "$@"
