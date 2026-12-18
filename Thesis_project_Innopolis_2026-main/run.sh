#!/usr/bin/env bash
# Usage:
#   bash run.sh                                        # default config
#   bash run.sh configs/experiments/coqa_opt67b_sequential.yaml
#   bash run.sh configs/experiments/coqa_opt67b_batched.yaml --n-examples 100

set -euo pipefail
CONFIG="${1:-configs/experiments/coqa_opt67b_batched.yaml}"
shift || true

echo "[run.sh] config = ${CONFIG}"
python scripts/run_experiment.py --config "${CONFIG}" "$@"
