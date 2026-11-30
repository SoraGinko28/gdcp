#!/usr/bin/env bash
# Single-node simulated multi-rank GDCP evaluation (e.g., high-RAM GPU/CPU host).
#
# Example:
#   CKPT_ROOT=/mnt/test-fs/gdcp-eval \
#   SUITE=parallel-scale RANKS=8 MODELS="8b" \
#   ./benchmarks/storage_eval/launchers/run_single_node.sh
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
PYTHON=${PYTHON:-python3}
SUITE=${SUITE:-smoke}
RANKS=${RANKS:-4}
CKPT_ROOT=${CKPT_ROOT:?Set CKPT_ROOT=/path/on/filesystem/under/test}
OUTPUT=${OUTPUT:-$REPO_ROOT/runs/$SUITE-$(date +%Y%m%dT%H%M%S)}
EXTRA_ARGS=${EXTRA_ARGS:-}

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1

# shellcheck disable=SC2086
exec "$PYTHON" -m benchmarks.storage_eval.run_eval \
  --suite "$SUITE" \
  --ranks "$RANKS" \
  --checkpoint-root "$CKPT_ROOT" \
  --output "$OUTPUT" \
  $EXTRA_ARGS "$@"
