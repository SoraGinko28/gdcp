#!/usr/bin/env bash
# Multi-node torchrun (env://) launcher for GDCP meta-device benchmark.
# Run on every node with distinct NODE_RANK (0 .. NNODES-1).
#
# Example (2 nodes x 8 ranks/node = 16 ranks, 3D HSDP+TP):
#   NNODES=2 NODE_RANK=0 NPROC_PER_NODE=8 MASTER_ADDR=192.168.0.123 IFNAME=eth0 \
#   GDCP_DIR=/root/gdcp CKPT_ROOT=/mnt/nas/gdcp-run OUTPUT=/root/runs/run1 \
#   MODEL=32b LAYOUT=hsdp-tp-mixed MESH=2x4x2 FORMAT=dcp STATE=adamw-master \
#   ./benchmarks/storage_eval/launchers/run_torchrun_multinode.sh
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
PYTHON=${PYTHON:-python3}

NNODES=${NNODES:?Set NNODES}
NODE_RANK=${NODE_RANK:?Set NODE_RANK (0..NNODES-1)}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_ADDR=${MASTER_ADDR:?Set MASTER_ADDR}
MASTER_PORT=${MASTER_PORT:-29500}
IFNAME=${IFNAME:-eth0}
MODEL=${MODEL:-8b}
LAYOUT=${LAYOUT:-fsdp}
MESH=${MESH:-}
FORMAT=${FORMAT:-dcp}
STATE=${STATE:-adamw-master}
PHASES=${PHASES:-save,cold-load,warm-load}
CKPT_ROOT=${CKPT_ROOT:?Set CKPT_ROOT}
OUTPUT=${OUTPUT:?Set OUTPUT (local disk path)}
STORAGE_HOOK=${STORAGE_HOOK:-todo}

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export GLOO_SOCKET_IFNAME="$IFNAME"
export OMP_NUM_THREADS=1

MESH_ARGS=()
if [ -n "$MESH" ]; then
  MESH_ARGS=(--mesh "$MESH")
fi

exec "$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" \
  --node-rank="$NODE_RANK" \
  --nproc-per-node="$NPROC_PER_NODE" \
  --master-addr="$MASTER_ADDR" \
  --master-port="$MASTER_PORT" \
  -m benchmarks.storage_eval.run --implementation gdcp --launcher env \
  --config "$MODEL" \
  --layout "$LAYOUT" \
  "${MESH_ARGS[@]}" \
  --checkpoint-format "$FORMAT" \
  --state "$STATE" \
  --phases "$PHASES" \
  --checkpoint-root "$CKPT_ROOT" \
  --output "$OUTPUT" \
  --storage-hook "$STORAGE_HOOK" \
  "$@"
