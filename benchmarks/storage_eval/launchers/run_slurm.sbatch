#!/usr/bin/env bash
#SBATCH --job-name=gdcp-storage-eval
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=gdcp-eval-%j.log
#
# Slurm template for multi-node GDCP meta-device storage evaluation.
# Customize --nodes, NPROC_PER_NODE, IFNAME, CKPT_ROOT, and model/layout vars.
set -euo pipefail

REPO_ROOT=${REPO_ROOT:-$SLURM_SUBMIT_DIR}
PYTHON=${PYTHON:-python3}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
IFNAME=${IFNAME:-eth0}
MODEL=${MODEL:-32b}
LAYOUT=${LAYOUT:-hsdp-tp-mixed}
MESH=${MESH:-2x16x2}
FORMAT=${FORMAT:-dcp}
STATE=${STATE:-adamw-master}
CKPT_ROOT=${CKPT_ROOT:?Export CKPT_ROOT on target shared filesystem}
LOCAL_OUT=${LOCAL_OUT:-/tmp/gdcp-eval-${SLURM_JOB_ID}}

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=${MASTER_PORT:-29500}

srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -lc "
  export PYTHONPATH='$REPO_ROOT'
  export GLOO_SOCKET_IFNAME='$IFNAME'
  export OMP_NUM_THREADS=1
  '$PYTHON' -m torch.distributed.run \
    --nnodes='$SLURM_NNODES' \
    --node-rank=\$SLURM_NODEID \
    --nproc-per-node='$NPROC_PER_NODE' \
    --master-addr='$MASTER_ADDR' \
    --master-port='$MASTER_PORT' \
    -m benchmarks.storage_eval.run --implementation gdcp --launcher env \
    --config '$MODEL' --layout '$LAYOUT' --mesh '$MESH' \
    --checkpoint-format '$FORMAT' --state '$STATE' \
    --checkpoint-root '$CKPT_ROOT/job-${SLURM_JOB_ID}' \
    --output '$LOCAL_OUT'
"
