#!/usr/bin/env bash
# SharedFS / multi-VM SSH launcher for GDCP meta-device checkpoint evaluation.
# Modeled on SharedFS EFSBench cluster conventions:
#   - Local disk ($ROOT) holds code/venv/logs/TMPDIR/GDTENSOR_CACHE_DIR (never on EFS)
#   - Shared filesystem under test ($CKPT_ROOT) holds ONLY checkpoint payloads
#   - Supports both same-layout save->drop_caches->load and cross-layout/world-size reshard
#
# Example (SharedFS 4-VM cluster, 1 rank/VM = 4 ranks, save FSDP -> reshard DPxTP):
#   HOSTS="10.0.0.1 10.0.0.2 10.0.0.3 10.0.0.4" \
#   MASTER_ADDR=10.0.0.1 IFNAME=eth0 \
#   ROOT=/root/gdcp PYTHON=/opt/gdcp-env/bin/python \
#   CKPT_ROOT=/mnt/shared-fs/gdcp-eval \
#   MODEL=3b FORMAT=dcp STATE=adamw-master LOCAL_RANKS=1 \
#   LAYOUT=fsdp LOAD_LAYOUT=dp-tp-mixed LOAD_MESH=2x2 \
#   ./benchmarks/storage_eval/launchers/run_shared_fs_cluster.sh
#
# Example (SharedFS 8-VM scale cluster, 8 ranks/VM = 64 ranks, 3D HSDP+TP):
#   HOSTS="node-a-01 node-a-02 node-a-03 node-a-04 node-b-01 node-b-02 node-b-03 node-b-04" \
#   MASTER_ADDR=10.0.0.1 IFNAME=eth1 \
#   ROOT=/root/gdcp PYTHON=/opt/gdcp-env/bin/python \
#   CKPT_ROOT=/mnt/shared-fs/gdcp-eval \
#   MODEL=32b FORMAT=safetensors STATE=adamw-master LOCAL_RANKS=8 \
#   LAYOUT=hsdp-tp-mixed MESH=2x16x2 \
#   ./benchmarks/storage_eval/launchers/run_shared_fs_cluster.sh
set -euo pipefail

: "${HOSTS:?Set HOSTS='node1 node2 ...'}"
: "${MASTER_ADDR:?Set MASTER_ADDR=<node0 private IP>}"
: "${ROOT:?Set ROOT=<local path to gdcp checkout on each VM>}"
: "${CKPT_ROOT:?Set CKPT_ROOT=<shared filesystem directory under test>}"

PYTHON=${PYTHON:-$ROOT/venv/bin/python}
IFNAME=${IFNAME:-eth0}
PORT=${PORT:-29500}
MODEL=${MODEL:-7b}
FORMAT=${FORMAT:-dcp}
STATE=${STATE:-adamw-master}
DTYPE=${DTYPE:-bf16}
LAYOUT=${LAYOUT:-fsdp}
MESH=${MESH:-}
LOCAL_RANKS=${LOCAL_RANKS:-1}
PATTERN=${PATTERN:-position}
SINK=${SINK:-ring}
STAGE_PROFILE=${STAGE_PROFILE:-0}
DROP_CACHES=${DROP_CACHES:-1}
KEEP_CKPT=${KEEP_CKPT:-0}
TIMEOUT=${TIMEOUT:-3600}
STORAGE_HOOK=${STORAGE_HOOK:-todo}

# Optional reshard overrides for the load phase
LOAD_HOSTS=${LOAD_HOSTS:-$HOSTS}
LOAD_LOCAL_RANKS=${LOAD_LOCAL_RANKS:-$LOCAL_RANKS}
LOAD_LAYOUT=${LOAD_LAYOUT:-$LAYOUT}
LOAD_MESH=${LOAD_MESH:-$MESH}
LOAD_PHASES=${LOAD_PHASES:-load}

RUN_ID=${RUN_ID:-gdcp-$MODEL-$FORMAT-$LAYOUT-$(date +%Y%m%dT%H%M%S)}
CKPT="$CKPT_ROOT/$RUN_ID"
OUT=${OUT:-results/$RUN_ID}
mkdir -p "$OUT"

run_phase() {
  local phase_name=$1
  local hosts_str=$2
  local local_ranks=$3
  local layout=$4
  local mesh=$5
  local phases_arg=$6
  local port=$7
  local keep_flag=$8

  read -r -a VMS <<<"$hosts_str"
  local nnodes=${#VMS[@]}
  local world=$(( nnodes * local_ranks ))
  local pids=() failed=0 i=0
  local extra_flags=""
  [ -n "$mesh" ] && extra_flags="$extra_flags --mesh $mesh"
  [ "$STAGE_PROFILE" = "1" ] && extra_flags="$extra_flags --stage-profile"
  [ "$keep_flag" = "1" ] && extra_flags="$extra_flags --keep"

  echo "[$phase_name] hosts=$nnodes local_ranks=$local_ranks world=$world layout=$layout mesh=${mesh:-auto} format=$FORMAT model=$MODEL"
  for h in "${VMS[@]}"; do
    ssh "$h" "mkdir -p '$ROOT/tmp' '$ROOT/cache/gdtensor' '$ROOT/runs/$RUN_ID' && cd '$ROOT' && env \
      PYTHONPATH='$ROOT' \
      GLOO_SOCKET_IFNAME='$IFNAME' \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      GDTENSOR_CACHE_DIR='$ROOT/cache/gdtensor' TMPDIR='$ROOT/tmp' PYTHONDONTWRITEBYTECODE=1 \
      '$PYTHON' -m benchmarks.storage_eval.run --implementation gdcp \
        --config '$MODEL' --output '$ROOT/runs/$RUN_ID/$phase_name' --checkpoint-root '$CKPT' \
        --launcher spawn --nnodes '$nnodes' --node-rank '$i' --nproc-per-node '$local_ranks' \
        --master-addr '$MASTER_ADDR' --master-port '$port' \
        --layout '$layout' --dtype '$DTYPE' --state '$STATE' \
        --checkpoint-format '$FORMAT' --pattern '$PATTERN' --sink '$SINK' \
        --phases '$phases_arg' --dist-timeout '$TIMEOUT' \
        --storage-hook '$STORAGE_HOOK' $extra_flags" \
      >"$OUT/$phase_name-node$i.log" 2>&1 &
    pids+=($!)
    i=$(( i + 1 ))
  done
  for p in "${pids[@]}"; do wait "$p" || failed=1; done
  if [ "$failed" = "1" ]; then
    echo "[$phase_name] FAILED; inspect $OUT/$phase_name-node*.log" >&2
    return 1
  fi
  scp -q "${VMS[0]}:$ROOT/runs/$RUN_ID/$phase_name/report.json" "$OUT/$phase_name-report.json" || true
  echo "[$phase_name] DONE -> $OUT/$phase_name-report.json"
}

cleanup() {
  if [ "$KEEP_CKPT" != "1" ]; then
    read -r -a VMS <<<"$HOSTS"
    ssh "${VMS[0]}" "rm -rf -- '$CKPT'" || true
  fi
}
trap cleanup EXIT

run_phase "save" "$HOSTS" "$LOCAL_RANKS" "$LAYOUT" "$MESH" "save" "$PORT" "1"

if [ "$DROP_CACHES" = "1" ]; then
  read -r -a ALL_VMS <<<"$HOSTS $LOAD_HOSTS"
  for h in $(printf '%s\n' "${ALL_VMS[@]}" | sort -u); do
    ssh "$h" "sync; echo 3 > /proc/sys/vm/drop_caches"
  done
fi

run_phase "load" "$LOAD_HOSTS" "$LOAD_LOCAL_RANKS" "$LOAD_LAYOUT" "$LOAD_MESH" "$LOAD_PHASES" "$(( PORT + 1 ))" "1"
echo "Completed $RUN_ID. Reports stored under $OUT"
