#!/bin/bash
# usage: lock1_run.sh <gpu> <log> <command...>
# One-card form of lock_run.sh: poll $LOCKDIR/gpu-<gpu>.lock every 0.1 s, hold it, run the command
# with CUDA_VISIBLE_DEVICES=<gpu>, release. For the single-GPU operator checks (nv_glm53_tp8/check).
LOCKDIR=${LOCKDIR:-/tmp/gpu-locks}
mkdir -p "$LOCKDIR"
gpu=$1; log=$2; shift 2
exec {fd}>"$LOCKDIR/gpu-$gpu.lock"
until flock -n "$fd"; do sleep 0.1; done
echo "$(date -u +%FT%TZ) holding gpu-$gpu pid=$$" >> "$log"
export CUDA_VISIBLE_DEVICES=$gpu
"$@"; rc=$?
flock -u "$fd"
echo "$(date -u +%FT%TZ) released gpu-$gpu rc=$rc" >> "$log"
exit $rc
