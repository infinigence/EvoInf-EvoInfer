#!/bin/bash
# usage: lock4_run.sh <log> <command...>
# Every 5 s try to take the four $LOCKDIR/gpu-N.lock flocks of one half of the node (GPUS=0,1,2,3 first, then
# 4,5,6,7; or GPUS=a,b,c,d alone); when all four are held run the command with CUDA_VISIBLE_DEVICES set to them, then
# release them. Partial acquisitions are released before sleeping. The locks are shared with other users' jobs.
LOCKDIR=${LOCKDIR:-/tmp/gpu-locks}
mkdir -p "$LOCKDIR"
log=$1; shift
sets=("${GPUS:-0,1,2,3}")
[ -z "${GPUS:-}" ] && sets+=("4,5,6,7")
while true; do
  for set in "${sets[@]}"; do
    held=(); ok=1
    for i in ${set//,/ }; do
      exec {fd}>"$LOCKDIR/gpu-$i.lock"
      if flock -n "$fd"; then held+=("$fd"); else eval "exec $fd>&-"; ok=0; break; fi
    done
    if [ "$ok" = 1 ]; then
      echo "$(date -u +%FT%TZ) locks $set acquired pid=$$" >> "$log"
      export CUDA_VISIBLE_DEVICES=$set
      "$@"; rc=$?
      for fd in "${held[@]}"; do flock -u "$fd"; eval "exec $fd>&-"; done
      echo "$(date -u +%FT%TZ) locks $set released rc=$rc" >> "$log"
      exit $rc
    fi
    for fd in "${held[@]}"; do flock -u "$fd"; eval "exec $fd>&-"; done
  done
  sleep 5
done
