#!/bin/bash
# usage: lock_run.sh <log> <command...>
# Every 5 s try to take all eight $LOCKDIR/gpu-N.lock flocks; when all are held run the command
# with CUDA_VISIBLE_DEVICES=0..7, then release them. Partial acquisitions are released before sleeping.
LOCKDIR=${LOCKDIR:-/tmp/gpu-locks}
mkdir -p "$LOCKDIR"
log=$1; shift
while true; do
  held=(); ok=1
  for i in 0 1 2 3 4 5 6 7; do
    exec {fd}>"$LOCKDIR/gpu-$i.lock"
    if flock -n "$fd"; then held+=("$fd"); else eval "exec $fd>&-"; ok=0; break; fi
  done
  if [ "$ok" = 1 ]; then
    echo "$(date -u +%FT%TZ) locks acquired pid=$$" >> "$log"
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    "$@"; rc=$?
    for fd in "${held[@]}"; do flock -u "$fd"; eval "exec $fd>&-"; done
    echo "$(date -u +%FT%TZ) locks released rc=$rc" >> "$log"
    exit $rc
  fi
  for fd in "${held[@]}"; do flock -u "$fd"; eval "exec $fd>&-"; done
  sleep 5
done
