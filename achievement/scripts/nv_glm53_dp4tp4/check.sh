#!/bin/bash
# usage (host): GPUS=0,1,2,3 scripts/lock4_run.sh <dir>/lock.log scripts/nv_glm53_dp4tp4/check.sh <dir> <name> [VAR=value ...]
# One server, the route checks: start scripts/nv_glm53_dp4tp4/launch.sh with the given env (ROUTE=ours|stock, GLM53_*, PORT, ...)
# inside the container, wait for it, run the clients of CHECKS (default: greedy, gpqa) into <dir>/<name>.*.jsonl, stop
# the server. Server log <dir>/<name>.server.log.
#   greedy  GPQA's first 16 questions at concurrency 1, thinking off, 512 tokens: one request at a time on one DP rank
#           (the other three run idle forwards), the texts must match another server's exactly
#   gpqa    GPQA-Diamond (198), thinking on, 8192 tokens, concurrency 128 (graph bs 32 on every rank), --repeat 64
# Run a frozen copy of this script when editing it while a run is queued (bash reads scripts by offset).
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}   # set it when running a frozen copy
DIR=$1; NAME=$2; shift 2
PORT=30000
for kv in "$@"; do case "$kv" in PORT=*) PORT=${kv#PORT=} ;; esac; done
CHECKS=${CHECKS:-greedy gpqa}
mkdir -p "$DIR"
cd "$REPO"
{ git rev-parse HEAD; git branch --show-current; git status --short; } > "$DIR/$NAME.git.txt" 2>&1
if scripts/exec.sh bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then
  echo "$(date -u +%FT%TZ) port $PORT already in use, aborting"; exit 1
fi
echo "$(date -u +%FT%TZ) launch $NAME on GPUs ${CUDA_VISIBLE_DEVICES:-?}: $*"
scripts/exec.sh env "$@" scripts/nv_glm53_dp4tp4/launch.sh > "$DIR/$NAME.server.log" 2>&1 &
SRV=$!
stop() {   # SIGTERM drains every queued request first: give it 30 s, then SIGKILL the server's tree (this port only)
  local pids
  pids=$(pgrep -u "$(id -u)" -f "[s]glang.launch_server.*--port $PORT")
  [ -n "$pids" ] && pids="$pids $(for p in $pids; do pgrep -P "$p"; done)"
  # the tokenizer workers (--tokenizer-worker-num 4) are re-parented to the container's shim and keep the port
  pids="$pids $(pgrep -u "$(id -u)" -f '^sglang::tokenizer_worker' | while read -r w; do
    [ "$(ss -ltnp 2>/dev/null | command grep ":$PORT " | command grep -c "pid=$w,")" -gt 0 ] && echo "$w"; done)"
  [ -n "$pids" ] && kill $pids 2>/dev/null
  for _ in $(seq 6); do kill -0 $pids 2>/dev/null || break; sleep 5; done
  [ -n "$pids" ] && kill -9 $pids 2>/dev/null
  for _ in $(seq 60); do scripts/exec.sh bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null || break; sleep 5; done
  sleep 10; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
}
t0=$(date +%s)
until curl -sf -m 60 --noproxy '*' http://127.0.0.1:$PORT/health_generate >/dev/null; do
  quiet=$(( $(date +%s) - $(stat -c %Y "$DIR/$NAME.server.log") ))      # a hung start-up logs nothing
  if ! kill -0 $SRV 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 3600 ] || [ $quiet -gt 900 ]; then
    echo "$(date -u +%FT%TZ) server did not come up (log quiet ${quiet} s)"; stop; exit 1
  fi
  sleep 10
done
echo "$(date -u +%FT%TZ) server up after $(( $(date +%s) - t0 )) s"
rc=0
for c in $CHECKS; do
  case "$c" in
    greedy) args="--limit 16 --concurrency 1 --thinking off --max-tokens 512" ;;
    gpqa)   args="--concurrency 128 --thinking on --max-tokens 8192 --repeat 64" ;;
    *) echo "check $c?"; rc=2; continue ;;
  esac
  scripts/exec.sh python3 scripts/gpqa.py --port $PORT --out "$DIR/$NAME.$c.jsonl" $args >> "$DIR/$NAME.client.log" 2>&1
  r=$?; [ $r -ne 0 ] && rc=$r
  echo "$(date -u +%FT%TZ) $c rc=$r: $(tail -2 "$DIR/$NAME.client.log" | tr '\n' ' ')"
done
stop
echo "$(date -u +%FT%TZ) done rc=$rc"
exit $rc
