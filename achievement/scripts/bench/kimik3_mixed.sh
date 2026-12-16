#!/bin/bash
# usage (host): scripts/lock_run.sh <dir>/lock.log bash scripts/bench/kimik3_mixed.sh <dir> <name> [VAR=value ...] [-- extra sglang args]
# One SGLang 0.5.23 server (scripts/nv_kimik3_tp8dcp8ep8/launch.sh, env VAR=value: ROUTE=ours|stock, K3_*),
# then the clients named in STEPS (space separated, in order), then the server is stopped:
#   greedy   gpqa.py first 16 questions, concurrency 1, 1024 tokens, effort low, temperature 0 (docs/k3/RESULTS.md r5)
#   bench    bench_serving random (ShareGPT text, INPUT in / OUTPUT out, ignore_eos, temperature 0), NPROMPTS prompts
#            at concurrency CONC, BENCH_S seconds; DSPARK step / verify GPU times via /server_info before / after
#   gpqa     gpqa.py --limit 40 --concurrency 40 --effort max --temperature 1.0 --top-p 0.95 --max-tokens 126976
#            (cut at GPQA_S seconds)
# Clients (requests, bench_serving) run through scripts/exec_client_k3.sh: the same 0.5.23 container as the
# server, with HOME on Kimi-K3's AgentX dataset cache.
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DIR=$(realpath -m "$1"); NAME=$2; shift 2
ENVS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do ENVS+=("$1"); shift; done; [ "${1:-}" = "--" ] && shift
PORT=${PORT:-31200}
MAX_BS=${MAX_BS:-40}
STEPS=${STEPS:-greedy bench}
INPUT=${INPUT:-52000}; OUTPUT=${OUTPUT:-8192}; NPROMPTS=${NPROMPTS:-40}; CONC=${CONC:-40}; BENCH_S=${BENCH_S:-600}
GPQA_S=${GPQA_S:-2700}
SHAREGPT=${SHAREGPT:?set SHAREGPT to the ShareGPT JSON dataset path}
mkdir -p "$DIR"
cd "$REPO"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$DIR/chain.log"; }
{ git rev-parse HEAD; git branch --show-current; git status --short; echo "env: ${ENVS[*]} args: $* STEPS=$STEPS"; } > "$DIR/$NAME.git.txt" 2>&1
if bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then log "port $PORT in use, aborting"; exit 1; fi
for _ in $(seq 120); do      # the previous lock holder's server may still be freeing its memory
  used=$(timeout 120 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ -n "$used" ] && [ "$used" -lt 1024 ] && break
  echo "$(date -u +%FT%TZ) waiting for the GPUs to empty (max used ${used:-?} MiB)"; sleep 5
done
log "launch $NAME ${ENVS[*]} $* (MAX_BS=$MAX_BS STEPS=$STEPS)"
scripts/exec.sh env PORT=$PORT MAX_BS=$MAX_BS \
  SGLANG_DSPARK_DEBUG_DUMP=core,step_gpu_time,draft_gpu_time,target_verify_gpu_time "${ENVS[@]}" \
  scripts/nv_kimik3_tp8dcp8ep8/launch.sh --enable-metrics "$@" > "$DIR/$NAME.server.log" 2>&1 &
SRV=$!
stop() {   # SIGTERM drains every queued request first: give it 30 s, then SIGKILL the server's tree (exact PIDs)
  local pids
  pids=$(pgrep -u "$(id -u)" -f "[s]glang.launch_server.*--port $PORT")
  [ -n "$pids" ] && pids="$pids $(for p in $pids; do pgrep -P "$p"; done)"
  [ -n "$pids" ] && kill $pids 2>/dev/null
  for _ in $(seq 6); do kill -0 $pids 2>/dev/null || break; sleep 5; done
  [ -n "$pids" ] && kill -9 $pids 2>/dev/null
  for _ in $(seq 60); do bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null || break; sleep 5; done
  sleep 10; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
}
info() {
  curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PORT/server_info" > "$DIR/$NAME.info.$1.json" \
    || log "/server_info failed ($1)"
}
t0=$(date +%s)
until curl -sf -m 60 --noproxy '*' http://127.0.0.1:$PORT/health_generate >/dev/null; do
  quiet=$(( $(date +%s) - $(stat -c %Y "$DIR/$NAME.server.log") ))
  if ! kill -0 $SRV 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 4200 ] || [ $quiet -gt 1200 ]; then
    log "server did not come up (log quiet ${quiet} s)"; stop; exit 1
  fi
  sleep 10
done
log "server up after $(( $(date +%s) - t0 )) s"
rc=0
for step in $STEPS; do
  case $step in
    greedy)
      log "greedy start"
      scripts/exec_client_k3.sh python3 scripts/gpqa.py --model kimi-k3 --port $PORT --out "$DIR/$NAME.greedy.jsonl" --limit 16 \
        --concurrency 1 --max-tokens 1024 --effort low --temperature 0 > "$DIR/$NAME.greedy.log" 2>&1
      r=$?; log "greedy rc=$r"; rc=$(( rc | r )) ;;
    bench)
      info pre
      log "client start"
      TOK_PATH=${MODEL_PATH:-}
      for kv in "${ENVS[@]}"; do case "$kv" in MODEL_PATH=*) TOK_PATH=${kv#MODEL_PATH=} ;; esac; done
      TOK_ARG=(); [ -n "$TOK_PATH" ] && TOK_ARG=(--tokenizer "$TOK_PATH")
      scripts/exec_client_k3.sh timeout --signal=INT $BENCH_S python3 -m sglang.bench_serving --backend sglang \
        --host 127.0.0.1 --port $PORT "${TOK_ARG[@]}" --dataset-name random --dataset-path $SHAREGPT \
        --random-input-len $INPUT --random-output-len $OUTPUT --random-range-ratio 1 --num-prompts $NPROMPTS \
        --max-concurrency $CONC --extra-request-body '{"temperature": 0}' \
        --output-file "$DIR/$NAME.bench.jsonl" > "$DIR/$NAME.bench.log" 2>&1
      r=$?; log "client rc=$r"
      info post ;;
    gpqa)
      log "gpqa start"
      scripts/exec_client_k3.sh timeout --signal=INT $GPQA_S python3 scripts/gpqa.py --model kimi-k3 --port $PORT \
        --out "$DIR/$NAME.gpqa.jsonl" --limit 40 --concurrency 40 --effort max --temperature 1.0 --top-p 0.95 \
        --max-tokens 126976 > "$DIR/$NAME.gpqa.log" 2>&1
      r=$?; log "gpqa rc=$r" ;;
    *) log "unknown step $step" ;;
  esac
done
stop
log "done $NAME"
exit $rc
