#!/bin/bash
# Kimi-K3 TP8 + DCP8 + EP8, DSPARK block 7, InferenceX AgentX on a FAKE PD decode node, decode only (overlap ON,
# K3's default). VER=0523 = stock SGLang 0.5.23, VER=0523p = the plugin on it; both launch
# scripts/nv_kimik3_tp8dcp8ep8/launch.sh (ROUTE=stock / ours, identical flags), with
# SGLANG_DSPARK_SIMULATE_FOLD=1 so the simulated accept stays inside the verify CUDA graph.
#   - fake PD (--disaggregation-mode decode --disaggregation-transfer-backend fake), bootstrap_host 2.2.2.2 on every
#     request; KV allocated for the real lengths, never written.
#   - accept fixed by SGLANG_SIMULATE_ACC_LEN (ACC, 2.28 = out/agentx/r11fake, the real AgentX accept measured for this cell).
#   - every decode step's GPU times from DSPARK's debug dump (step / draft / target_verify CUDA events) into
#     <name>.info.{pre,post}.json; aiperf ignore_eos:true.
# No router: K3 has one DP rank.
# usage (host): scripts/lock_run.sh <dir>/lock.log bash <this> <dir> <name>
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
W=$(cd "$(dirname "$0")/../.." && pwd)
DIR=$(realpath -m "$1"); NAME=$2
PORT=${PORT:-30740}; MAX_BS=${MAX_BS:-40}; CTX=${CTX:-1048576}; CONC=${CONC:-64}; DURATION=${DURATION:-1200}
ACC=${ACC:-2.28}
VER=${VER:-0523}; ROUTE=${ROUTE:-stock}
AIPERF=${AIPERF:-aiperf}                                       # InferenceX AgentX client
MODEL=${MODEL_PATH:?set MODEL_PATH to the Kimi-K3 checkpoint directory}
case $VER in
  0523) SEXEC="$W/scripts/exec.sh"; SLAUNCH="scripts/nv_kimik3_tp8dcp8ep8/launch.sh"; SENV="ROUTE=stock SGLANG_DSPARK_SIMULATE_FOLD=1"
        VERS="sglang 0.5.23 stock (launch.sh ROUTE=stock)" ;;
  0523p) SEXEC="$W/scripts/exec.sh"; SLAUNCH="scripts/nv_kimik3_tp8dcp8ep8/launch.sh"; SENV="ROUTE=ours SGLANG_DSPARK_SIMULATE_FOLD=1"
        VERS="sglang 0.5.23 + plugin (sglang-all-plugin-0523 $(git -C $W rev-parse --short HEAD) + worktree)" ;;
  *) echo "VER=$VER: 0523 (stock) or 0523p (ours)"; exit 2 ;;
esac
cd $W
{ echo "$VERS"; git -C $W status --porcelain | command grep -v "^?? \(out/\|sglang_11\)"
  echo "MAX_BS=$MAX_BS CTX=$CTX CONC=$CONC DURATION=$DURATION ACC=$ACC $SENV"; } > "$DIR/$NAME.git.txt"
if bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then echo "$(date -u +%FT%TZ) port $PORT in use, aborting"; exit 1; fi
for _ in $(seq 120); do
  used=$(timeout 120 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ -n "$used" ] && [ "$used" -lt 1024 ] && break
  echo "$(date -u +%FT%TZ) waiting for the GPUs to empty (max used ${used:-?} MiB)"; sleep 5
done
echo "$(date -u +%FT%TZ) launch $NAME ($VERS; MAX_BS=$MAX_BS CTX=$CTX CONC=$CONC DURATION=$DURATION ACC=$ACC)"
$SEXEC env PORT=$PORT MAX_BS=$MAX_BS MML=$CTX SGLANG_SIMULATE_ACC_LEN=$ACC $SENV ${XENV:-} \
  SGLANG_DSPARK_DEBUG_DUMP=core,step_gpu_time,draft_gpu_time,target_verify_gpu_time \
  $SLAUNCH --enable-metrics --disaggregation-mode decode --disaggregation-transfer-backend fake \
  > "$DIR/$NAME.server.log" 2>&1 &
SRV=$!
stop() {
  local pids
  pids=$(pgrep -u "$(id -u)" -f "[s]glang.launch_server.*--port $PORT")
  [ -n "$pids" ] && pids="$pids $(for p in $pids; do pgrep -P "$p"; done)"
  [ -n "$pids" ] && kill $pids 2>/dev/null
  for _ in $(seq 6); do kill -0 $pids 2>/dev/null || break; sleep 5; done
  [ -n "$pids" ] && kill -9 $pids 2>/dev/null
  for _ in $(seq 60); do bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null || break; sleep 5; done
  sleep 10; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
}
info() { curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PORT/server_info" > "$DIR/$NAME.info.$1.json" || echo "$(date -u +%FT%TZ) /server_info failed ($1)"; }
t0=$(date +%s); ws=""
until curl -sf -m 60 --noproxy '*' http://127.0.0.1:$PORT/health >/dev/null && \
      command grep -q "End of disaggregation warmup\|ready to roll" "$DIR/$NAME.server.log"; do
  quiet=$(( $(date +%s) - $(stat -c %Y "$DIR/$NAME.server.log") ))
  if [ -z "$ws" ] && command grep -q "Start of pd disaggregation warmup" "$DIR/$NAME.server.log"; then ws=$(date +%s); fi
  if [ -n "$ws" ] && ! command grep -q "End of disaggregation warmup\|Disaggregation warmup failed" "$DIR/$NAME.server.log" \
     && [ $(( $(date +%s) - ws )) -gt 600 ]; then
    echo "$(date -u +%FT%TZ) PD warmup stuck for 10 min"; stop; exit 1
  fi
  if ! kill -0 $SRV 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 4200 ] || [ $quiet -gt 1200 ]; then
    echo "$(date -u +%FT%TZ) server did not come up (log quiet ${quiet} s)"; stop; exit 1
  fi
  sleep 10
done
echo "$(date -u +%FT%TZ) server up after $(( $(date +%s) - t0 )) s"
smoke=$(curl -s -m 300 --noproxy '*' -o "$DIR/$NAME.smoke.json" -w '%{http_code}' -H 'Content-Type: application/json' \
  http://127.0.0.1:$PORT/v1/chat/completions \
  -d '{"model":"kimi-k3","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"ignore_eos":true,"bootstrap_host":"2.2.2.2"}')
echo "$(date -u +%FT%TZ) smoke: HTTP $smoke $(head -c 200 "$DIR/$NAME.smoke.json")"
if [ "$smoke" != 200 ]; then echo "$(date -u +%FT%TZ) smoke failed, no AgentX"; stop; exit 1; fi
info pre
echo "$(date -u +%FT%TZ) aiperf start"
scripts/exec_client_k3.sh "$AIPERF" profile --scenario agentx \
  --url "http://127.0.0.1:$PORT" --endpoint /v1/chat/completions --model kimi-k3 \
  --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency $CONC --benchmark-duration $DURATION --benchmark-grace-period 60 --failed-request-threshold 0.10 \
  --warmup-requests-per-lane 1 --trace-idle-gap-cap-seconds 300 --warmup-grace-period 900 --max-context-length $CTX \
  --server-metrics "http://127.0.0.1:$PORT/metrics" --public-dataset semianalysis_cc_traces_weka_062126 \
  --extra-inputs ignore_eos:true bootstrap_host:2.2.2.2 \
  --output-artifact-dir "$DIR/$NAME.aiperf" > "$DIR/$NAME.aiperf.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) aiperf rc=$rc"
info post
stop
echo "$(date -u +%FT%TZ) done"
exit $rc
