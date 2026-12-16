#!/bin/bash
# out/final1114/speed/dp4_fpd.sh (2026-11-14, task A speed): copy of sglang-aa-all-plugin/out/sglang0523/glm/agentx_glm_fpd2.sh;
# VER=0523 / 0523p now both launch THIS worktree's scripts/nv_glm53_dp4tp4/launch.sh (ROUTE=stock / ours: identical flags);
# overlap ON + no grammar backend by default (OVERLAP_ARG= GRAMMAR_ARG=). Original: 2026-11-10: agentx_glm_fpd.sh generalized (that one ran g0523; not edited
# while it ran). VER=0523 (stock v0.5.23) or VER=0523p (ours). A per-DP-rank smoke (4 requests, one per rank)
# replaces the single one, so a rank that never admits a request is caught before AgentX.
# Original header: GLM-5.3-NVFP4 DP4 TP4 + MTP (EAGLE 5/1/6), stock SGLang v0.5.23, InferenceX
# AgentX on a FAKE PD decode node behind a session-sticky DP proxy, decode only.
#   - fake PD: --disaggregation-mode decode --disaggregation-transfer-backend fake; every request carries
#     bootstrap_host 2.2.2.2 (FAKE_BOOTSTRAP_HOST). KV is allocated for the real prompt length (real seq_lens / page
#     tables / attention cost) but never written; the handoff token is synthetic. No decode-side radix cache (0.5.23:
#     incompatible with the fake backend), so no prefix hits.
#   - accept length fixed by SGLANG_SIMULATE_ACC_LEN (user's choice: fake KV would distort acceptance).
#   - routing: glm/stickyproxy.py in place of sglang-router 0.3.2 --dp-aware --policy manual (the router rebuilds the
#     request and drops bootstrap_host, which crashes 0.5.23's fake decode node: try3). Same effect: aiperf sends
#     X-SMG-Routing-Key from the conversation id, the proxy pins each key to one DP rank (data_parallel_rank) and keeps
#     bootstrap_host 2.2.2.2.
#   - aiperf ignore_eos:true (each turn emits the trace's max_tokens).
# usage (host): GPUS=0,1,2,3 scripts/lock4_run.sh <dir>/lock.log bash <this> <dir> <name>
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
W=$(cd "$(dirname "$0")/../.." && pwd)
G=$W/scripts/bench
DIR=$(realpath -m "$1"); NAME=$2
PORT=${PORT:-30810}; RPORT=$(( PORT + 1000 )); NCCL=${NCCL:-47210}
MAX_BS=${MAX_BS:-32}; CTX=${CTX:-1048576}; CONC=${CONC:-128}; DURATION=${DURATION:-1200}
ACC=${ACC:-2.72}
AIPERF=${AIPERF:-aiperf}                                       # InferenceX AgentX client
MODEL=${MODEL_PATH:?set MODEL_PATH to the GLM-5.3-NVFP4 checkpoint directory}
E523="$W/scripts/exec.sh"
VER=${VER:-0523}; ROUTE=${ROUTE:-stock}
case $VER in
  0523) SEXEC="$W/scripts/exec.sh"; SLAUNCH="scripts/nv_glm53_dp4tp4/launch.sh"; SENV="ROUTE=stock"; VERS="sglang 0.5.23 stock (launch.sh ROUTE=stock)" ;;
  0523p) SEXEC="$W/scripts/exec.sh"; SLAUNCH="scripts/nv_glm53_dp4tp4/launch.sh"; SENV="ROUTE=ours"
        VERS="sglang 0.5.23 + plugin (branch sglang-all-plugin-0523, $(git -C $W rev-parse --short HEAD) + worktree)" ;;
  *) echo "VER=$VER: 0523 (stock) or 0523p (ours)"; exit 2 ;;
esac
cd $W
{ echo "$VERS, stickyproxy (router replacement), overlap ON, no grammar"; git -C $W log -1 --oneline; git -C $W status --porcelain | command grep -v "^?? \\(out/\\|sglang_11\\)"; echo "XENV=${XENV:-}"; echo "MAX_BS=$MAX_BS CTX=$CTX CONC=$CONC DURATION=$DURATION ACC=$ACC"; } > "$DIR/$NAME.git.txt"
for p in $PORT $RPORT; do   # try4: a leftover sglang::router from try3 still held RPORT, the proxy could not bind
  if bash -c "exec 3<>/dev/tcp/127.0.0.1/$p" 2>/dev/null; then echo "$(date -u +%FT%TZ) port $p in use, aborting"; exit 1; fi
done
for _ in $(seq 120); do
  used=$(timeout 120 nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0,1,2,3}" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ -n "$used" ] && [ "$used" -lt 1024 ] && break
  echo "$(date -u +%FT%TZ) waiting for the GPUs to empty (max used ${used:-?} MiB)"; sleep 5
done
echo "$(date -u +%FT%TZ) launch $NAME on GPUs ${CUDA_VISIBLE_DEVICES:-?} (MAX_BS=$MAX_BS CTX=$CTX CONC=$CONC DURATION=$DURATION ACC=$ACC)"
$SEXEC env PORT=$PORT MAX_BS=$MAX_BS MML=$CTX MEM_FRACTION=0.90 SGLANG_SIMULATE_ACC_LEN=$ACC $SENV OVERLAP_ARG= GRAMMAR_ARG= ${XENV:-} \
  $SLAUNCH --enable-metrics --nccl-port $NCCL \
  --disaggregation-mode decode --disaggregation-transfer-backend fake > "$DIR/$NAME.server.log" 2>&1 &
SRV=$!
stop() {
  local pids
  for p in $(pgrep -u "$(id -u)" -f "[s]tickyproxy.py $RPORT "); do kill $p 2>/dev/null; done   # the proxy (host pid)
  pids=$(pgrep -u "$(id -u)" -f "[s]glang.launch_server.*--port $PORT")
  [ -n "$pids" ] && pids="$pids $(for p in $pids; do pgrep -P "$p"; done)"
  pids="$pids $(pgrep -u "$(id -u)" -f '^sglang::tokenizer_worker' | while read -r w; do
    [ "$(ss -ltnp 2>/dev/null | command grep ":$PORT " | command grep -c "pid=$w,")" -gt 0 ] && echo "$w"; done)"
  [ -n "${pids// /}" ] && kill $pids 2>/dev/null
  for _ in $(seq 6); do kill -0 $pids 2>/dev/null || break; sleep 5; done
  [ -n "${pids// /}" ] && kill -9 $pids 2>/dev/null
  for _ in $(seq 60); do $E523 bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null || break; sleep 5; done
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
  if ! kill -0 $SRV 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 3600 ] || [ $quiet -gt 900 ]; then
    echo "$(date -u +%FT%TZ) server did not come up (log quiet ${quiet} s)"; stop; exit 1
  fi
  sleep 10
done
echo "$(date -u +%FT%TZ) server up after $(( $(date +%s) - t0 )) s"
$E523 python3 -I $G/stickyproxy.py $RPORT "http://127.0.0.1:$PORT" 4 > "$DIR/$NAME.proxy.log" 2>&1 &
RTR=$!
for _ in $(seq 60); do curl -sf -m 5 --noproxy '*' http://127.0.0.1:$RPORT/health >/dev/null && break; sleep 5; done
if ! pgrep -u "$(id -u)" -f "[s]tickyproxy.py $RPORT " >/dev/null; then
  echo "$(date -u +%FT%TZ) proxy is not running ($(tail -n 1 "$DIR/$NAME.proxy.log")), no AgentX"; stop; exit 1
fi
smoke=""
for rk in 0 1 2 3; do
  c=$(curl -s -m 180 --noproxy '*' -o "$DIR/$NAME.smoke$rk.json" -w '%{http_code}' -H 'Content-Type: application/json' \
    http://127.0.0.1:$RPORT/v1/chat/completions \
    -d '{"model":"glm-5.3","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"ignore_eos":true,"bootstrap_host":"2.2.2.2","data_parallel_rank":'$rk'}')
  smoke="$smoke $rk:$c"
done
echo "$(date -u +%FT%TZ) proxy on $RPORT, per-rank smoke through it:$smoke"
if [ "$smoke" != " 0:200 1:200 2:200 3:200" ]; then echo "$(date -u +%FT%TZ) smoke failed, no AgentX"; kill $RTR 2>/dev/null; stop; exit 1; fi
info pre
echo "$(date -u +%FT%TZ) aiperf start"
scripts/exec_client.sh env AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=1 "$AIPERF" profile --scenario agentx \
  --url "http://127.0.0.1:$RPORT" --endpoint /v1/chat/completions --model glm-5.3 \
  --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency $CONC --benchmark-duration $DURATION --benchmark-grace-period 60 --failed-request-threshold 0.10 \
  --warmup-requests-per-lane 1 --trace-idle-gap-cap-seconds 300 --warmup-grace-period ${WARMUP_GRACE:-900} --max-context-length $CTX \
  --server-metrics "http://127.0.0.1:$PORT/metrics" --public-dataset semianalysis_cc_traces_weka_062126 \
  --extra-inputs ignore_eos:true bootstrap_host:2.2.2.2 \
  --output-artifact-dir "$DIR/$NAME.aiperf" > "$DIR/$NAME.aiperf.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) aiperf rc=$rc"
info post
kill $RTR 2>/dev/null
stop
echo "$(date -u +%FT%TZ) done"
exit $rc
