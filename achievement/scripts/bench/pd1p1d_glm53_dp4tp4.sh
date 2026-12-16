#!/bin/bash
# out/final1115/pd1p1d/pd.sh <name>   (run under scripts/lock_run.sh: it needs all 8 GPUs)
# GLM-5.3-NVFP4 DP4TP4 + EAGLE 5/1/6 on SGLang 0.5.23, REAL PD disaggregation on this one 8-GPU host:
#   prefill server on GPUs 0-3 (--disaggregation-mode prefill), decode server on GPUs 4-7 (--disaggregation-mode
#   decode), KV moved by MOONCAKE over the host's mlx5 HCAs in loopback (RDMA to itself; verified 19-37 GB/s GPU->GPU,
#   out/final1115/pd1p1d/mctest_bw.py). Front end: SGLang's own mini load balancer
#   (python -m sglang_router.launch_router --pd-disaggregation --mini-lb), which generates bootstrap_room and injects
#   bootstrap_host/bootstrap_port, i.e. the real handshake; sglang-router's Rust router is NOT used (--dp-aware
#   --policy manual rebuilds the request) and neither is glm/stickyproxy.py (fake-PD only).
# Both servers run in the RDMA-enabled container (scripts/container_pd.sh)
# with /dev/infiniband mapped, without which mooncake finds no HCA and silently falls back to TCP.
# --disaggregation-ib-device pins ONE HCA per process-visible GPU id, the same map on both nodes, so prefill rank i and
# decode rank i meet on the same device: mooncake's auto-selection pairs mismatched HCAs here and every transfer dies
# with "transport retry counter exceeded".
# MODE=smoke | gpqa | agentx (default smoke). ROUTE=ours|stock for both nodes.
# No SGLANG_SIMULATE_ACC_LEN: the KV is real, so the reported accept length is real.
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
W=$(cd "$(dirname "$0")/../.." && pwd)
DIR=$(realpath -m "$1"); NAME=$2; mkdir -p "$DIR"
MODE=${MODE:-smoke}; ROUTE=${ROUTE:-ours}
PPORT=${PPORT:-31500}; DPORT=${DPORT:-31600}; LBPORT=${LBPORT:-31700}
PNCCL=${PNCCL:-47700}; DNCCL=${DNCCL:-47800}; BOOT=${BOOT:-9100}
MAX_BS=${MAX_BS:-32}; CONC=${CONC:-128}; DURATION=${DURATION:-1200}
CTX=${CTX:-131072}; MAXTOK=${MAXTOK:-126976}
IBMAP=${IBMAP:-'{"0":"mlx5_0","1":"mlx5_2","2":"mlx5_3","3":"mlx5_4"}'}
SKIPWARM=${SKIPWARM:-}          # SKIPWARM=1 adds --skip-server-warmup to both nodes
AIPERF=${AIPERF:-aiperf}                                       # InferenceX AgentX client
MODEL=${MODEL_PATH:?set MODEL_PATH to the GLM-5.3-NVFP4 checkpoint directory}
E=$W/scripts/exec_pd.sh
cd $W
SW=""; [ -n "$SKIPWARM" ] && SW="--skip-server-warmup"
{ echo "real PD 1P1D on one node, sglang 0.5.23 ROUTE=$ROUTE, mooncake over mlx5 loopback, mini_lb"
  echo "branch sglang-all-plugin-0523 $(git rev-parse --short HEAD)"; git status --porcelain | command grep -v "^?? out/"
  echo "MODE=$MODE MAX_BS=$MAX_BS CONC=$CONC CTX=$CTX DURATION=$DURATION IBMAP=$IBMAP SKIPWARM=${SKIPWARM:-0}"
  echo "prefill GPUs 0-3 port $PPORT nccl $PNCCL bootstrap $BOOT; decode GPUs 4-7 port $DPORT nccl $DNCCL; lb $LBPORT"
  echo "overlap ON both, no grammar backend, no SGLANG_SIMULATE_ACC_LEN (real accept)"; } > "$DIR/$NAME.git.txt"
for p in $PPORT $DPORT $LBPORT $BOOT; do
  if bash -c "exec 3<>/dev/tcp/127.0.0.1/$p" 2>/dev/null; then echo "$(date -u +%FT%TZ) port $p in use, aborting"; exit 1; fi
done
for _ in $(seq 120); do
  used=$(timeout 120 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ -n "$used" ] && [ "$used" -lt 1024 ] && break
  echo "$(date -u +%FT%TZ) waiting for the GPUs to empty (max used ${used:-?} MiB)"; sleep 5
done
echo "$(date -u +%FT%TZ) launching prefill (GPUs 0-3) and decode (GPUs 4-7), ROUTE=$ROUTE"
CUDA_VISIBLE_DEVICES=0,1,2,3 $E env PORT=$PPORT MAX_BS=$MAX_BS MML=$CTX MEM_FRACTION=0.90 ROUTE=$ROUTE \
  OVERLAP_ARG= GRAMMAR_ARG= scripts/nv_glm53_dp4tp4/launch.sh --enable-metrics --nccl-port $PNCCL $SW \
  --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port $BOOT --disaggregation-ib-device "$IBMAP" \
  > "$DIR/$NAME.prefill.log" 2>&1 &
PSRV=$!
CUDA_VISIBLE_DEVICES=4,5,6,7 $E env PORT=$DPORT MAX_BS=$MAX_BS MML=$CTX MEM_FRACTION=0.90 ROUTE=$ROUTE \
  OVERLAP_ARG= GRAMMAR_ARG= scripts/nv_glm53_dp4tp4/launch.sh --enable-metrics --nccl-port $DNCCL $SW \
  --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "$IBMAP" \
  > "$DIR/$NAME.decode.log" 2>&1 &
DSRV=$!
killport() {   # kill the launch_server tree that owns $1, as the other drivers do (never a blind pkill)
  local port=$1 pids
  pids=$(pgrep -u "$(id -u)" -f "[s]glang.launch_server.*--port $port")
  [ -n "$pids" ] && pids="$pids $(for p in $pids; do pgrep -P "$p"; done)"
  pids="$pids $(pgrep -u "$(id -u)" -f '^sglang::tokenizer_worker' | while read -r w; do
    [ "$(ss -ltnp 2>/dev/null | command grep ":$port " | command grep -c "pid=$w,")" -gt 0 ] && echo "$w"; done)"
  [ -n "${pids// /}" ] && kill $pids 2>/dev/null
  for _ in $(seq 6); do kill -0 $pids 2>/dev/null || break; sleep 5; done
  [ -n "${pids// /}" ] && kill -9 $pids 2>/dev/null
}
stop() {
  # "kill $LB" only ends the docker exec CLIENT; the sglang::router inside the container keeps listening (that
  # leftover aborted the first ours run with "port 31700 in use"). Kill the in-container listener by its exact pid.
  for p in $(ss -ltnp 2>/dev/null | command grep ":$LBPORT " | command grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do
    kill "$p" 2>/dev/null; done
  [ -n "${LB:-}" ] && kill $LB 2>/dev/null
  killport $PPORT; killport $DPORT
  sleep 10; kill $PSRV $DSRV 2>/dev/null; wait $PSRV $DSRV 2>/dev/null
}
up() { curl -sf -m 60 --noproxy '*' "http://127.0.0.1:$1/health" >/dev/null; }
t0=$(date +%s)
while ! (up $PPORT && up $DPORT); do
  for f in prefill decode; do :; done
  pq=$(( $(date +%s) - $(stat -c %Y "$DIR/$NAME.prefill.log") )); dq=$(( $(date +%s) - $(stat -c %Y "$DIR/$NAME.decode.log") ))
  if ! kill -0 $PSRV 2>/dev/null || ! kill -0 $DSRV 2>/dev/null; then
    echo "$(date -u +%FT%TZ) a server died (prefill $(kill -0 $PSRV 2>/dev/null && echo up || echo DEAD), decode $(kill -0 $DSRV 2>/dev/null && echo up || echo DEAD))"
    tail -n 30 "$DIR/$NAME.prefill.log"; echo "---- decode ----"; tail -n 30 "$DIR/$NAME.decode.log"; stop; exit 1
  fi
  if [ $(( $(date +%s) - t0 )) -gt 4200 ] || [ $pq -gt 1200 ] || [ $dq -gt 1200 ]; then
    echo "$(date -u +%FT%TZ) servers did not come up (prefill log quiet ${pq}s, decode ${dq}s)"
    tail -n 30 "$DIR/$NAME.prefill.log"; echo "---- decode ----"; tail -n 30 "$DIR/$NAME.decode.log"; stop; exit 1
  fi
  sleep 10
done
echo "$(date -u +%FT%TZ) both servers up after $(( $(date +%s) - t0 )) s"
$E python3 -m sglang_router.launch_router --pd-disaggregation --mini-lb --policy random \
  --host 127.0.0.1 --port $LBPORT --request-timeout-secs 36000 \
  --prefill "http://127.0.0.1:$PPORT" $BOOT --decode "http://127.0.0.1:$DPORT" > "$DIR/$NAME.lb.log" 2>&1 &
LB=$!
for _ in $(seq 60); do up $LBPORT && break; sleep 2; done
if ! up $LBPORT; then echo "$(date -u +%FT%TZ) LB did not come up"; tail -n 20 "$DIR/$NAME.lb.log"; stop; exit 1; fi
echo "$(date -u +%FT%TZ) LB up on $LBPORT"
# ---- smoke: a few real chat completions through the LB -------------------------------------------------------------
pm0=$(command grep -c "Prefill batch" "$DIR/$NAME.prefill.log"); dm0=$(command grep -c "Decode batch" "$DIR/$NAME.decode.log")
sm=""
for i in 1 2 3 4; do
  c=$(curl -s -m 600 --noproxy '*' -o "$DIR/$NAME.smoke$i.json" -w '%{http_code}' -H 'Content-Type: application/json' \
    http://127.0.0.1:$LBPORT/v1/chat/completions \
    -d '{"model":"glm-5.3","messages":[{"role":"user","content":"Count from 1 to 40, one number per line."}],"max_tokens":200,"temperature":0}')
  sm="$sm $i:$c"
done
pm1=$(command grep -c "Prefill batch" "$DIR/$NAME.prefill.log"); dm1=$(command grep -c "Decode batch" "$DIR/$NAME.decode.log")
echo "$(date -u +%FT%TZ) smoke:$sm  prefill-batch lines $pm0->$pm1, decode-batch lines $dm0->$dm1"
command grep "Decode batch" "$DIR/$NAME.decode.log" | tail -n 3
if [ "$sm" != " 1:200 2:200 3:200 4:200" ]; then
  echo "$(date -u +%FT%TZ) smoke failed"; tail -n 40 "$DIR/$NAME.lb.log"; stop; exit 1; fi
if [ "$pm1" = "$pm0" ]; then echo "$(date -u +%FT%TZ) WARNING: the prefill node logged no Prefill batch"; fi
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$DPORT/server_info" > "$DIR/$NAME.dinfo.pre.json" || true
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PPORT/server_info" > "$DIR/$NAME.pinfo.pre.json" || true
rc=0
# MODE may list several runs ("gpqa,agentx"): they share one server pair, so the eight GPUs are taken once instead of
# being handed back to the lock queue between them. The decode log then holds both runs, and report.py must not mix
# them, so $NAME.agentx.from records the decode-log line the AgentX part starts at (report.sh cuts there).
for m in ${MODE//,/ }; do
 case $m in
  smoke) ;;
  gpqa)
    echo "$(date -u +%FT%TZ) GPQA start (through the LB on $LBPORT)"
    $E python3 scripts/gpqa.py --port $LBPORT --out "$DIR/$NAME.gpqa.jsonl" --concurrency $CONC --effort max \
      --temperature 1.0 --top-p 0.95 --rounds ${ROUNDS:-1} --max-tokens $MAXTOK > "$DIR/$NAME.gpqa.log" 2>&1
    rc=$?; echo "$(date -u +%FT%TZ) GPQA rc=$rc: $(tail -n 2 "$DIR/$NAME.gpqa.log" | tr '\n' ' ')"
    curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$DPORT/server_info" > "$DIR/$NAME.dinfo.gpqa.json" || true ;;
  agentx)
    echo $(( $(wc -l < "$DIR/$NAME.decode.log") + 1 )) > "$DIR/$NAME.agentx.from"
    echo "$(date -u +%FT%TZ) aiperf start (benchmark-client container, for its AgentX dataset cache), decode log from line $(cat "$DIR/$NAME.agentx.from")"
    $W/scripts/exec_client.sh env AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=1 "$AIPERF" profile --scenario agentx \
      --url "http://127.0.0.1:$LBPORT" --endpoint /v1/chat/completions --model glm-5.3 \
      --tokenizer $MODEL --tokenizer-trust-remote-code \
      --concurrency $CONC --benchmark-duration $DURATION --benchmark-grace-period 60 --failed-request-threshold 0.10 \
      --warmup-requests-per-lane 1 --trace-idle-gap-cap-seconds 300 --warmup-grace-period ${WARMUP_GRACE:-900} \
      --max-context-length $CTX --server-metrics "http://127.0.0.1:$DPORT/metrics" \
      --public-dataset semianalysis_cc_traces_weka_062126 --extra-inputs ignore_eos:true \
      --output-artifact-dir "$DIR/$NAME.aiperf" > "$DIR/$NAME.aiperf.log" 2>&1
    rc=$?; echo "$(date -u +%FT%TZ) aiperf rc=$rc" ;;
 esac
done
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$DPORT/server_info" > "$DIR/$NAME.dinfo.post.json" || true
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PPORT/server_info" > "$DIR/$NAME.pinfo.post.json" || true
stop
echo "$(date -u +%FT%TZ) done rc=$rc"
exit $rc
