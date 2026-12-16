#!/bin/bash
# out/final1114/speed/bs1_agentx.sh <dir> <name>   (run under scripts/lock_run.sh: 8 GPUs)
# 2026-11-14 task A speed, GLM-5.3-NVFP4 TP8 batch 1: InferenceX AgentX at concurrency 1 on a NORMAL (mixed) server --
# this server prefills too -- for DURATION s (20 min), SGLang 0.5.23, overlap scheduler
# ON, NextN k=K, accept length simulated (SIM_ACC) so ours and stock decode the same number of rounds.
# ROUTE=ours (nv_glm53_tp8, identity KV route + SegmentCache prefix cache) | stock (SGLang 0.5.23, its own radix cache).
# Method = scripts/agentx.sh (the 10-10 .. 11-12 bs1 runs) with --benchmark-duration DURATION and the 0.5.23 launcher.
# Step time: scripts/decode_only.py over the server log (pure-decode intervals) and aiperf's decode time / verify count.
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
W=$(cd "$(dirname "$0")/../.." && pwd)
DIR=$(realpath -m "$1"); NAME=$2
ROUTE=${ROUTE:-ours}; PORT=${PORT:-31150}; K=${K:-4}; CTX=${CTX:-131072}
DURATION=${DURATION:-1200}; SIM_ACC=${SIM_ACC:-2.99}
AIPERF=${AIPERF:-aiperf}                                       # InferenceX AgentX client
MODEL=${MODEL_PATH:?set MODEL_PATH to the GLM-5.3-NVFP4 checkpoint directory}
SEXEC=$W/scripts/exec.sh
case $ROUTE in
  ours)  XENV="GLM53_FUSED=1 GLM53_KV_ROUTE=identity PREFIX_CACHE=aa-segment" ;;
  stock) XENV="PREFIX_CACHE=stock" ;;
esac
cd $W
{ echo "sglang 0.5.23 ROUTE=$ROUTE (sglang-all-plugin-0523 $(git rev-parse --short HEAD) + working tree), mixed node, overlap ON"
  git status --porcelain | command grep -v "^?? out/"
  echo "K=$K CTX=$CTX conc=1 DURATION=$DURATION SIM_ACC=$SIM_ACC XENV=$XENV"; } > "$DIR/$NAME.git.txt"
if bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then echo "$(date -u +%FT%TZ) port $PORT in use, aborting"; exit 1; fi
for _ in $(seq 120); do
  used=$(timeout 120 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ -n "$used" ] && [ "$used" -lt 1024 ] && break
  echo "$(date -u +%FT%TZ) waiting for the GPUs to empty (max used ${used:-?} MiB)"; sleep 5
done
echo "$(date -u +%FT%TZ) launch $NAME (ROUTE=$ROUTE K=$K CTX=$CTX SIM_ACC=$SIM_ACC)"
$SEXEC env PORT=$PORT K=$K MML=$CTX ROUTE=$ROUTE OVERLAP_ARG= $XENV \
  SGLANG_SIMULATE_ACC_LEN=$SIM_ACC SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed \
  scripts/nv_glm53_tp8/launch.sh --enable-metrics --enable-cache-report > "$DIR/$NAME.server.log" 2>&1 &
SRV=$!
stop() {
  local pids
  pids=$(pgrep -u "$(id -u)" -f "[s]glang.launch_server.*--port $PORT")
  [ -n "$pids" ] && pids="$pids $(for p in $pids; do pgrep -P "$p"; done)"
  pids="$pids $(pgrep -u "$(id -u)" -f '^sglang::tokenizer_worker' | while read -r w; do
    [ "$(ss -ltnp 2>/dev/null | command grep ":$PORT " | command grep -c "pid=$w,")" -gt 0 ] && echo "$w"; done)"
  [ -n "${pids// /}" ] && kill $pids 2>/dev/null
  for _ in $(seq 6); do kill -0 $pids 2>/dev/null || break; sleep 5; done
  [ -n "${pids// /}" ] && kill -9 $pids 2>/dev/null
  for _ in $(seq 60); do bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null || break; sleep 5; done
  sleep 10; kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
}
t0=$(date +%s)
until curl -sf -m 60 --noproxy '*' http://127.0.0.1:$PORT/health_generate >/dev/null; do
  quiet=$(( $(date +%s) - $(stat -c %Y "$DIR/$NAME.server.log") ))
  if ! kill -0 $SRV 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 4200 ] || [ $quiet -gt 1200 ]; then
    echo "$(date -u +%FT%TZ) server did not come up (log quiet ${quiet} s)"; stop; exit 1
  fi
  sleep 10
done
echo "$(date -u +%FT%TZ) server up after $(( $(date +%s) - t0 )) s"
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PORT/server_info" > "$DIR/$NAME.info.pre.json" || true
# the simulated accept checked on the live server before the run (scripts/agentx.sh's probe)
PROMPT_DIR=${PROMPT_DIR:-bench}
PROBE_PROMPT="$PROMPT_DIR/omoe/prompt-1k.json"
[ -f "$PROBE_PROMPT" ] || PROBE_PROMPT="$PROMPT_DIR/prompt-1k.json"
$SEXEC python3 scripts/gen.py --port "$PORT" --prompt "$PROBE_PROMPT" --prompt-len 1000 --output 512 \
  --out "$DIR/$NAME.probe.json" >/dev/null 2>&1
python3 - "$DIR/$NAME.probe.json" "$K" "$SIM_ACC" <<'PY' || { echo "$(date -u +%FT%TZ) probe check failed"; stop; exit 1; }
import json, sys
r = json.load(open(sys.argv[1])); m = r['meta_info']; k = int(sys.argv[2]); sim = float(sys.argv[3])
acc = r['completion_tokens'] / m['spec_verify_ct']
ids = set(r['output_ids'][1:])
print(f'probe: accept/round {acc:.3f}, max per round {k + 1}, distinct output ids {len(ids)}')
assert abs(acc - sim) < 0.15, f'simulated accept {acc:.3f} != {sim}'
assert ids <= {100}, f'simulated outputs should all be token 100, got {sorted(ids)[:5]}'
PY
echo "$(date -u +%FT%TZ) aiperf start"
# the aiperf client runs through scripts/exec_client.sh: the same 0.5.23 container, with HOME on the AgentX
# dataset cache. Without that HOME the loader re-downloads and hangs on HuggingFace's xet storage (2026-11-14
# bs1ours/bs1stock: 30 min "Configure Profiling" timeout, aiperf rc=1). The server is reached over HTTP.
$W/scripts/exec_client.sh "$AIPERF" profile --scenario agentx \
  --url "http://127.0.0.1:$PORT" --endpoint /v1/chat/completions --model $MODEL \
  --tokenizer $MODEL --tokenizer-trust-remote-code \
  --concurrency 1 --benchmark-duration $DURATION --benchmark-grace-period 60 --failed-request-threshold 0.10 \
  --warmup-requests-per-lane 1 --trace-idle-gap-cap-seconds 300 --warmup-grace-period 900 --max-context-length $CTX \
  --server-metrics "http://127.0.0.1:$PORT/metrics" --public-dataset semianalysis_cc_traces_weka_062126 \
  --output-artifact-dir "$DIR/$NAME.aiperf" > "$DIR/$NAME.aiperf.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) aiperf rc=$rc"
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PORT/server_info" > "$DIR/$NAME.info.post.json" || true
stop
echo "$(date -u +%FT%TZ) done"
exit $rc
