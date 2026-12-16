#!/bin/bash
# scripts/bench/howto.sh <out dir> <glm|dp4|k3>   (host, under the GPU lock taken by the caller)
# Requires MODEL_PATH (and DRAFT_MODEL_PATH for k3), forwarded by scripts/exec.sh.
# 2026-12-07 README "How to run" check: launch the README's server command through the container wrapper, wait for
# health, send the README's curl request (as written, model glm-5.3-nvfp4) and the same request with the server's own
# served-model-name, then stop the server with the README's pkill-by-port line and check the port is free.
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
W=$(cd "$(dirname "$0")/../.." && pwd)
D=$(realpath -m "$1"); mkdir -p "$D"
WHICH=$2; PORT=30000
cd $W
log() { echo "$(date -u +%FT%TZ) [$WHICH] $*" | tee -a "$D/howto.log"; }
if bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then log "port $PORT in use, aborting"; exit 1; fi
for _ in $(seq 120); do
  GPU_ARG=(); [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU_ARG=(-i "$CUDA_VISIBLE_DEVICES")
  used=$(timeout 120 nvidia-smi "${GPU_ARG[@]}" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ -n "$used" ] && [ "$used" -lt 1024 ] && break; sleep 5
done
case $WHICH in
  glm) SERVED=glm-5.3-nvfp4
       CMD=(scripts/exec.sh env ROUTE=ours K=4 PREFIX_CACHE=aa-segment PORT=$PORT scripts/nv_glm53_tp8/launch.sh
            --reasoning-parser glm45 --served-model-name glm-5.3-nvfp4) ;;
  dp4) SERVED=glm-5.3
       CMD=(scripts/exec.sh env CUDA_VISIBLE_DEVICES=0,1,2,3 ROUTE=ours MAX_BS=32 OVERLAP_ARG= PORT=$PORT
            scripts/nv_glm53_dp4tp4/launch.sh) ;;
  k3)  SERVED=kimi-k3
       CMD=(scripts/exec.sh env ROUTE=ours MAX_BS=40 PORT=$PORT scripts/nv_kimik3_tp8dcp8ep8/launch.sh) ;;
esac
log "launch: ${CMD[*]}"
"${CMD[@]}" > "$D/$WHICH.server.log" 2>&1 &
SRV=$!
t0=$(date +%s)
until curl -sf -m 60 --noproxy '*' http://127.0.0.1:$PORT/health_generate >/dev/null; do
  if ! kill -0 $SRV 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 3600 ]; then
    log "server did not come up"; pkill -u "$(id -u)" -f "[s]glang.launch_server.*--port $PORT"; exit 1
  fi
  sleep 10
done
log "server up after $(( $(date +%s) - t0 )) s"
req() {   # $1 model name, $2 output file
  curl -s -m 600 --noproxy '*' -o "$2" -w '%{http_code}' http://127.0.0.1:$PORT/v1/chat/completions \
    -H 'Content-Type: application/json' -d '{
  "model": "'"$1"'",
  "messages": [{"role": "user", "content": "Explain speculative decoding in two sentences."}],
  "max_tokens": 4096, "temperature": 1.0, "top_p": 0.95}'
}
c1=$(req glm-5.3-nvfp4 "$D/$WHICH.curl_readme.json"); log "README curl (model glm-5.3-nvfp4): HTTP $c1"
c2=$(req "$SERVED" "$D/$WHICH.curl_served.json"); log "curl with served name $SERVED: HTTP $c2"
python3 - "$D/$WHICH.curl_served.json" <<'PY' | tee -a "$D/howto.log"
import json, sys
r = json.load(open(sys.argv[1]))
m = r['choices'][0]['message']
print('  finish', r['choices'][0]['finish_reason'], 'usage', r.get('usage'), '| content:', (m.get('content') or '')[:160].replace('\n', ' '))
PY
log "stop with: pkill -u \$(id -u) -f \"[s]glang.launch_server.*--port $PORT\""
pkill -u "$(id -u)" -f "[s]glang.launch_server.*--port $PORT"
for i in $(seq 60); do bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null || break; sleep 5; done
if bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then log "port still open after pkill"; else log "port $PORT free after pkill"; fi
for _ in $(seq 60); do kill -0 $SRV 2>/dev/null || break; sleep 5; done
kill -0 $SRV 2>/dev/null && { log "launcher still alive, killing"; kill $SRV; }
wait $SRV 2>/dev/null
log "done"
