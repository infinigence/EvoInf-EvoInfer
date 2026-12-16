#!/bin/bash
# out/final1114/gpqa/gpqa.sh <name>  (run under scripts/lock_run.sh / scripts/lock4_run.sh)
# 2026-11-14 task A accuracy: GPQA-Diamond, 128k context, max effort, T=1.0 top_p=0.95, ROUNDS rounds, overlap schedule
# ON, everything on SGLang 0.5.23 (this checkout).
#   MODEL=dp4 : GLM DP4TP4 EAGLE 5/1/6, MAX_BS 32/rank, conc 128, 4 GPUs. ROUTE=ours|stock (scripts/nv_glm53_dp4tp4/launch.sh)
#   MODEL=k3  : TP8 DCP8 EP8 DSPARK 7, MAX_BS 40, conc 40, 8 GPUs. ROUTE=ours|stock (scripts/nv_kimik3_tp8dcp8ep8/launch.sh)
#   MODEL=bs1 : GLM TP8 bs1 MTP, conc 1, 8 GPUs. ROUTE=ours|stock (scripts/nv_glm53_tp8/launch.sh)
# GRAMMAR_ARG= : no grammar backend (0.5.23 overlap+EAGLE+grammar barrier deadlock; GPQA uses no constrained decoding).
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
W=$(cd "$(dirname "$0")/../.." && pwd)
DIR=$(realpath -m "$1"); NAME=$2; mkdir -p "$DIR"
MODEL=${MODEL:?}; ROUTE=${ROUTE:-ours}; ROUNDS=${ROUNDS:-3}
CTX=131072; MAXTOK=126976
XENV=${XENV:-}
case $MODEL in
  dp4) MAX_BS=32; CONC=128; PORT=${PORT:-30850}; NCCL=${NCCL:-47250}; GPQA=scripts/gpqa.py
       SLAUNCH="scripts/nv_glm53_dp4tp4/launch.sh --nccl-port $NCCL" ;;
  k3)  MAX_BS=40; CONC=40; PORT=${PORT:-30860}; GPQA="scripts/gpqa.py --model kimi-k3"
       SLAUNCH="scripts/nv_kimik3_tp8dcp8ep8/launch.sh" ;;
  bs1) MAX_BS=1; CONC=${CONC:-1}; PORT=${PORT:-30870}; GPQA=scripts/gpqa.py
       SLAUNCH="scripts/nv_glm53_tp8/launch.sh" ;;
esac
SEXEC=$W/scripts/exec.sh
cd $W
{ echo "MODEL=$MODEL ROUTE=$ROUTE sglang-all-plugin-0523 $(git rev-parse --short HEAD) XENV=$XENV"
  git status --porcelain | command grep -v "^?? out/"
  echo "CTX=$CTX MAX_BS=$MAX_BS CONC=$CONC max_tokens=$MAXTOK effort=max T=1.0 top_p=0.95 rounds=$ROUNDS overlap=on grammar=none"; } > "$DIR/$NAME.git.txt"
if bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; then echo "$(date -u +%FT%TZ) port $PORT in use, aborting"; exit 1; fi
for _ in $(seq 120); do
  used=$(timeout 120 nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ -n "$used" ] && [ "$used" -lt 1024 ] && break
  echo "$(date -u +%FT%TZ) waiting for the GPUs to empty (max used ${used:-?} MiB)"; sleep 5
done
echo "$(date -u +%FT%TZ) launch $NAME on GPUs ${CUDA_VISIBLE_DEVICES} ($MODEL ROUTE=$ROUTE)"
$SEXEC env PORT=$PORT MAX_BS=$MAX_BS MML=$CTX ROUTE=$ROUTE OVERLAP_ARG= GRAMMAR_ARG= $XENV $SLAUNCH --enable-metrics > "$DIR/$NAME.server.log" 2>&1 &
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
echo "$(date -u +%FT%TZ) server up after $(( $(date +%s) - t0 )) s; GPQA start"
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PORT/server_info" > "$DIR/$NAME.info.pre.json" || true
$SEXEC python3 $GPQA --port $PORT --out "$DIR/$NAME.gpqa.jsonl" --concurrency $CONC --effort max \
  --temperature 1.0 --top-p 0.95 --rounds $ROUNDS --max-tokens $MAXTOK > "$DIR/$NAME.gpqa.log" 2>&1
rc=$?
echo "$(date -u +%FT%TZ) GPQA rc=$rc: $(tail -n 2 "$DIR/$NAME.gpqa.log" | tr '\n' ' ')"
curl -sf -m 600 --noproxy '*' "http://127.0.0.1:$PORT/server_info" > "$DIR/$NAME.info.post.json" || true
stop
echo "$(date -u +%FT%TZ) done"
exit $rc
