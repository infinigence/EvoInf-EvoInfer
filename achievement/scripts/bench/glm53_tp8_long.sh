#!/bin/bash
# scripts/bench/glm53_tp8_long.sh <dir>   (host, under scripts/lock_run.sh: 8 GPUs)
# 2026-12-08: NV-GLM-5.3-TP8 single prompts at long context, ours vs stock with identical flags (scripts/nv_glm53_tp8/launch.sh),
# greedy, k = 4, ignore_eos, OUT output tokens, ms / round = decode_ms / spec_verify_ct (the README's single-prompt
# definition, scripts/nv_glm53_tp8/ab.sh's method). Two server configs per route:
#   c128k  the default --context-length 131072 (attn_full's contiguous plan): 1k (same-session reference), 100k x 2
#   c1m    --context-length 1048576 --max-total-tokens 3670016 (attn_full_1m, rank-sliced indexer past 128k):
#          1k, 100k, 1M (1,000,000 prompt tokens)
# Radix cache off (PREFIX_CACHE unset), so every request prefills in full. Overlap scheduler on (launcher default).
# Each server is started in the container with its PID written to <dir>/<route>-<cfg>.pid and stopped by that PID.
set -u
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:${PATH:-}"
W=$(cd "$(dirname "$0")/../.." && pwd)
DIR=$(realpath -m "$1"); mkdir -p "$DIR"
PORT=${PORT:-31400}; K=${K:-4}; OUT=${OUT:-512}
PROMPT_DIR=${PROMPT_DIR:-bench}
ROUTES=${ROUTES:-ours stock}; CFGS=${CFGS:-c128k c1m}
cd $W
X=scripts/exec.sh
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$DIR/long.log"; }
{ echo "branch sglang-all-plugin-0523 $(git rev-parse --short HEAD)"; git status --porcelain | command grep -v "^?? out/"
  echo "K=$K OUT=$OUT ROUTES=$ROUTES CFGS=$CFGS greedy ignore_eos, radix off, overlap on"; } > "$DIR/long.git.txt"

gen() {   # name, prompt file, fallback prompt length
  log "gen $1 ($2, $OUT out)"
  $X python3 scripts/gen.py --port "$PORT" --prompt "$2" --prompt-len "$3" --output "$OUT" --out "$DIR/$1.json" > "$DIR/$1.gen.txt" 2>&1
  local rc=$?; log "gen $1 rc=$rc: $(tail -n 1 "$DIR/$1.gen.txt")"; return $rc
}
stop() {   # tag
  local pid; pid=$(cat "$DIR/$1.pid" 2>/dev/null) || return 0
  [ -n "$pid" ] && $X kill "$pid" 2>/dev/null
  for _ in $(seq 1 90); do $X kill -0 "$pid" 2>/dev/null || break; sleep 2; done
  $X kill -9 "$pid" 2>/dev/null
  sleep 20
}
run() {   # route cfg
  local route=$1 cfg=$2 tag="$1-$2" mml extra=() rc=0
  case $cfg in
    c128k) mml=131072 ;;
    c1m)   mml=1048576; extra=(--max-total-tokens 3670016) ;;
  esac
  for _ in $(seq 120); do
    used=$(timeout 120 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ -n "$used" ] && [ "$used" -lt 1024 ] && break; sleep 5
  done
  log "launch $tag (MML=$mml ${extra[*]})"
  rm -f "$DIR/$tag.pid"
  $X env ROUTE="$route" PORT="$PORT" K="$K" MML="$mml" GLM53_ROUTE_CHECK=1 \
    bash -c "echo \$\$ > '$DIR/$tag.pid'; exec scripts/nv_glm53_tp8/launch.sh ${extra[*]}" > "$DIR/$tag.server.log" 2>&1 &
  local t0; t0=$(date +%s)
  if ! $X python3 scripts/gen.py --port "$PORT" --prompt "$PROMPT_DIR/prompt-1k.json" --prompt-len 32 --wait 3000 --output 1 >/dev/null 2>&1; then
    log "$tag: server did not come up"; stop "$tag"; return 1
  fi
  log "$tag up after $(( $(date +%s) - t0 )) s"
  gen "$tag-probe" "$PROMPT_DIR/probe.json" 300 || rc=1
  case $cfg in
    c128k) gen "$tag-1k" "$PROMPT_DIR/prompt-1k.json" 1000 || rc=1
           gen "$tag-100k" "$PROMPT_DIR/p53-100k.json" 100000 || rc=1
           gen "$tag-100k-b" "$PROMPT_DIR/p53-100k.json" 100000 || rc=1 ;;
    c1m)   gen "$tag-1k" "$PROMPT_DIR/prompt-1k.json" 1000 || rc=1
           gen "$tag-100k" "$PROMPT_DIR/p53-100k.json" 100000 || rc=1
           gen "$tag-1m" "$PROMPT_DIR/p53-1m.json" 1000000 || rc=1 ;;
  esac
  stop "$tag"
  log "done $tag rc=$rc"
  return $rc
}
for cfg in $CFGS; do
  for route in $ROUTES; do run "$route" "$cfg" || log "$route-$cfg failed"; done
done
log "all done"
