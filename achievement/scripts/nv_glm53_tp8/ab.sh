#!/bin/bash
# usage: scripts/lock_run.sh out/port0523_bs1/lock.log scripts/nv_glm53_tp8/ab.sh out/port0523_bs1/r1
# One lock, the two SGLang 0.5.23 servers of scripts/nv_glm53_tp8/launch.sh in turn (ROUTES="ours stock"), each on the same
# greedy prompts (probe 300, 1k twice, 10k), ids and per-request times written under <dir>; then ours vs stock id
# comparisons. The server and the client both run inside the container (scripts/exec.sh), so the server's PID is
# the container's: it is written to <dir>/<route>.pid and killed by that exact PID, nothing else.
# PORT (31100), K (4), OUT (output tokens, 128), MML, OVERLAP_ARG, ROUTES.
set -u
DIR=$1; shift
mkdir -p "$DIR"
PORT=${PORT:-31100}
K=${K:-4}
OUT=${OUT:-128}
PROMPT_DIR=${PROMPT_DIR:-bench}
R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"

gen() {   # name, prompt file, output tokens, fallback prompt length
  scripts/exec.sh python3 scripts/gen.py --port "$PORT" --prompt "$2" --prompt-len "$4" --output "$3" \
    --out "$DIR/$1.json" | tee "$DIR/$1.gen.txt"
}

stop() {   # route
  local pid
  pid=$(cat "$DIR/$1.pid" 2>/dev/null) || return 0
  [ -n "$pid" ] && scripts/exec.sh kill "$pid" 2>/dev/null
  for _ in $(seq 1 60); do
    scripts/exec.sh kill -0 "$pid" 2>/dev/null || break
    sleep 2
  done
  sleep 20
}

run_one() {   # route
  local route=$1 rc=0
  rm -f "$DIR/$route.pid"
  scripts/exec.sh env ROUTE="$route" PORT="$PORT" K="$K" MML="${MML:-131072}" \
    ${OVERLAP_ARG+OVERLAP_ARG="$OVERLAP_ARG"} PREFIX_CACHE="${PREFIX_CACHE:-}" \
    GLM53_ROUTE_CHECK="${GLM53_ROUTE_CHECK:-1}" \
    bash -c "echo \$\$ > '$DIR/$route.pid'; exec scripts/nv_glm53_tp8/launch.sh" > "$DIR/$route.log" 2>&1 &
  if ! scripts/exec.sh python3 scripts/gen.py --port "$PORT" --prompt "$PROMPT_DIR/prompt-1k.json" --prompt-len 32 --wait 2400 --output 1 >/dev/null 2>&1; then
    echo "$route: server did not come up (see $DIR/$route.log)"; stop "$route"; return 1
  fi
  gen "$route-probe" "$PROMPT_DIR/probe.json" "$OUT" 300 || rc=1
  gen "$route-1k" "$PROMPT_DIR/prompt-1k.json" "$OUT" 1000 || rc=1
  gen "$route-1k-b" "$PROMPT_DIR/prompt-1k.json" "$OUT" 1000 || rc=1
  gen "$route-10k" "$PROMPT_DIR/prompt-10k.json" "$OUT" 10000 || rc=1
  stop "$route"
  return $rc
}

for route in ${ROUTES:-ours stock}; do
  run_one "$route" || echo "$route failed"
done
for p in probe 1k 10k; do
  [ -f "$DIR/ours-$p.json" ] && [ -f "$DIR/stock-$p.json" ] && {
    echo "== $p ours vs stock:"
    scripts/exec.sh python3 scripts/gen.py --compare "$DIR/stock-$p.json" "$DIR/ours-$p.json"; }
done
command grep -h "nv_glm53_tp8" "$DIR/ours.log" 2>/dev/null | sed 's/^\[[^]]*\] //' | sort -u | head -40
