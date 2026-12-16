#!/bin/bash
# usage: MODEL_PATH=/path/to/GLM-5.3-NVFP4 ROUTE=ours|stock [MAX_BS=32 PORT=30000 MML=131072 OVERLAP_ARG= GRAMMAR_ARG=] \
#          scripts/nv_glm53_dp4tp4/launch.sh [extra sglang args]
# NV-GLM-5.3-DP4TP4 on SGLang 0.5.23 (the plugin runs on 0.5.23 only).
#   ROUTE=ours   (default) our model classes (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_dp4tp4.model): the route's forward
#                for every mode; GLM53_FUSED=0 keeps the classes but runs SGLang's forward everywhere
#   ROUTE=stock  stock SGLang 0.5.23: SGLang's model classes
# Both keep the container's plugins out (SGLANG_PLUGINS=none: no plugin entry point; this plugin needs none).
# GLM-5.3-NVFP4 at TP4 / DP4 with DP attention, EAGLE (NextN) 5 steps / topk 1 / 6 draft tokens, fp8 KV, page 64, the
# flashmla_kv DSA backends: the production decode node's flags (the sidecar launch) on one node of four GPUs, without
# PD disaggregation (this server prefills too, so real prompts run end to end), the sidecar, the IB / NUMA / multi-node
# flags, --enable-cp-kv-dedup and --prefill-round-robin-balance (deprecated, a no-op).
# PORT (30000), MML (context, 131072), MAX_BS (per DP rank: --cuda-graph-max-bs; max running = 4 x MAX_BS; 32).
set -euo pipefail
# GRAMMAR_ARG (2026-11-11): unset = --grammar-backend xgrammar; GRAMMAR_ARG= (empty) runs without a grammar backend
# (0.5.23 PD-decode + overlap + EAGLE + grammar deadlocks in run_eagle_verify's grammar barrier, hang5)
# OVERLAP_ARG (2026-11-11): unset = --disable-overlap-schedule (the DP4 default, user 2026-11-04); OVERLAP_ARG= (empty)
# runs SGLang's overlap scheduler
ROUTE=${ROUTE:-ours}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the GLM-5.3-NVFP4 checkpoint directory}
PORT=${PORT:-30000}
MML=${MML:-131072}
MAX_BS=${MAX_BS:-32}
# --disable-prefill-cuda-graph unless PREFILL_GRAPH=1: with the breakable prefill graph stock SGLang crashes on the
# first multi-request prefill (flash_mla_with_kvcache in DSA forward_extend: "num_splits must have shape (b+1)",
# out/check/r1/stock.server.log); a decode node never prefills, its decode / verify graphs are unaffected.
PREFILL=(--disable-prefill-cuda-graph)
[ "${PREFILL_GRAPH:-0}" = 1 ] && PREFILL=()
export SGLANG_PLUGINS=none
case "$ROUTE" in
  ours)  export SGLANG_EXTERNAL_MODEL_PACKAGE=nv_glm53_dp4tp4.model
         R=$(cd "$(dirname "$0")/../.." && pwd)
         export PYTHONPATH="$R/models/sglang${PYTHONPATH:+:$PYTHONPATH}" ;;
  stock) unset SGLANG_EXTERNAL_MODEL_PACKAGE ;;
  *) echo "ROUTE=$ROUTE: ours or stock" >&2; exit 2 ;;
esac
exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
  --served-model-name glm-5.3 \
  --enable-cache-report \
  --trust-remote-code \
  --host 127.0.0.1 --port "$PORT" \
  --watchdog-timeout 1800 \
  --decode-log-interval 10 \
  --tp-size 4 --dp-size 4 --enable-dp-attention \
  --load-balance-method total_requests \
  --context-length "$MML" \
  --page-size 64 \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static "${MEM_FRACTION:-0.90}" \
  --max-running-requests $(( 4 * MAX_BS )) \
  --cuda-graph-max-bs-decode "$MAX_BS" \
  --dsa-prefill-backend flashmla_kv \
  --dsa-decode-backend flashmla_kv \
  --moe-dense-tp-size 1 \
  --enable-dp-lm-head \
  --tokenizer-worker-num 4 \
  ${OVERLAP_ARG---disable-overlap-schedule} \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --allow-auto-truncate \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  ${GRAMMAR_ARG---grammar-backend xgrammar} \
  --enable-strict-thinking \
  --random-seed 20261023 \
  "${PREFILL[@]}" \
  "$@"
