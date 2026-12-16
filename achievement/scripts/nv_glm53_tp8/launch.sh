#!/bin/bash
# NV-GLM-5.3-TP8 on SGLang v0.5.23 (run it through scripts/exec.sh): batch 1, NextN MTP, the trtllm DSA KV layout --
# the flags the operators depend on are pinned here -- plus switches so the same script launches stock SGLang with
# identical flags:
# usage: MODEL_PATH=/path/to/GLM-5.3-NVFP4 ROUTE=ours|stock [K=4 PORT=30000 MML=131072 PREFIX_CACHE= OVERLAP_ARG=] \
#          scripts/nv_glm53_tp8/launch.sh [extra sglang args]
# Prerequisite: python3 -m pip install --no-deps --no-build-isolation -e . (registers the sglang.srt.plugins entry point)
set -e
R=$(cd "$(dirname "$0")/../.." && pwd)
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the GLM-5.3-NVFP4 checkpoint directory}
K=${K:-4}
ROUTE=${ROUTE:-ours}
case "${PREFIX_CACHE:-}" in
  "")         CACHE=(--disable-radix-cache) ;;
  aa-segment) CACHE=(--radix-cache-backend aa-segment) ;;
  stock)      CACHE=() ;;
  *) echo "PREFIX_CACHE=$PREFIX_CACHE?"; exit 2 ;;
esac
case "$ROUTE" in
  ours)  export SGLANG_EXTERNAL_MODEL_PACKAGE=${SGLANG_EXTERNAL_MODEL_PACKAGE:-nv_glm53_tp8.model}
         export SGLANG_PLUGINS=${SGLANG_PLUGINS:-nv_glm53_tp8}
         export PYTHONPATH="$R/models/sglang${PYTHONPATH:+:$PYTHONPATH}" ;;
  stock) unset SGLANG_EXTERNAL_MODEL_PACKAGE
         export SGLANG_PLUGINS=none
         if [ "${PREFIX_CACHE:-}" = aa-segment ]; then
           echo "PREFIX_CACHE=aa-segment needs ROUTE=ours" >&2; exit 2
         fi ;;
  *) echo "ROUTE=$ROUTE: ours or stock" >&2; exit 2 ;;
esac
exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" --tp 8 --trust-remote-code \
  --kv-cache-dtype fp8_e4m3 --dsa-prefill-backend trtllm --dsa-decode-backend trtllm \
  --max-running-requests 1 --cuda-graph-bs-decode 1 "${CACHE[@]}" \
  --disable-shared-experts-fusion \
  --speculative-algorithm NEXTN --speculative-num-steps "$K" --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens $((K + 1)) \
  --context-length "${MML:-131072}" --chunked-prefill-size 16384 \
  ${OVERLAP_ARG-} \
  --port "${PORT:-30000}" "$@"
