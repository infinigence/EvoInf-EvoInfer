#!/bin/bash
# usage: MODEL_PATH=/path/to/Kimi-K3 DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark ROUTE=ours|stock \
#          scripts/nv_kimik3_tp8dcp8ep8/launch.sh [extra sglang args]
# Prerequisite: python3 -m pip install --no-deps --no-build-isolation -e . (registers the sglang.srt.plugins entry point)
# Kimi-K3 TP8 + DCP8 + EP8 on SGLang v0.5.23, with ROUTE / OVERLAP_ARG / GRAMMAR_ARG:
#   ROUTE=ours   (default) this checkout's nv_kimik3_tp8dcp8ep8 model classes (SGLANG_EXTERNAL_MODEL_PACKAGE=nv_kimik3_tp8dcp8ep8.model):
#                the route's forward for every mode, the operators on the verify, the k3dspark round on the draft;
#                K3_FUSED=0 keeps the classes but runs SGLang's forward everywhere. SGLANG_PLUGINS=nv_kimik3_tp8dcp8ep8
#                (the whitelist keeps other installed plugins out)
#   ROUTE=stock  native SGLang 0.5.23: no plugin (SGLANG_PLUGINS=none), SGLang's model classes
#   OVERLAP_ARG  unset: SGLang's overlap scheduler (its default); OVERLAP_ARG=--disable-overlap-schedule turns it off
#   GRAMMAR_ARG  unset: --grammar-backend xgrammar; GRAMMAR_ARG= (empty): no grammar backend flag
#   PORT (30000), MML (context, 131072), MAX_BS (40: --max-running-requests = --cuda-graph-max-bs-decode)
# A fake-PD decode node: append --disaggregation-mode decode --disaggregation-transfer-backend fake (K3_WLAYOUT auto
# then re-lays the k3layer experts in SGLang's storage and the operators serve every verify width, K3_MIN_BS 1).
# Backends are 0.5.23's own defaults (cutedsl_mla decode / trtllm_mla prefill / nv_cutedsl KDA verify / trtllm_mha
# draft). Autotune skip, mem fraction and the KDA state pool are set below.
set -euo pipefail
ROUTE=${ROUTE:-ours}
MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the Kimi-K3 checkpoint directory}
DRAFT_MODEL_PATH=${DRAFT_MODEL_PATH:?set DRAFT_MODEL_PATH to the Kimi-K3-DSpark checkpoint directory}
PORT=${PORT:-30000}
MML=${MML:-131072}
MAX_BS=${MAX_BS:-40}
KDA_CACHED_STATES=${KDA_CACHED_STATES:-100}
MAMBA_PATH_CAP=${MAMBA_PATH_CAP:-2}
MAMBA_SLOTS=${MAMBA_SLOTS:-$(( MAX_BS * 5 + 16 + KDA_CACHED_STATES ))}   # the whole KDA state pool (overrides the sum)
OVERLAP_ARG=${OVERLAP_ARG-}
GRAMMAR_ARG=${GRAMMAR_ARG---grammar-backend xgrammar}
case "$ROUTE" in
  ours)  export SGLANG_EXTERNAL_MODEL_PACKAGE=nv_kimik3_tp8dcp8ep8.model SGLANG_PLUGINS=${SGLANG_PLUGINS:-nv_kimik3_tp8dcp8ep8}
         R=$(cd "$(dirname "$0")/../.." && pwd); export PYTHONPATH="$R/models/sglang${PYTHONPATH:+:$PYTHONPATH}" ;;
  stock) export SGLANG_PLUGINS=none; unset SGLANG_EXTERNAL_MODEL_PACKAGE ;;
  *) echo "ROUTE=$ROUTE: ours or stock" >&2; exit 2 ;;
esac
export SGLANG_RAGGED_VERIFY_MODE=static          # Kimi-K3 DCP + DSPARK requires it (arg_groups/overrides.py)
python3 -c 'import sglang, importlib.util as u; s = u.find_spec("nv_kimik3_tp8dcp8ep8")
print("launch: ROUTE='"$ROUTE"' sglang", sglang.__version__, sglang.__file__, "| nv_kimik3_tp8dcp8ep8", s and s.origin)'
# shellcheck disable=SC2086  # OVERLAP_ARG / GRAMMAR_ARG are flag lists
exec python3 -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name kimi-k3 \
  --load-format fastsafetensors \
  --model-loader-extra-config '{"enable_gds": false}' \
  --trust-remote-code \
  --host 127.0.0.1 --port "$PORT" \
  --tp-size 8 --dcp-size 8 --ep-size 8 \
  --context-length "$MML" \
  --page-size 64 \
  --kv-cache-dtype fp8_e4m3 \
  --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static "${MEM_FRACTION:-0.89}" \
  --mamba-full-memory-ratio 0.01 \
  --max-mamba-cache-size "$MAMBA_SLOTS" \
  --mamba-max-states-per-path "$MAMBA_PATH_CAP" \
  --max-running-requests "$MAX_BS" \
  --cuda-graph-max-bs-decode "$MAX_BS" \
  --reasoning-parser kimi_k3 \
  --tool-call-parser kimi_k3 \
  $GRAMMAR_ARG \
  --enable-strict-thinking \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
  --speculative-dspark-block-size 7 \
  --enable-linear-replayssm-spec \
  --flashinfer-autotune-skip-ops flashinfer::trtllm_fp4_block_scale_moe \
  --watchdog-timeout 1800 \
  --decode-log-interval 10 \
  --random-seed 20261017 \
  $OVERLAP_ARG \
  "$@"
