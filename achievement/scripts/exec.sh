#!/bin/bash
# usage: [CONTAINER=evoinf-evoinfer-sglang] scripts/exec.sh <command...>
# Run a command in the SGLang 0.5.23 container (created by scripts/container.sh), with workdir = this checkout
# and PYTHONPATH pointing at models/sglang and the checkout root.
R=$(cd "$(dirname "$0")/.." && pwd)
CONTAINER=${CONTAINER:-evoinf-evoinfer-sglang}
ENV_ARGS=()
for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY MODEL_PATH DRAFT_MODEL_PATH GLM53_MODEL_PATH K3_MODEL_PATH GPQA_DATA SHAREGPT PROMPT_DIR HF_HUB_OFFLINE; do
  [ -n "${!v:-}" ] && ENV_ARGS+=(-e "$v=${!v}")
done
exec docker exec -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  -e PYTHONPATH="$R/models/sglang:$R" -w "$R" \
  "${ENV_ARGS[@]}" \
  "$CONTAINER" "$@"
