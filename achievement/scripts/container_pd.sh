#!/bin/bash
# usage (host): IMAGE=<sglang-or-cuda-image> [VENV=<host-sglang-venv-path>] [NAME=evoinf-evoinfer-sglang-pd] \
#               [CONTAINER_HOME=...] [DOCKER_MOUNTS="-v /models:/models:ro"] scripts/container_pd.sh
# Sibling of scripts/container.sh that also maps host RDMA devices (/dev/infiniband) and raises memlock
# so mooncake's transfer engine can use RDMA HCAs for GPU-to-GPU KV transfer. VENV is optional for self-contained images.
set -euo pipefail
NAME=${NAME:-evoinf-evoinfer-sglang-pd}
IMAGE=${IMAGE:?set IMAGE to your SGLang or CUDA/Python Docker image}
VENV=${VENV:-}
CONTAINER_HOME=${CONTAINER_HOME:-$HOME/.cache/evoinf-evoinfer-home}
mkdir -p "$CONTAINER_HOME"
if docker inspect "$NAME" >/dev/null 2>&1; then
  echo "$NAME exists; remove it first (docker rm -f $NAME) to recreate"; exit 1
fi
VENV_ARGS=()
if [ -n "$VENV" ]; then
  VENV_ARGS=(
    -v "$VENV:$VENV"
    -e VIRTUAL_ENV="$VENV"
    -e PATH="$VENV/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  )
fi
PROXY_ARGS=()
for v in http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY; do
  [ -n "${!v:-}" ] && PROXY_ARGS+=(-e "$v=${!v}")
done
# shellcheck disable=SC2086
docker run -d --name "$NAME" --gpus all --net=host --ipc=host --pid=host \
  --user "$(id -u):$(id -g)" \
  --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  ${VENV_ARGS[@]+"${VENV_ARGS[@]}"} -v "$CONTAINER_HOME:$CONTAINER_HOME" ${DOCKER_MOUNTS:-} \
  -e HOME="$CONTAINER_HOME" -e USER="${USER:-$(id -un)}" -e LOGNAME="${LOGNAME:-$(id -un)}" \
  -e PYTHONPATH= \
  ${PROXY_ARGS[@]+"${PROXY_ARGS[@]}"} \
  -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  --entrypoint sleep "$IMAGE" infinity
docker exec "$NAME" python3 -c "import sglang, flashinfer; print('sglang', sglang.__version__, 'flashinfer', flashinfer.__version__)"
