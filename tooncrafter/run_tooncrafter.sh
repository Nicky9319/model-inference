#!/usr/bin/env bash

set -euo pipefail

IMAGE="maximofn/tooncrafter:1.0.1"
CONTAINER_NAME="tooncrafter"
REMOTE_PORT="7860"

usage() {
  cat <<'EOF'
Usage:
  ./run_tooncrafter.sh run
  ./run_tooncrafter.sh tunnel <SSH_PORT> <VM_IP> [LOCAL_PORT]

Commands:
  run       Pull the image, start the container, and launch ToonCrafter.
  tunnel    Forward a local port to ToonCrafter on a Vast.ai VM.
EOF
}

run_tooncrafter() {
  echo "Pulling ${IMAGE}..."
  docker pull "${IMAGE}"

  if docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    if [ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")" != "true" ]; then
      echo "Starting existing container ${CONTAINER_NAME}..."
      docker start "${CONTAINER_NAME}" >/dev/null
    fi
  else
    echo "Creating container ${CONTAINER_NAME}..."
    docker run -d \
      --gpus all \
      --name "${CONTAINER_NAME}" \
      -p "${REMOTE_PORT}:${REMOTE_PORT}" \
      "${IMAGE}" \
      sleep infinity >/dev/null
  fi

  echo "Launching ToonCrafter inside ${CONTAINER_NAME}..."
  docker exec -it "${CONTAINER_NAME}" bash -lc '
    set -e
    cd /tooncrafter
    export GRADIO_SERVER_NAME=0.0.0.0
    export GRADIO_SERVER_PORT=7860
    export PYTHONUNBUFFERED=1
    nvidia-smi
    python3 -u gradio_app.py
  '
}

start_tunnel() {
  local ssh_port="$1"
  local vm_ip="$2"
  local local_port="${3:-7860}"

  exec ssh -i ~/.ssh/vastai_ed25519 \
    -p "${ssh_port}" \
    -L "${local_port}:127.0.0.1:${REMOTE_PORT}" \
    -N "root@${vm_ip}"
}

case "${1:-}" in
  run)
    run_tooncrafter
    ;;
  tunnel)
    if [ "$#" -lt 3 ] || [ "$#" -gt 4 ]; then
      usage >&2
      exit 1
    fi
    start_tunnel "$2" "$3" "${4:-7860}"
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
