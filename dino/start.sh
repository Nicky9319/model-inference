#!/bin/sh
# The DINO page on http://127.0.0.1:8088: CPU runs in Docker, GPU runs on Modal.
set -e
cd "$(dirname "$0")"
(cd cpu && docker compose up -d --build)
cd web
export MODAL_ENVIRONMENT="${MODAL_ENVIRONMENT:-paarth-rabbitlabs}"
exec "${PYTHON:-/home/paarth/workspace/rabbit-labs/.venv/bin/python}" -u ui.py
