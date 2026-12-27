#!/bin/sh
# The SAM page on http://127.0.0.1:8090: CPU runs in Docker, GPU runs on Modal.
set -e
cd "$(dirname "$0")"
# HF_TOKEN for SAM 3 may live in sam/.env (not in git), as a line HF_TOKEN=hf_...
if [ -f .env ]; then set -a; . ./.env; set +a; fi
(cd cpu && docker compose up -d --build)
cd web
export MODAL_ENVIRONMENT="${MODAL_ENVIRONMENT:-paarth-rabbitlabs}"
exec "${PYTHON:-/home/paarth/workspace/rabbit-labs/.venv/bin/python}" -u ui.py
