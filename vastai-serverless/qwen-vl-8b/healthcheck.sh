#!/usr/bin/env bash
set -euo pipefail

echo "========================================"
echo "GPU INFORMATION"
echo "========================================"
nvidia-smi

echo ""
echo "========================================"
echo "MODEL CONFIGURATION"
echo "========================================"
echo "Model: ${MODEL_NAME:-not configured}"
echo "Server: ${BASE_URL}"
echo "Arguments: ${VLLM_ARGS:-not configured}"

echo ""
echo "========================================"
echo "PYWORKER / MODEL READINESS CHECK"
echo "========================================"
if grep --quiet "Application startup complete\." "${MODEL_LOG:-/tmp/qwen-vllm.log}" 2>/dev/null; then
    echo "Qwen model and PyWorker reported ready"
else
    echo "Qwen model or PyWorker is unavailable"
    echo ""
    echo "Recent worker logs:"
    tail -n 100 "${MODEL_LOG:-/tmp/qwen-vllm.log}" 2>/dev/null || true
    exit 1
fi
echo ""
