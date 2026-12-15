#!/usr/bin/env bash
# ==============================================================================
# AI4Industry Challenge 2026 — Hibiscus Company (All-in-One Single Container)
# Runs both internal vLLM (127.0.0.1:8001) and FastAPI RAG Cockpit (0.0.0.0:8000)
# inside ONE single Docker service & image as requested by BTC.
# ==============================================================================
set -euo pipefail

LLM_MODEL="${LLM_MODEL:-Qwen/Qwen3-4B}"
VLLM_PORT="${VLLM_PORT:-8001}"
APP_PORT="${PORT:-8000}"
VLLM_API_KEY="${VLLM_API_KEY:-offline-local-key}"
VLLM_GPU_MEM="${VLLM_GPU_MEMORY_UTILIZATION:-0.68}"
VLLM_MAX_LEN="${VLLM_MAX_MODEL_LEN:-8192}"

export VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:${VLLM_PORT}/v1}"
export VLLM_API_KEY

# Auto-detect NVIDIA GPU compute capability so the container runs seamlessly on L40S, L4, A100, A40, 4090, or T4
SM_CAP=$(python3 -c "import torch; c=torch.cuda.get_device_capability() if torch.cuda.is_available() else (0,0); print(c[0]*10+c[1])" 2>/dev/null || echo "0")
if [ "${SM_CAP}" -ge 89 ]; then
  DTYPE_FLAGS=(--dtype bfloat16 --kv-cache-dtype fp8)
elif [ "${SM_CAP}" -ge 80 ]; then
  DTYPE_FLAGS=(--dtype bfloat16)
else
  DTYPE_FLAGS=(--dtype half --enforce-eager)
fi

echo "================================================================="
echo " AI4Industry 2026 — Hibiscus Company (Single-Container Edition)"
echo " Model: ${LLM_MODEL} | GPU SM=${SM_CAP} | Flags: ${DTYPE_FLAGS[*]}"
echo " Internal vLLM: 127.0.0.1:${VLLM_PORT} | Web UI/API: 0.0.0.0:${APP_PORT}"
echo "================================================================="

# 1. Start internal vLLM server on localhost:8001
python3 -m vllm.entrypoints.openai.api_server \
  --model "${LLM_MODEL}" \
  "${DTYPE_FLAGS[@]}" \
  --guided-decoding-backend xgrammar \
  --max-model-len "${VLLM_MAX_LEN}" \
  --gpu-memory-utilization "${VLLM_GPU_MEM}" \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --api-key "${VLLM_API_KEY}" \
  --served-model-name "${LLM_MODEL}" \
  --host 127.0.0.1 \
  --port "${VLLM_PORT}" &
VLLM_PID=$!

# 2. Start FastAPI RAG + Single-Page Match Cockpit on 0.0.0.0:8000
uvicorn src.app:app --host 0.0.0.0 --port "${APP_PORT}" --workers 1 &
APP_PID=$!

cleanup() {
  echo "[entrypoint] Shutting down gracefully..."
  kill -TERM "${APP_PID}" "${VLLM_PID}" 2>/dev/null || true
  wait "${APP_PID}" "${VLLM_PID}" 2>/dev/null || true
}
trap cleanup SIGTERM SIGINT

wait -n "${VLLM_PID}" "${APP_PID}"
EXIT_CODE=$?
echo "[entrypoint] Process exited with status ${EXIT_CODE}; stopping container..."
cleanup
exit "${EXIT_CODE}"
