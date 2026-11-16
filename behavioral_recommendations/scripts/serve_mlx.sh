#!/usr/bin/env bash
# Local development on Apple Silicon (no NVIDIA GPU -> no vLLM): serve Llama-3.1-8B-Instruct (4-bit MLX)
# with an OpenAI-compatible API. Requires: pip install mlx-lm
# Then start the app with:
#   VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_MODEL=mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
#   LLM_STRUCTURED_OUTPUT=none LLM_TIMEOUT=180 ./scripts/run_app.sh
set -euo pipefail
exec python -m mlx_lm server \
  --model "${MLX_MODEL:-mlx-community/Meta-Llama-3.1-8B-Instruct-4bit}" \
  --host 127.0.0.1 --port "${MLX_PORT:-8000}"
