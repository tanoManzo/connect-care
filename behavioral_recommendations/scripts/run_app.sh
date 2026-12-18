#!/usr/bin/env bash
# Start the Gradio UI + API. Point it at the vLLM server with VLLM_BASE_URL.
set -euo pipefail
cd "$(dirname "$0")/.."
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:8000/v1}"
export VLLM_MODEL="${VLLM_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-7860}"
exec python app.py
