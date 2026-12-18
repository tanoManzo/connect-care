#!/usr/bin/env bash
# Serve Llama-3.1-8B-Instruct with an OpenAI-compatible API (GPU host).
# Requires: pip install "vllm>=0.6.3" and access to the gated model (export HF_TOKEN=...).
set -euo pipefail

MODEL="${VLLM_MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
PORT="${VLLM_PORT:-8000}"

args=(serve "$MODEL"
  --host 0.0.0.0 --port "$PORT"
  --max-model-len "${VLLM_MAX_MODEL_LEN:-8192}"
  --gpu-memory-utilization "${VLLM_GPU_MEM:-0.85}"
  --dtype auto)
[[ -n "${VLLM_API_KEY:-}" ]] && args+=(--api-key "$VLLM_API_KEY")
[[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && echo "Using GPUs: $CUDA_VISIBLE_DEVICES"

exec vllm "${args[@]}"
