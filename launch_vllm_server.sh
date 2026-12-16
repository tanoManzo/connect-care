#!/bin/bash

uv run vllm serve \
    --model cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit \
    --host "${VLLM_HOST:-0.0.0.0}" \
    --port 3960 \
    --max-model-len 32768 \
    --kv-cache-dtype fp8 \
    --language-model-only \
    --max-num-seqs 4 \
    --speculative-config '{"method": "ngram", "num_speculative_tokens": 10, "prompt_lookup_max": 6, "prompt_lookup_min": 2}' \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.95}"