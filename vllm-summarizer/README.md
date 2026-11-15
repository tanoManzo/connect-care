# vLLM Gradio Dashboards

Local text summarization and food-image analysis UIs powered by Gradio and Hugging Face models served through vLLM's OpenAI-compatible API.

## Requirements

- Linux
- Python 3.10-3.12
- An NVIDIA GPU supported by vLLM, with recent drivers
- Enough GPU memory for the selected model

The summarizer defaults to [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
The food dashboard uses [`Qwen/Qwen2.5-VL-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), a vision-language model that accepts photos, unlike the text-only summarization model. Hugging Face downloads models automatically on first launch; the vision model needs several GB of download space and substantially more GPU memory than the text model.

## Install

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then install the project dependencies:

```bash
uv sync
```

Run the commands below from the `vllm-summarizer/` directory.

## Food Dashboard

Upload or paste a dish photo to see the likely dish, food category, dietary
appearance, and a table of visible ingredients grouped as vegetables, fruit,
grains, legumes, meat, seafood, eggs, dairy, nuts and seeds, or other. Ambiguous
ingredients are marked uncertain. These are visual estimates, not verified
ingredient lists or allergy/dietary advice. No nutrition estimates are made.

Start the vision model server in one terminal:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 uv run vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
	--host 127.0.0.1 --port 8001 --api-key not-needed \
	--gpu-memory-utilization 0.65 --enforce-eager \
	--max-model-len 4096 --max-num-seqs 1 \
	--limit-mm-per-prompt '{"image": 1, "video": 0}' \
	--mm-processor-kwargs '{"max_pixels": 1003520}'
```

Separate ports do not isolate GPU memory. On the 20 GB RTX 4000 Ada, the commands
here budget 25% for the text model and 65% for vision, with eager execution and
low concurrency to reduce memory use. Start the text server first and wait for
it to finish loading before starting vision. These budgets are hardware-specific;
smaller GPUs may need to run only one model at a time.

If an existing text server was started with vLLM's default memory allocation,
stop it in its original terminal with Ctrl+C and restart it using the text command
below before starting vision. Wait for each server to report that application
startup is complete; starting Gradio alone does not start a model server.

Start the food dashboard in another terminal:

```bash
uv run python food_app.py
```

Open the local URL printed by Gradio. It chooses the first available port
starting at 7860. To pin a different port, use
`GRADIO_SERVER_PORT=7862 uv run python food_app.py`.

Food configuration is independent of the summarizer:

| Variable | Default |
| --- | --- |
| `FOOD_MODEL_NAME` | `Qwen/Qwen2.5-VL-3B-Instruct` |
| `FOOD_VLLM_BASE_URL` | `http://127.0.0.1:8001/v1` |
| `GRADIO_SERVER_NAME` | `127.0.0.1` |
| `GRADIO_SERVER_PORT` | First available port starting at 7860 |

For another vision model, set `FOOD_MODEL_NAME` to the exact name served by vLLM
and `FOOD_VLLM_BASE_URL` to its `/v1` endpoint. Photos are resized to fit within
1280 by 1280 pixels without changing aspect ratio, then sent to that endpoint
as PNG data. With the default localhost endpoint, inference stays local.

### Example Photos

The dashboard includes three clickable examples, downloaded locally into
`examples/`. Selecting a thumbnail loads it into the dish photo field; use
**Analyze dish** to send it to your vLLM vision server.

Photos are from [Unsplash](https://unsplash.com), used under the
[Unsplash License](https://unsplash.com/license). Original image sources:

| Local file | Dish | Source |
| --- | --- | --- |
| `examples/salad.jpg` | Vegetable salad | [Original photo](https://images.unsplash.com/photo-1512621776951-a57141f2eefd) |
| `examples/pizza.jpg` | Pizza | [Original photo](https://images.unsplash.com/photo-1513104890138-7c749659a591) |
| `examples/salmon.jpg` | Salmon plate | [Original photo](https://images.unsplash.com/photo-1467003909585-2f8a72700288) |

## Text Summarizer

Start the model server in one terminal:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 uv run vllm serve Qwen/Qwen2.5-1.5B-Instruct \
	--host 127.0.0.1 --port 8000 --api-key not-needed \
	--gpu-memory-utilization 0.25 --max-num-seqs 2 --enforce-eager
```

Start Gradio in another terminal:

```bash
uv run python app.py
```

Open the `Running on local URL` printed by Gradio. It uses port `7860` when
available and automatically selects another available port when it is in use.

Keep the vLLM server running at `http://127.0.0.1:8000/v1` while using the
summarizer. If it uses another address, set `VLLM_BASE_URL` to that server's
`/v1` endpoint in the Gradio terminal.

## Configuration

Use another compatible Hugging Face model by setting the same model name for both processes:

```bash
export MODEL_NAME="mistralai/Mistral-7B-Instruct-v0.3"
VLLM_USE_FLASHINFER_SAMPLER=0 uv run vllm serve "$MODEL_NAME" --api-key not-needed
```

In the Gradio terminal:

```bash
export MODEL_NAME="mistralai/Mistral-7B-Instruct-v0.3"
uv run python app.py
```

The app also supports `VLLM_BASE_URL`, `GRADIO_SERVER_NAME`, and `GRADIO_SERVER_PORT` environment variables.

## Tests

```bash
uv run --group dev pytest -q
```

Tests mock the model API, so they do not require a GPU or downloaded model weights.
