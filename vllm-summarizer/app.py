import os

import gradio as gr
from openai import OpenAI

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")

LENGTH_GUIDANCE = {
    "Short": ("Use 2-3 sentences and retain only the central point.", 160),
    "Medium": ("Use one concise paragraph covering the main ideas.", 300),
    "Detailed": ("Use several concise paragraphs or bullets covering all key ideas.", 600),
}


def summarize(text: str, length: str, temperature: float) -> str:
    text = text.strip()
    if not text:
        raise gr.Error("Enter some text to summarize.")

    guidance, max_tokens = LENGTH_GUIDANCE[length]
    client = OpenAI(base_url=VLLM_BASE_URL, api_key="not-needed")

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise summarization assistant. Preserve facts, names, "
                        "numbers, and the source language. Do not add information."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{guidance}\n\nText to summarize:\n{text}",
                },
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as error:
        raise gr.Error(
            "Could not reach the vLLM server. Start the server first and make sure "
            f"VLLM_BASE_URL matches the OpenAI-compatible endpoint ({VLLM_BASE_URL}).\n\n"
            "Example:\n"
            f"VLLM_USE_FLASHINFER_SAMPLER=0 uv run vllm serve {MODEL_NAME} --api-key not-needed\n\n"
            f"Original error: {error}"
        ) from error

    content = response.choices[0].message.content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text_block = item.get("text")
                if isinstance(text_block, str):
                    parts.append(text_block)
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    if isinstance(content, dict):
        return str(content.get("text", "")).strip()
    return str(content or "").strip()


with gr.Blocks(title="Text Summarizer") as demo:
    gr.Markdown("# Text Summarizer\nSummarize long text with a Hugging Face model served by vLLM.")
    with gr.Row():
        with gr.Column(scale=3):
            source_text = gr.Textbox(
                label="Text",
                lines=18,
                placeholder="Paste an article, report, or notes here...",
            )
        with gr.Column(scale=2):
            summary = gr.Textbox(label="Summary", lines=18)

    with gr.Row():
        length = gr.Radio(
            choices=list(LENGTH_GUIDANCE), value="Medium", label="Summary length"
        )
        temperature = gr.Slider(
            minimum=0.0,
            maximum=1.0,
            value=0.2,
            step=0.1,
            label="Creativity",
        )

    summarize_button = gr.Button("Summarize", variant="primary")
    summarize_button.click(
        fn=summarize,
        inputs=[source_text, length, temperature],
        outputs=summary,
    )


if __name__ == "__main__":
    configured_port = os.getenv("GRADIO_SERVER_PORT")
    demo.queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(configured_port) if configured_port else None,
    )
