"""MotifForge web UI: type a brief, get an editable SVG motif.

Runs the MotifForge model directly (llama-cpp-python, no Ollama) and serves a
Gradio page with a live preview, the SVG source and an SVG download.
"""

from __future__ import annotations

import os
import tempfile
import time

import gradio as gr

import motiforge
from svg_utils import extract_svg, render_svg, validate_svg

EXAMPLE = (
    "A minimal three petal flower motif in deep teal and warm sand, "
    "centered on a soft cream background."
)


def run(brief: str, size: int, temperature: float, max_tokens: int):
    if not brief.strip():
        return None, "", None, "Enter a description first."

    started = time.monotonic()
    try:
        text, reason = motiforge.generate(
            brief.strip(), max_tokens=int(max_tokens), temperature=float(temperature)
        )
    except Exception as exc:  # surface model/load errors in the UI instead of a stack trace
        return None, "", None, f"Generation failed: {exc}"
    seconds = time.monotonic() - started

    status = f"Generated in {seconds:.1f}s."
    svg = extract_svg(text)
    if not svg and reason == "length":
        return None, text, None, status + (
            f" Reached the {int(max_tokens)} token limit before </svg>."
            " Try a shorter brief or a lower token limit."
        )
    if not svg:
        return None, text, None, status + " No SVG found in the reply."

    ok, why = validate_svg(svg)
    if not ok:
        return None, svg, None, status + f" SVG rejected: {why}"

    image = render_svg(svg, size=int(size))
    if image is None:
        return None, svg, None, status + " SVG could not be rendered."

    out = tempfile.NamedTemporaryFile(prefix="motifforge_", suffix=".svg", delete=False)
    out.write(svg.encode("utf-8"))
    out.close()
    return image, svg, out.name, status + " Valid SVG, ready to scale or edit."


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="MotifForge") as demo:
        gr.Markdown(
            "# MotifForge\n"
            "Describe a motif, icon or simple logo. The model writes one editable SVG "
            "(Qwen3-1.7B fine-tune, running locally on CPU)."
        )
        with gr.Row():
            with gr.Column():
                brief = gr.Textbox(label="Description", lines=3, value=EXAMPLE)
                size = gr.Slider(128, 2048, value=512, step=64, label="Preview size (px)")
                temperature = gr.Slider(0.0, 1.0, value=0.0, step=0.1, label="Temperature (0 = deterministic)")
                max_tokens = gr.Slider(256, 1800, value=1800, step=64, label="Max output tokens")
                button = gr.Button("Generate SVG", variant="primary")
            with gr.Column():
                preview = gr.Image(label="Rendered preview", type="pil")
                svg_box = gr.Textbox(label="SVG code", lines=12)
                download = gr.File(label="Download SVG")
                status = gr.Markdown("Ready.")
        button.click(run, [brief, size, temperature, max_tokens], [preview, svg_box, download, status])
    return demo


if __name__ == "__main__":
    # Load the model before serving so the first click is not a multi-minute wait.
    motiforge.load()
    build_ui().launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
