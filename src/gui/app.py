from __future__ import annotations

import gradio as gr

from .inference import get_available_checkpoints, load_checkpoint, run_generate
from .audio_io import save_wav
from ..encode import SAMPLE_RATE


def _resolve_device(choice: str) -> str:
    if choice == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return choice


def build_ui() -> gr.Blocks:
    initial_checkpoints = get_available_checkpoints()

    with gr.Blocks(title="Audio LM Generator") as demo:
        gr.Markdown("# Audio LM Generator")
        gr.Markdown(
            "Load a trained AudioLM checkpoint and generate audio."
            " Tune sampling parameters, then click **Generate**."
            " Audio stays in memory — click **Save .wav** to write to disk."
        )

        with gr.Row():
            with gr.Column(scale=1):
                checkpoint_dd = gr.Dropdown(
                    label="Checkpoint (.pt)",
                    choices=initial_checkpoints if initial_checkpoints else ["(no checkpoints found)"],
                    value=initial_checkpoints[0] if initial_checkpoints else None,
                    allow_custom_value=True,
                    filterable=True,
                    interactive=True,
                )
                refresh_btn = gr.Button("Refresh list", size="sm")

                gr.Markdown("### Sampling settings")
                seconds_slider = gr.Slider(
                    1, 30, value=10, step=0.5,
                    label="Seconds",
                    info="Max depends on model's max_seq_len (~109s for default config)."
                )
                temp_slider = gr.Slider(
                    0.0, 2.0, value=1.0, step=0.05,
                    label="Temperature",
                    info="Lower = more deterministic, higher = more random."
                )
                topp_slider = gr.Slider(
                    0.0, 1.0, value=0.9, step=0.01,
                    label="Top-p",
                    info="Nucleus sampling threshold (0.9 is a good default)."
                )
                topk_slider = gr.Slider(
                    0, 1024, value=0, step=1,
                    label="Top-k",
                    info="0 = disabled. Keep only the top-k most likely tokens."
                )
                rep_penalty_slider = gr.Slider(
                    1.0, 2.0, value=1.0, step=0.05,
                    label="Repetition penalty",
                    info=">1.0 discourages repeated tokens (1.0 = disabled)."
                )
                seed_input = gr.Number(
                    value=None, label="Seed (blank = random)", precision=0,
                    minimum=0,
                )
                device_radio = gr.Radio(
                    choices=["auto", "cuda", "cpu"],
                    value="auto",
                    label="Device",
                )

                generate_btn = gr.Button("Generate", variant="primary")

            with gr.Column(scale=1):
                output_audio = gr.Audio(
                    type="numpy",
                    label="Generated audio (in memory — not saved)",
                    interactive=False,
                    editable=False,
                )

                with gr.Row():
                    save_path = gr.Textbox(
                        label="Save path",
                        value="generated.wav",
                        scale=3,
                    )
                    save_btn = gr.Button("Save .wav", scale=1)

                status = gr.Textbox(label="Status", value="Ready.")

        def refresh_checkpoints():
            ckpts = get_available_checkpoints()
            if ckpts:
                return gr.update(choices=ckpts, value=ckpts[0])
            return gr.update(choices=["(no checkpoints found)"], value=None)

        refresh_btn.click(
            fn=refresh_checkpoints,
            outputs=checkpoint_dd,
        )

        def on_generate(
            checkpoint_path,
            seconds,
            temperature,
            top_k,
            top_p,
            rep_penalty,
            seed,
            device,
            progress=gr.Progress(),
        ):
            if not checkpoint_path or checkpoint_path == "(no checkpoints found)":
                return None, "No checkpoint selected."

            device = _resolve_device(device)
            progress(0, desc="Loading model...")
            try:
                model = load_checkpoint(checkpoint_path, device)
            except Exception as e:
                return None, f"Failed to load checkpoint: {e}"

            progress(0.3, desc=f"Generating {seconds}s audio...")
            try:
                wav_np = run_generate(
                    model,
                    seconds=seconds,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed,
                    device=device,
                    rep_penalty=rep_penalty,
                )
            except Exception as e:
                return None, f"Generation failed: {e}"

            progress(1.0, desc="Done!")
            msg = (
                f"Generated {seconds}s on {device} "
                f"({wav_np.shape[0]} samples, "
                f"seed={seed if seed is not None else 'random'})"
            )
            return (SAMPLE_RATE, wav_np), msg

        generate_btn.click(
            fn=on_generate,
            inputs=[
                checkpoint_dd,
                seconds_slider,
                temp_slider,
                topk_slider,
                topp_slider,
                rep_penalty_slider,
                seed_input,
                device_radio,
            ],
            outputs=[output_audio, status],
        )

        def on_save(audio_tuple, path):
            if audio_tuple is None:
                return "Nothing to save. Generate audio first."
            if not path or not path.strip():
                return "Enter a save path."
            sr, wav_np = audio_tuple
            try:
                save_wav(wav_np, path.strip(), int(sr))
                return f"Saved to {path.strip()}"
            except Exception as e:
                return f"Save failed: {e}"

        save_btn.click(
            fn=on_save,
            inputs=[output_audio, save_path],
            outputs=[status],
        )

    return demo


def launch(
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    share: bool = False,
    **kwargs,
) -> None:
    demo = build_ui()
    demo.queue()
    if "theme" not in kwargs:
        kwargs.setdefault("theme", gr.themes.Soft())
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        **kwargs,
    )


if __name__ == "__main__":
    launch()
