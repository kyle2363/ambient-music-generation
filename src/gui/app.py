from __future__ import annotations

from pathlib import Path

import gradio as gr

from .inference import (
    get_artist_list,
    get_available_checkpoints,
    get_available_ae_checkpoints,
    detect_checkpoint_type,
    load_checkpoint,
    resolve_artist_name,
    run_generate,
    run_diffusion_generate,
)
from .audio_io import save_wav
from ..encode import SAMPLE_RATE

_DEFAULT_CKPT_DIR = str(Path(__file__).resolve().parent.parent.parent / "checkpoints")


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
            "Load a trained checkpoint and generate audio. Supports both "
            "autoregressive (AudioLM) and diffusion (DiT) models."
            " Tune parameters, then click **Generate**."
            " Audio stays in memory — click **Save .wav** to write to disk."
        )

        with gr.Row():
            with gr.Column(scale=1):
                # --- Checkpoint directory + dropdown ---
                ckpt_dir_input = gr.Textbox(
                    label="Checkpoint directory",
                    value=_DEFAULT_CKPT_DIR,
                    info="Folder containing .pt checkpoints.",
                )
                checkpoint_dd = gr.Dropdown(
                    label="Checkpoint (.pt)",
                    choices=initial_checkpoints if initial_checkpoints else ["(no checkpoints found)"],
                    value=initial_checkpoints[0] if initial_checkpoints else None,
                    allow_custom_value=True,
                    filterable=True,
                    interactive=True,
                )
                refresh_btn = gr.Button("Refresh list", size="sm")

                # --- Shared controls ---
                gr.Markdown("### Generation settings")
                seconds_slider = gr.Slider(
                    1, 30, value=10, step=0.5,
                    label="Seconds",
                    info="Duration of generated audio."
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

                # --- AR-specific controls ---
                ar_params = gr.Group(visible=True)
                with ar_params:
                    gr.Markdown("### AR sampling settings")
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
                    codebook_slider = gr.Slider(
                        1, 6, value=6, step=1,
                        label="Codebooks to decode",
                        info="First N codebooks to keep (lower = less high-freq noise). All 6 are always sampled; only the selected prefix is decoded."
                    )
                    artist_names = get_artist_list()
                    artist_dd = gr.Dropdown(
                        label="Artist (conditioning)",
                        choices=artist_names if artist_names else ["(none available)"],
                        value=None,
                        allow_custom_value=True,
                        filterable=True,
                        interactive=True,
                        info="Artist name for conditional generation. Requires a model trained with artist conditioning."
                    )
                    guidance_slider = gr.Slider(
                        1.0, 10.0, value=3.0, step=0.5,
                        label="Guidance scale",
                        info=">1 enables classifier-free guidance (CFG). Higher = stronger artist adherence. 1 = unconditional."
                    )

                # --- Diffusion-specific controls ---
                diff_params = gr.Group(visible=False)
                with diff_params:
                    gr.Markdown("### Diffusion settings")
                    ae_dir_input = gr.Textbox(
                        label="AE checkpoint directory",
                        value=_DEFAULT_CKPT_DIR,
                        info="Folder containing ae*.pt files. Defaults to the checkpoint directory.",
                    )
                    ae_checkpoint_dd = gr.Dropdown(
                        label="AE checkpoint (.pt)",
                        choices=[],
                        value=None,
                        allow_custom_value=True,
                        filterable=True,
                        interactive=True,
                    )
                    ae_refresh_btn = gr.Button("Refresh AE list", size="sm")
                    n_steps_slider = gr.Slider(
                        5, 100, value=30, step=1,
                        label="Diffusion steps",
                        info="Number of denoising steps (more = higher quality, slower)."
                    )
                    latent_scale_slider = gr.Slider(
                        0.1, 10.0, value=1.0, step=0.1,
                        label="Latent scale",
                        info="Scales the latent space (1.0 = default from training)."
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

        # --- Callbacks ---

        def refresh_checkpoints(directory):
            ckpts = get_available_checkpoints(directory or None)
            if ckpts:
                return gr.update(choices=ckpts, value=ckpts[0])
            return gr.update(choices=["(no checkpoints found)"], value=None)

        refresh_btn.click(
            fn=refresh_checkpoints,
            inputs=[ckpt_dir_input],
            outputs=checkpoint_dd,
        )

        def refresh_ae_checkpoints(directory):
            ckpts = get_available_ae_checkpoints(directory or None)
            if ckpts:
                return gr.update(choices=ckpts, value=ckpts[0])
            return gr.update(choices=["(none found)"], value=None)

        ae_refresh_btn.click(
            fn=refresh_ae_checkpoints,
            inputs=[ae_dir_input],
            outputs=ae_checkpoint_dd,
        )

        def on_checkpoint_change(path, ckpt_dir):
            """Show/hide AR vs diffusion controls based on checkpoint type."""
            if not path or path == "(no checkpoints found)":
                return gr.update(visible=True), gr.update(visible=False), ckpt_dir
            ckpt_type = detect_checkpoint_type(path)
            if ckpt_type == "dit":
                # Pre-fill AE directory with the checkpoint's parent if empty
                ae_dir = ckpt_dir or str(Path(path).parent)
                return gr.update(visible=False), gr.update(visible=True), ae_dir
            return gr.update(visible=True), gr.update(visible=False), ckpt_dir

        checkpoint_dd.change(
            fn=on_checkpoint_change,
            inputs=[checkpoint_dd, ckpt_dir_input],
            outputs=[ar_params, diff_params, ae_dir_input],
        )

        def on_generate(
            checkpoint_path,
            ae_checkpoint_path,
            seconds,
            temperature,
            top_k,
            top_p,
            rep_penalty,
            n_decode_codebooks,
            artist_name,
            guidance_scale,
            n_steps,
            latent_scale,
            seed,
            device,
            progress=gr.Progress(),
        ):
            if not checkpoint_path or checkpoint_path == "(no checkpoints found)":
                return None, "No checkpoint selected."

            device = _resolve_device(device)
            progress(0, desc="Loading model...")
            try:
                model, ae = load_checkpoint(
                    checkpoint_path, device,
                    ae_path=ae_checkpoint_path if ae_checkpoint_path and ae_checkpoint_path != "(none found)" else None,
                )
            except Exception as e:
                return None, f"Failed to load checkpoint: {e}"

            progress(0.3, desc=f"Generating {seconds}s audio...")
            try:
                from ..dit import DiT
                if isinstance(model, DiT):
                    if ae is None:
                        return None, (
                            "AE checkpoint not found. Place ae_best.pt in the "
                            "checkpoints directory, or select one manually."
                        )
                    wav_np = run_diffusion_generate(
                        model, ae,
                        latent_scale=latent_scale,
                        seconds=seconds,
                        n_steps=n_steps,
                        seed=seed,
                        device=device,
                    )
                else:
                    artist_id = resolve_artist_name(artist_name)
                    if artist_id is not None:
                        print(f"artist '{artist_name}' → id {artist_id}")
                    wav_np = run_generate(
                        model,
                        seconds=seconds,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        seed=seed,
                        device=device,
                        rep_penalty=rep_penalty,
                        n_decode_codebooks=n_decode_codebooks,
                        artist_id=artist_id,
                        guidance_scale=guidance_scale,
                    )
            except Exception as e:
                return None, f"Generation failed: {e}"

            progress(1.0, desc="Done!")
            artist_tag = f", artist={artist_name}" if artist_name else ""
            msg = (
                f"Generated {seconds}s on {device} "
                f"({wav_np.shape[0]} samples, "
                f"seed={seed if seed is not None else 'random'}{artist_tag})"
            )
            return (SAMPLE_RATE, wav_np), msg

        generate_btn.click(
            fn=on_generate,
            inputs=[
                checkpoint_dd,
                ae_checkpoint_dd,
                seconds_slider,
                temp_slider,
                topk_slider,
                topp_slider,
                rep_penalty_slider,
                codebook_slider,
                artist_dd,
                guidance_slider,
                n_steps_slider,
                latent_scale_slider,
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
