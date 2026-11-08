from __future__ import annotations

from pathlib import Path

import torch

from .checkpoint import load_model
from .generate import generate


def build_ui():
    import gradio as gr
    with gr.Blocks(title='AR Music Generator v2', analytics_enabled=False) as app:
        gr.Markdown('# AR Music Generator v2\nLoad a trained AR v2 checkpoint. Legacy checkpoints require the legacy GUI.')
        checkpoint = gr.Textbox(label='AR v2 checkpoint path', value='runs/ar_encodec/best.pt')
        with gr.Row():
            device = gr.Dropdown(['cpu', 'cuda'], value='cpu', label='Device')
            load = gr.Button('Load checkpoint')
        model_info = gr.Textbox(label='Checkpoint', interactive=False)
        seconds = gr.Slider(.1, 30, value=8, step=.1, label='Total duration including prompt (seconds)')
        prompt = gr.Audio(sources=['upload'], type='filepath', label='Optional prompt audio')
        prompt_seconds = gr.Number(value=2, minimum=0, label='Prompt duration to use (seconds; 0 ignores prompt)')
        with gr.Row():
            temperature = gr.Slider(0, 2, value=1, step=.05, label='Temperature')
            top_k = gr.Number(value=250, minimum=0, maximum=2048, precision=0, label='Top k (0 disables)')
            top_p = gr.Slider(.01, 1, value=1, step=.01, label='Top p')
            seed = gr.Number(value=42, precision=0, label='Seed')
        generate_button = gr.Button('Generate')
        output = gr.Audio(label='Generated audio', type='numpy')
        status = gr.Textbox(label='Status', interactive=False)
        # Each request carries only the selected path/device; no GPU model is cached
        # globally between browser sessions or loaded before the user clicks.
        def inspect_checkpoint(path, selected_device):
            try:
                model, metadata = load_model(path, device='cpu')
                cfg = model.config
                maximum = min(30., (cfg.max_seq_len-cfg.n_codebooks+1)/cfg.frame_rate)
                codec_name = metadata['codec'].get('model', 'dac').split('_')[0].upper()
                message = f'AR v2 | {codec_name}-{cfg.n_codebooks} | {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters | max {maximum:.2f}s | step {metadata["step"]}'
                return message, gr.update(maximum=maximum, value=min(8., maximum))
            except Exception as exc:
                raise gr.Error(str(exc)) from exc
        load.click(inspect_checkpoint, inputs=[checkpoint, device], outputs=[model_info, seconds])

        def on_generate(path, selected_device, duration, prompt_path, prompt_duration, temp, k, p, selected_seed, progress=gr.Progress()):
            try:
                model, metadata = load_model(path, device=selected_device)
                audio, _ = generate(model, metadata, seconds=float(duration), prompt_path=prompt_path,
                    prompt_seconds=float(prompt_duration) if prompt_path else None,
                    temperature=float(temp), top_k=int(k), top_p=float(p), seed=int(selected_seed),
                    on_step=lambda done, total: progress(done/total))
                rate = metadata['codec']['sample_rate']
                return (rate, audio.numpy()), f'Generated {audio.numel()/rate:.2f}s on {selected_device}.'
            except Exception as exc:
                raise gr.Error(str(exc)) from exc
        generate_button.click(on_generate, inputs=[checkpoint, device, seconds, prompt, prompt_seconds,
                             temperature, top_k, top_p, seed], outputs=[output, status])
    return app


def main():
    build_ui().queue(default_concurrency_limit=1).launch(server_name='127.0.0.1', inbrowser=False)


if __name__ == '__main__':
    main()
