"""Codec listening comparison: original vs DAC-8 / DAC-4 vs EnCodec-32k (4 books).

Reconstruction only; no language model is trained or loaded. Picks one excerpt
per artist folder (deterministic), encodes/decodes it with each codec and writes
WAVs plus an index.html listening page. Requires requirements/ar-codec-review.txt.

    .venv-ar/Scripts/python.exe -m bench.codec_compare --out-dir runs/codec_compare
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf
import torch
import torchaudio

AUDIO_EXT = {'.aac', '.opus', '.mp3', '.wav', '.flac', '.ogg', '.m4a'}
REF_RATE = 32000          # original reference is exported at EnCodec's rate
METRIC_RATE = 24000       # common rate for the objective distance


def decode_file(path):
    try:
        values, sr = sf.read(path, dtype='float32', always_2d=True)
    except (RuntimeError, ValueError, sf.LibsndfileError):
        out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'wav',
                              '-acodec', 'pcm_f32le', 'pipe:1'],
                             capture_output=True, check=True, timeout=300).stdout
        values, sr = sf.read(io.BytesIO(out), dtype='float32', always_2d=True)
    return torch.from_numpy(values.T.copy()).mean(0, keepdim=True), int(sr)


def pick_sources(audio_dir, count, seed):
    folders = sorted(p for p in Path(audio_dir).iterdir() if p.is_dir())
    picks = []
    for folder in folders:
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT)
        if not files:
            continue
        key = lambda p: hashlib.sha256(f'{seed}:{p.name}'.encode()).hexdigest()
        picks.append(min(files, key=key))
    return picks[:count]


def excerpt(path, seconds, position):
    """Mono, 40 dB trim, crop at `position` of the trimmed track, peak 0.9."""
    import librosa
    wav, sr = decode_file(path)
    _, (a, b) = librosa.effects.trim(wav[0].numpy(), top_db=40, frame_length=2048, hop_length=512)
    wav = wav[:, a:b]
    n = round(seconds*sr)
    if wav.size(-1) < n:
        raise ValueError(f'{path.name}: shorter than {seconds}s after trimming')
    start = int((wav.size(-1)-n)*position)
    clip = wav[:, start:start+n]
    clip = clip/clip.abs().max().clamp_min(1e-6)*0.9
    return clip, sr, start/sr


class DAC:
    name, rate = 'dac', 24000

    def __init__(self, device):
        from dac.model import DAC as Model
        from src.ar.data import default_codec_weights
        self.device = device
        self.model = Model.load(default_codec_weights()).to(device).eval()

    @torch.inference_mode()
    def roundtrip(self, wav, books):
        x = self.model.preprocess(wav.unsqueeze(0).to(self.device), self.rate)
        _, codes, _, _, _ = self.model.encode(x, n_quantizers=books)
        z, _, _ = self.model.quantizer.from_codes(codes[:, :books])
        # Same fix as src.ar.audio.Codec: DAC's odd decoder stride drops 8
        # samples, so extend the continuous latent by one frame, then trim.
        z = torch.nn.functional.pad(z, (0, 1), mode='replicate')
        out = self.model.decode(z)[0, 0].float().cpu()
        return out[:wav.size(-1)], codes[0, :books].cpu()


class EnCodec32:
    name, rate = 'encodec32k', 32000

    def __init__(self, device):
        from transformers import EncodecModel
        self.device = device
        self.model = EncodecModel.from_pretrained('facebook/encodec_32khz').to(device).eval()
        cfg = self.model.config
        assert cfg.sampling_rate == 32000 and cfg.audio_channels == 1, cfg

    @torch.inference_mode()
    def roundtrip(self, wav, books=4):
        x = wav.unsqueeze(0).to(self.device)
        enc = self.model.encode(x, bandwidth=max(self.model.config.target_bandwidths))
        codes = enc.audio_codes            # [chunks, batch, books, frames]
        out = self.model.decode(codes, enc.audio_scales)[0][0, 0].float().cpu()
        out = out[:wav.size(-1)]
        if out.numel() < wav.size(-1):
            out = torch.nn.functional.pad(out, (0, wav.size(-1)-out.numel()))
        return out, codes[0, 0].cpu()


def log_mel_distance(ref, test):
    """Mean |log-mel| difference at 24 kHz over three resolutions (lower is closer)."""
    n = min(ref.numel(), test.numel())
    ref, test = ref[:n], test[:n]
    total = 0.
    for n_fft in (512, 1024, 2048):
        mel = torchaudio.transforms.MelSpectrogram(METRIC_RATE, n_fft=n_fft, hop_length=n_fft//4, n_mels=64)
        a, b = mel(ref).clamp_min(1e-5).log10(), mel(test).clamp_min(1e-5).log10()
        total += (a-b).abs().mean().item()
    return total/3


def code_stats(codes):
    stats = []
    for row in codes:
        counts = torch.bincount(row.flatten().long()).float()
        p = counts[counts > 0]/counts.sum()
        stats.append(round(float(-(p*p.log2()).sum()), 2))
    return stats


def rms_match(wav, ref):
    """Match RMS to the original (so louder never sounds 'better'), peak <= 0.99."""
    gain = ref.square().mean().sqrt()/wav.square().mean().sqrt().clamp_min(1e-8)
    out = wav*gain
    peak = out.abs().max()
    return out/peak*0.99 if peak > 0.99 else out


def resample(wav, a, b):
    return wav if a == b else torchaudio.functional.resample(wav, a, b)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Codec Comparison</title>
<style>
:root{{--bg:#f7f7f5;--fg:#1d1d1b;--mute:#6b6b66;--card:#fff;--line:#e3e3de}}
@media (prefers-color-scheme:dark){{:root{{--bg:#161615;--fg:#ececea;--mute:#9a9a94;--card:#20201e;--line:#33332f}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0;padding:24px 16px}}
main{{max-width:980px;margin:auto}} h1{{font-size:22px;margin:0 0 4px}} p{{color:var(--mute);margin:4px 0 14px}}
.clip{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:14px 0}}
.clip h2{{font-size:15px;margin:0 0 10px}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}}
.cell b{{display:block;font-size:13px;margin-bottom:4px}} .cell small{{color:var(--mute)}} audio{{width:100%}}
button{{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}}
table{{border-collapse:collapse;margin:8px 0;font-size:13px}} td,th{{padding:4px 10px;border-bottom:1px solid var(--line);text-align:left}}
</style></head><body><main>
<h1>Codec comparison: DAC vs EnCodec-32k</h1>
<p>Each clip: {seconds:g} s excerpt, RMS-matched to the original. Listen for smearing of piano attacks,
metallic/watery pads, hiss and lost low end. "Original" is the source resampled to 32 kHz.
Sources are 128 kbit AAC/Opus, so the original is itself lossy.</p>
<p><button id="blind">Blind mode: off</button> &nbsp;Blind mode hides and shuffles the codec labels (Original stays first).</p>
<table><tr><th>Codec</th><th>Tokens/s</th><th>Mean log-mel distance (lower = closer)</th></tr>{summary}</table>
{clips}
<script>
let blind=false;const b=document.getElementById('blind');
b.onclick=()=>{{blind=!blind;b.textContent='Blind mode: '+(blind?'on':'off');
document.querySelectorAll('.grid').forEach(g=>{{const cells=[...g.querySelectorAll('.cell')];const fixed=cells.shift();
if(blind){{for(let i=cells.length-1;i>0;i--){{const j=Math.floor(Math.random()*(i+1));[cells[i],cells[j]]=[cells[j],cells[i]]}}}}
else cells.sort((x,y)=>x.dataset.order-y.dataset.order);
g.replaceChildren(fixed,...cells);cells.forEach((c,i)=>{{c.querySelector('b').textContent=blind?'Codec '+'ABCD'[i]:c.dataset.label;
c.querySelector('small').style.visibility=blind?'hidden':'visible'}})}})}};
</script></main></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--audio-dir', default='train_data')
    ap.add_argument('--out-dir', default='runs/codec_compare')
    ap.add_argument('--count', type=int, default=10)
    ap.add_argument('--seconds', type=float, default=10)
    ap.add_argument('--position', type=float, default=0.35)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    if not 1 <= args.count <= 12 or not 0 < args.seconds <= 15:
        raise ValueError('Comparison is limited to 12 excerpts of at most 15 seconds')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dac, enc = DAC(args.device), EnCodec32(args.device)
    variants = [('dac8', 'DAC 24 kHz, 8 books', 600), ('dac4', 'DAC 24 kHz, 4 books', 300),
                ('encodec4', 'EnCodec 32 kHz, 4 books', 200)]
    report, distances = [], {v[0]: [] for v in variants}
    for i, path in enumerate(pick_sources(args.audio_dir, args.count, args.seed)):
        clip, sr, start = excerpt(path, args.seconds, args.position)
        ref32, ref24 = resample(clip, sr, REF_RATE), resample(clip, sr, 24000)
        files = {'original': (f'clip_{i:02d}_original.wav', ref32, REF_RATE)}
        entry = {'clip': i, 'source': str(path), 'start_seconds': round(start, 2), 'codecs': {}}
        for key, books in (('dac8', 8), ('dac4', 4)):
            wav, codes = dac.roundtrip(ref24, books)
            files[key] = (f'clip_{i:02d}_{key}.wav', rms_match(wav, ref24[0]), 24000)
            entry['codecs'][key] = {'frames': codes.shape[-1], 'entropy_bits': code_stats(codes)}
        wav, codes = enc.roundtrip(ref32)
        files['encodec4'] = (f'clip_{i:02d}_encodec4.wav', rms_match(wav, ref32[0]), REF_RATE)
        entry['codecs']['encodec4'] = {'frames': codes.shape[-1], 'books': codes.shape[0],
                                       'entropy_bits': code_stats(codes)}
        for key, (name, wav, rate) in files.items():
            wav = wav.reshape(-1)
            if not torch.isfinite(wav).all():
                raise ValueError(f'{name}: nonfinite audio')
            sf.write(out/name, wav.numpy(), rate, subtype='PCM_16')
            if key != 'original':
                d = log_mel_distance(ref24[0], resample(wav, rate, METRIC_RATE)[:ref24.size(-1)])
                entry['codecs'][key]['log_mel_distance'] = round(d, 4)
                distances[key].append(d)
        report.append(entry)
        print(json.dumps({'clip': i, 'source': path.name,
                          **{k: v.get('log_mel_distance') for k, v in entry['codecs'].items()}}), flush=True)
    summary = ''.join(f'<tr><td>{label}</td><td>{tps}</td><td>{np.mean(distances[k]):.3f}</td></tr>'
                      for k, label, tps in variants)
    clips = []
    for e in report:
        i = e['clip']
        cells = [f'<div class="cell"><b>Original</b><audio controls preload="none" src="clip_{i:02d}_original.wav"></audio>'
                 f'<small>32 kHz reference</small></div>']
        for order, (k, label, _) in enumerate(variants):
            c = e['codecs'][k]
            cells.append(f'<div class="cell" data-order="{order}" data-label="{html.escape(label)}"><b>{html.escape(label)}</b>'
                         f'<audio controls preload="none" src="clip_{i:02d}_{k}.wav"></audio>'
                         f'<small>distance {c["log_mel_distance"]:.3f}</small></div>')
        title = html.escape(Path(e['source']).parent.name + ' — ' + Path(e['source']).stem)
        clips.append(f'<section class="clip"><h2>Clip {i+1}: {title} @ {e["start_seconds"]:.0f}s</h2>'
                     f'<div class="grid">{"".join(cells)}</div></section>')
    (out/'index.html').write_text(PAGE.format(seconds=args.seconds, summary=summary, clips=''.join(clips)),
                                  encoding='utf-8')
    (out/'report.json').write_text(json.dumps({'seconds': args.seconds, 'position': args.position,
        'seed': args.seed, 'mean_log_mel_distance': {k: float(np.mean(v)) for k, v in distances.items()},
        'clips': report}, indent=2), encoding='utf-8')
    print(json.dumps({'out': str(out/'index.html'), 'mean_log_mel_distance':
                      {k: round(float(np.mean(v)), 4) for k, v in distances.items()}}))


if __name__ == '__main__':
    main()
