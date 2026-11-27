"""Codec ceiling test for the latent-diffusion side package: the same excerpt of
real songs heard as the source, as the Stable Audio Open VAE reconstructs it, and
as EnCodec reconstructs it from the corpus tokens the AR model is trained on.
No model, no training. Announce GPU runs: --count excerpts of at most 47 s,
inference only.

  .venv-ar/Scripts/python.exe -m bench.ld_vae_recon --device cuda

Writes five versions per song under <out>/audio plus index.html and report.json:

  source          stereo 44.1 kHz, trimmed and gained exactly as the corpus was
  vae             the VAE's reconstruction of `source` (posterior mean)
  source_mono     `source` folded to mono 32 kHz: what EnCodec was given
  encodec         the cached corpus tokens decoded
  vae_mono        `vae` folded to mono 32 kHz, for a like-for-like comparison

Songs are validation songs, one per source folder, cut from the middle; --match
adds songs by file name from any split. The VAE weights must already be in the
local Hugging Face cache (see src/ld/vae.py) or be given with --vae-dir.

The log-mel distances (dB, lower is closer to the source) are a rough guide
only: the VAE keeps far more information per second than 2.2 kbps EnCodec, so
it should win them. Listening decides.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import random
import shutil
import time

import soundfile as sf
import torch
from torchaudio.functional import resample

from src.ar.codecs import make_codec
from src.ar.data import CodeStore
from src.ld.vae import OobleckVAE, load_stereo

VERSIONS = [('source', 'Source (stereo 44.1 kHz)'), ('vae', 'VAE'),
            ('source_mono', 'Source (mono 32 kHz)'), ('encodec', 'EnCodec'),
            ('vae_mono', 'VAE (mono 32 kHz)')]
LEAD_SECONDS = 2.0  # context before the excerpt, encoded/decoded then dropped


def log_mel_distance(estimate, reference, rate):
    """Mean absolute log-mel difference in dB between [channels, samples] signals,
    floored 70 dB under the reference's loudest mel bin."""
    from torchaudio.transforms import MelSpectrogram
    n = min(estimate.size(-1), reference.size(-1))
    mel = MelSpectrogram(rate, n_fft=2048, hop_length=512, n_mels=96, power=2.0)
    ref, est = mel(reference[..., :n].float()), mel(estimate[..., :n].float())
    floor = ref.max().clamp_min(1e-20)*1e-7
    return (10*torch.log10(est.clamp_min(floor))-10*torch.log10(ref.clamp_min(floor))).abs().mean().item()


def side_db(stereo):
    """Side (L-R) level relative to mid (L+R) in dB; very negative means near-mono."""
    mid, side = (stereo[0]+stereo[1])/2, (stereo[0]-stereo[1])/2
    return 10*math.log10(max(side.square().mean().item(), 1e-12)/max(mid.square().mean().item(), 1e-12))


def pick_songs(store, records, count, frames_needed, seed, matches):
    """[(group id, split)]: --match songs first, then validation songs long enough
    for a mid-song excerpt, one per source folder while folders last."""
    split_of = {g: s for s, ids in store.manifest['splits'].items() for g in ids}
    usable = lambda g: g in records and store.groups[g]['frames'] >= frames_needed
    chosen = []
    for text in matches:
        found = [g for g in sorted(store.groups) if usable(g) and text.lower() in Path(records[g]['path']).name.lower()]
        if not found:
            raise ValueError(f'No long-enough recording has {text!r} in its file name')
        chosen.append(found[0])
    pool = [g for g in sorted(store.manifest['splits']['val']) if usable(g) and g not in chosen]
    random.Random(seed).shuffle(pool)
    folders, rest = set(), []
    for g in pool:
        folder = Path(records[g]['path']).parent.name
        (rest if folder in folders else chosen).append(g)
        folders.add(folder)
    chosen = (chosen+rest)[:max(count, len(matches))]
    return [(g, split_of[g]) for g in chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', default='data/encodec_corpus_v2/manifest.json')
    parser.add_argument('--vae-dir', default=None, help='folder with config.json and the VAE weights (default: Hugging Face cache)')
    parser.add_argument('--out', default='runs/ld_vae_recon')
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--match', action='append', default=[], help='file-name text of a song to include (repeatable)')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if not 2 <= args.seconds <= 47 or args.count < 1:
        raise ValueError('--seconds must be within 2..47 and --count at least 1')

    t0 = time.time()
    store = CodeStore(args.manifest)
    corpus_rate, fps = store.manifest['codec']['sample_rate'], store.frame_rate
    hop_codec = store.manifest['codec']['hop_length']
    vae = OobleckVAE(args.vae_dir, device=args.device)
    codec = make_codec(store.manifest['codec'], device=args.device)
    rate, hop = vae.sample_rate, vae.hop_length

    latents_n = int(args.seconds*rate/hop)               # excerpt = whole latents
    lead_latents = math.ceil(LEAD_SECONDS*rate/hop)
    seconds, lead = latents_n*hop/rate, lead_latents*hop/rate
    frames, lead_frames = int(seconds*fps), round(LEAD_SECONDS*fps)

    records = {}                                          # group id -> provenance of its first stem
    for gid, group in store.groups.items():
        path = store.path.parent/'songs'/f'{group["stems"][0]}.json'
        if path.is_file():
            record = json.loads(path.read_text(encoding='utf-8'))
            if record['frames'] == group['frames']:
                records[gid] = record['provenance']
    songs = pick_songs(store, records, args.count, math.ceil((seconds+40)*fps), args.seed, args.match)

    out = Path(args.out)
    if (out/'audio').exists():
        shutil.rmtree(out/'audio')
    (out/'audio').mkdir(parents=True)
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    rows = []
    for i, (gid, split) in enumerate(songs):
        prov, group = records[gid], store.groups[gid]
        start = (group['frames']-frames)//2               # codec frames into the trimmed recording
        native, native_rate = load_stereo(prov['path'])
        begin = prov['trim_samples'][0]/corpus_rate+start/fps-lead
        a = round(begin*native_rate)
        piece = native[:, a:a+math.ceil((lead+seconds)*native_rate)+native_rate//10]
        if native_rate != rate:
            piece = resample(piece, native_rate, rate)
        with_lead = piece[:, :(lead_latents+latents_n)*hop]*10**(prov['loudness']['gain_db']/20)
        if a < 0 or with_lead.size(1) != (lead_latents+latents_n)*hop:
            raise ValueError(f'Excerpt falls outside {prov["path"]}')

        def to_mono(stereo_with_lead):
            mono = resample(stereo_with_lead.mean(0, keepdim=True), rate, corpus_rate)
            return mono[:, round(lead*corpus_rate):][:, :frames*hop_codec]

        source = with_lead[:, lead_latents*hop:]
        vae_with_lead = vae.decode(vae.encode(with_lead))
        codes, n = store.crop(gid, start-lead_frames, lead_frames+frames)
        if n != lead_frames+frames:
            raise ValueError('Cached codes are shorter than the excerpt')
        encodec = codec.decode(codes[None], samples=n*hop_codec)[None, lead_frames*hop_codec:]
        audio = {'source': source, 'vae': vae_with_lead[:, lead_latents*hop:], 'source_mono': to_mono(with_lead),
                 'encodec': encodec, 'vae_mono': to_mono(vae_with_lead)}
        # The corpus gain was limited on the mono mix, so a stereo channel can pass
        # full scale. Turn all five versions down together rather than clip any.
        scale = 1/max(1.0, max(wav.abs().max().item() for wav in audio.values()))
        files = {}
        for key, wav in audio.items():
            files[key] = f'audio/{i:02d}_{key}.wav'
            sf.write(out/files[key], (wav*scale).T.numpy(), rate if wav.size(0) == 2 else corpus_rate, subtype='PCM_16')
        row = {'title': Path(prov['path']).stem, 'folder': Path(prov['path']).parent.name, 'split': split, 'group': gid,
               'start_seconds': round(start/fps, 1), 'seconds': round(seconds, 2), 'source_sample_rate': native_rate,
               'gain_db': prov['loudness']['gain_db'], 'playback_scale': scale, 'files': files,
               'mel_db': {'vae_stereo_44k': log_mel_distance(audio['vae'], source, rate),
                          'vae_mono_32k': log_mel_distance(audio['vae_mono'], audio['source_mono'], corpus_rate),
                          'encodec_mono_32k': log_mel_distance(encodec, audio['source_mono'], corpus_rate)},
               'side_db': {'source': side_db(source), 'vae': side_db(audio['vae'])},
               'peak': {key: wav.abs().max().item() for key, wav in audio.items()}}
        rows.append(row)
        m = row['mel_db']
        print(f'{i:02d} VAE {m["vae_mono_32k"]:.2f} dB  EnCodec {m["encodec_mono_32k"]:.2f} dB  {row["title"][:60]}', flush=True)

    mean = lambda f: sum(f(r) for r in rows)/len(rows)
    report = {'manifest': str(args.manifest), 'dataset_fingerprint': store.fingerprint, 'vae_weights_sha256': vae.weights_sha256,
              'device': args.device, 'seed': args.seed, 'lead_seconds': LEAD_SECONDS,
              'mean_mel_db': {k: mean(lambda r: r['mel_db'][k]) for k in rows[0]['mel_db']},
              'mean_side_db': {k: mean(lambda r: r['side_db'][k]) for k in rows[0]['side_db']},
              'peak_gpu_gb': torch.cuda.max_memory_allocated()/2**30 if args.device.startswith('cuda') else None,
              'elapsed_seconds': round(time.time()-t0, 1), 'created': time.strftime('%Y-%m-%d %H:%M'), 'songs': rows}
    (out/'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    (out/'index.html').write_text(page(report), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('mean_mel_db', 'mean_side_db', 'peak_gpu_gb', 'elapsed_seconds')}, indent=2))
    print(f'DONE {len(rows)} songs -> {out/"index.html"}')


def page(report):
    cards = ''
    for r in report['songs']:
        buttons = ''.join(f'<button data-src="{html.escape(r["files"][key])}" aria-pressed="{"true" if key == "source" else "false"}">'
                          f'{html.escape(label)}</button>' for key, label in VERSIONS)
        m, s = r['mel_db'], r['side_db']
        cards += f'''<article><h2>{html.escape(r["title"])}</h2>
<p class="meta">{html.escape(r["folder"])} · {r["split"]} · from {r["start_seconds"]} s · source {r["source_sample_rate"]} Hz · gain {r["gain_db"]:+.1f} dB</p>
<div class="versions">{buttons}</div><audio controls loop preload="auto" src="{html.escape(r["files"]["source"])}"></audio>
<p class="meta">Log-mel distance to the source, mono 32 kHz: VAE <b>{m["vae_mono_32k"]:.2f} dB</b>, EnCodec <b>{m["encodec_mono_32k"]:.2f} dB</b>
· VAE stereo 44.1 kHz {m["vae_stereo_44k"]:.2f} dB · side level: source {s["source"]:.1f} dB, VAE {s["vae"]:.1f} dB</p></article>'''
    mean = report['mean_mel_db']
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Codec ceiling test</title><style>
:root{{color-scheme:dark;--bg:#10121a;--card:#181c28;--line:#2d3345;--text:#eef1f8;--muted:#a3abbf;--accent:#c5b4ff}}
body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}}main{{max-width:980px;margin:auto;padding:28px 16px}}
article{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin:12px 0}}h1{{margin:0 0 6px}}h2{{font-size:15px;margin:0 0 4px;word-break:break-word}}
.meta,.muted{{color:var(--muted);font-size:13px}}.meta b{{color:var(--accent)}}.versions{{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}}audio{{width:100%}}
button{{font:inherit;color:inherit;background:#252b3c;border:1px solid #3d4559;border-radius:10px;padding:6px 12px;cursor:pointer}}
button[aria-pressed=true]{{background:var(--accent);color:#1a1230;border-color:var(--accent);font-weight:600}}</style></head><body><main>
<h1>Codec ceiling test</h1><p class="muted">{len(report["songs"])} songs, {report["songs"][0]["seconds"]:.0f} s from the middle of each. The buttons switch version
at the same playback position, so start a song and flip between them. Compare VAE with the stereo source, EnCodec with the mono source, and the two
mono reconstructions with each other. Mean log-mel distance to the source at mono 32 kHz (lower is closer; rough guide, listening decides):
VAE {mean["vae_mono_32k"]:.2f} dB, EnCodec {mean["encodec_mono_32k"]:.2f} dB.</p>
{cards}</main><script>
document.querySelectorAll('article').forEach(card => {{
  const audio = card.querySelector('audio'), buttons = card.querySelectorAll('button');
  buttons.forEach(button => button.addEventListener('click', () => {{
    const at = audio.currentTime, playing = !audio.paused;
    audio.src = button.dataset.src;
    audio.addEventListener('loadedmetadata', () => {{ audio.currentTime = at; if (playing) audio.play(); }}, {{once: true}});
    buttons.forEach(other => other.setAttribute('aria-pressed', other === button));
  }}));
}});
</script></body></html>'''


if __name__ == '__main__':
    main()
