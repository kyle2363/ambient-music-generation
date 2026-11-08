"""Review the corpus v2 loudness gain before encoding (CPU only, no codec).

measure: run the encoder's exact preprocessing (decode, trim, 20-minute cap,
boost-only loudness) on every planned recording and append one CSV row each
(resumable). export: write 20-second before/after excerpts for the largest gains,
a spread of gains, peak-limited cases and near-unchanged songs, plus index.html.

    .venv-ar/Scripts/python.exe -m bench.loudness_review measure
    .venv-ar/Scripts/python.exe -m bench.loudness_review export
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import html
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from src.ar import encode
from src.ar.codecs import ENCODEC, default_codec_weights

FIELDS = ['stem', 'path', 'seconds', 'lufs_before', 'gain_db', 'method', 'capped']


def stats(source):
    try:
        waveform, info = encode.preprocess(source['path'])
    except Exception as exc:                                  # mirrors the encoder's skip rule
        return {'stem': source['stem'], 'path': source['path'], 'method': f'skipped: {exc}'[:200]}
    return {'stem': source['stem'], 'path': source['path'], 'seconds': round(info['samples']/encode.SAMPLE_RATE, 1),
            'lufs_before': info['loudness']['loudness_lufs_before'], 'gain_db': info['loudness']['gain_db'],
            'method': info['loudness']['method'], 'capped': info['capped']}


def measure(out, workers):
    plan = encode.make_plan('data/encodec_corpus/manifest.json', default_codec_weights(ENCODEC), 'cpu')
    path = out/'gains.csv'
    done = set()
    if path.exists():
        with path.open(encoding='utf-8', newline='') as handle:
            done = {row['stem'] for row in csv.DictReader(handle)}
    todo = [s for s in plan['sources'] if s['stem'] not in done]
    print(f'{len(done)} measured, {len(todo)} to go', flush=True)
    torch.set_num_threads(1)
    started = time.perf_counter()
    with path.open('a', encoding='utf-8', newline='') as handle, ThreadPoolExecutor(workers) as pool:
        writer = csv.DictWriter(handle, FIELDS)
        if not done:
            writer.writeheader()
        for i, row in enumerate(pool.map(stats, todo), 1):
            writer.writerow(row)
            handle.flush()
            if i % 50 == 0 or i == len(todo):
                rate = i/(time.perf_counter()-started)
                print(f'{i}/{len(todo)}  ~{(len(todo)-i)/rate/60:.0f} min left', flush=True)


def pick(rows):
    ok = [r for r in rows if r['gain_db'] not in ('', None)]
    for r in ok:
        r['gain'] = float(r['gain_db'])
    ok.sort(key=lambda r: -r['gain'])
    chosen, seen = [], set()
    def add(row, why):
        if row and row['stem'] not in seen:
            seen.add(row['stem'])
            chosen.append({**row, 'why': why})
    for r in ok[:6]:
        add(r, 'largest gain')
    for target in (20, 15, 12, 9, 6, 3):
        add(min(ok, key=lambda r: abs(r['gain']-target)), f'gain near +{target} dB')
    for r in [r for r in ok if 'peak_limited' in r['method'] and r['gain'] > 0][:3]:
        add(r, 'stopped by the peak ceiling')
    for r in sorted([r for r in ok if 0 < r['gain'] < 1.5], key=lambda r: -float(r['seconds'] or 0))[:2]:
        add(r, 'barely changed')
    for r in [r for r in ok if r['gain'] == 0][:1]:
        add(r, 'left unchanged (already loud)')
    return chosen


def export(out, seconds=20.):
    with (out/'gains.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    audio = out/'audio'
    audio.mkdir(exist_ok=True)
    cards = []
    for i, row in enumerate(pick(rows)):
        waveform, info = encode.preprocess(row['path'])
        gain = 10**(info['loudness']['gain_db']/20)
        length = int(seconds*encode.SAMPLE_RATE)
        start = max(0, int(waveform.size(-1)*.4) - length//2)
        after = waveform[0, start:start+length].numpy()
        before = after/gain
        names = [f'{i:02d}_before.wav', f'{i:02d}_after.wav']
        for name, x in zip(names, (before, after)):
            sf.write(audio/name, x.astype(np.float32), encode.SAMPLE_RATE, subtype='FLOAT')
        cards.append({**{k: row[k] for k in ('path', 'seconds', 'lufs_before', 'method', 'why')},
                      'gain_db': info['loudness']['gain_db'], 'start_seconds': round(start/encode.SAMPLE_RATE),
                      'before': 'audio/'+names[0], 'after': 'audio/'+names[1],
                      'peak_after_dbfs': round(20*np.log10(max(float(np.abs(after).max()), 1e-9)), 1)})
        print(f'{i:02d} {row["why"]:<32} {info["loudness"]["gain_db"]:+6.1f} dB  {Path(row["path"]).name[:60]}', flush=True)
    gains = sorted(float(r['gain_db']) for r in rows if r['gain_db'] not in ('', None))
    pct = lambda q: gains[min(len(gains)-1, int(q*len(gains)))]
    summary = {'recordings': len(rows), 'measured': len(gains),
               'skipped': [r['path'] for r in rows if r['method'].startswith('skipped')],
               'unchanged': sum(g == 0 for g in gains), 'over_6db': sum(g > 6 for g in gains),
               'over_10db': sum(g > 10 for g in gains), 'over_15db': sum(g > 15 for g in gains),
               'over_20db': sum(g > 20 for g in gains), 'median_db': pct(.5), 'p90_db': pct(.9), 'p99_db': pct(.99),
               'max_db': gains[-1] if gains else None,
               'peak_limited': sum('peak_limited' in r['method'] for r in rows)}
    (out/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (out/'index.html').write_text(page(cards, summary), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def page(cards, summary):
    items = ''.join(f'''<article><h2>{html.escape(Path(c["path"]).name)}</h2>
<p class="why">{html.escape(c["why"])} · <b>{c["gain_db"]:+.1f} dB</b> · before {c["lufs_before"]} LUFS · peak after {c["peak_after_dbfs"]} dBFS · excerpt at {c["start_seconds"]} s</p>
<div class="pair"><label>Before (original level)<audio controls preload="metadata" src="{c["before"]}"></audio></label>
<label>After (as it would be encoded)<audio controls preload="metadata" src="{c["after"]}"></audio></label></div></article>''' for c in cards)
    s = summary
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Loudness review</title><style>
:root{{color-scheme:dark;--bg:#10121a;--card:#181c28;--line:#2d3345;--text:#eef1f8;--muted:#a3abbf;--accent:#c5b4ff}}
body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}}main{{max-width:980px;margin:auto;padding:28px 16px}}
article{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin:12px 0}}h1{{margin:0 0 6px}}h2{{font-size:15px;margin:0 0 4px;word-break:break-word}}
.why,.muted{{color:var(--muted);font-size:13px}}.why b{{color:var(--accent)}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:8px}}label{{font-size:13px;color:var(--muted)}}audio{{width:100%}}
@media(max-width:640px){{.pair{{grid-template-columns:1fr}}}}</style></head><body><main>
<h1>Loudness review</h1><p class="muted">Boost-only to -16 LUFS, -1 dBTP ceiling, max +{encode.MAX_GAIN_DB:.0f} dB. {s["measured"]} recordings: {s["unchanged"]} unchanged,
median +{s["median_db"]:.1f} dB, 90th percentile +{s["p90_db"]:.1f} dB, max +{s["max_db"]:.1f} dB; {s["over_10db"]} over +10 dB, {s["over_15db"]} over +15 dB, {s["over_20db"]} over +20 dB.
Keep your playback volume fixed: "before" is the original level, "after" is what the model would learn from. Noise in quiet passages rises by the same amount.</p>
{items}</main></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['measure', 'export'])
    parser.add_argument('--out', default='runs/loudness_review')
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    measure(out, args.workers) if args.action == 'measure' else export(out)


if __name__ == '__main__':
    main()
