from pathlib import Path

import numpy as np
import pytest
import torch

from src.ar.build_cache import build_cache, source_excerpt
from src.ar.data import CodeStore


def test_source_preprocessing_records_trim_and_normalization(tmp_path):
    import soundfile as sf
    # Stereo mean, leading/trailing silence, resampling, trimming and peak norm.
    sr = 16000
    tone = .2*np.sin(2*np.pi*220*np.arange(sr*3)/sr)
    samples = np.pad(tone, (sr, sr))
    path = tmp_path/'source.wav'
    sf.write(path, np.stack([samples, samples*.5], axis=-1), sr, subtype='FLOAT')
    clip, record = source_excerpt(None, {'path': str(path), 'seconds': 2, 'start_seconds': .2})
    assert clip.shape == (1, 48000)
    assert record['source_sample_rate'] == sr
    assert record['trim_samples'][0] > 0 and record['trim_samples'][1] < 5*24000
    assert abs(float(clip.abs().max())-.99) < 1e-4
    assert record['start_sample_after_trim'] == 4800


def test_bounded_cache_roundtrip_and_source_split_transfer(manifest_path, tmp_path, monkeypatch):
    import src.ar.build_cache as module
    old = CodeStore(manifest_path)
    sources = []
    for split, count in [('train', 8), ('val', 1), ('test', 1)]:
        for group_id in old.manifest['splits'][split][:count]:
            stem = old.groups[group_id]['stems'][0]
            path = tmp_path/f'{stem}.raw'
            path.write_bytes(bytes([len(sources)+1]))
            sources.append({'stem': stem, 'path': str(path), 'seconds': .1})

    class FixtureCodec:
        def __init__(self, metadata, **kwargs):
            self.k = metadata['n_codebooks']

        def encode(self, waveform):
            # Distinct per-source payloads; real storage, transfer and decode path.
            return torch.full((1, 8, self.k), int(waveform[0, 0]), dtype=torch.long)

        def decode(self, codes, samples):
            return torch.full((samples,), float(codes[0, 0, 0])/100)

    def excerpt(codec, source):
        value = Path(source['path']).read_bytes()[0]
        return torch.full((1, 2400), float(value)), {'samples': 2400, 'source_sha256': str(value)}

    monkeypatch.setattr(module, 'Codec', FixtureCodec)
    monkeypatch.setattr(module, 'source_excerpt', excerpt)
    out = tmp_path/'new-cache'
    report = build_cache(sources, out, split_from=manifest_path,
                         weights=tmp_path/'fake_weights.pth')
    assert len(report['clips']) == 10
    assert all(c['cache_codes_equal'] and c['decoded_max_difference'] == 0 for c in report['clips'])
    store = CodeStore(out/'manifest.json')
    assert store.n_codebooks == 8
    for split, ids in store.manifest['splits'].items():
        donor_stems = {stem for gid in old.manifest['splits'][split] for stem in old.groups[gid]['stems']}
        assert all(set(store.groups[gid]['stems']) <= donor_stems for gid in ids)
    assert not (out/'manifest.pending.json').exists()
    with pytest.raises(FileExistsError):
        build_cache(sources, out, split_from=manifest_path, weights=tmp_path/'fake_weights.pth')
    with pytest.raises(ValueError, match='1..10'):
        build_cache(sources*2, tmp_path/'too-large', split_from=manifest_path)
