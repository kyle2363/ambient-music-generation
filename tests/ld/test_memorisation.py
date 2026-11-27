"""Memorisation search on a synthetic latent corpus. CPU only; no VAE."""
import json

import numpy as np
import pytest
import torch

from src.ld import memorisation as M
from src.ld.data import LatentStore
from tests.ld.test_diffusion import make_store

WINDOW, HOP, STEP = 40, 5, 10


def test_pooled_matches_direct_mean_and_std():
    x = np.random.default_rng(0).standard_normal((100, 3))
    got = M.pooled(x, 20, [0, 7, 80])
    for row, s in zip(got, (0, 7, 80)):
        w = x[s:s+20]
        assert np.allclose(row, np.concatenate((w.mean(0), w.std(0))), atol=1e-5)


def test_copy_is_found_off_grid_and_noise_is_not(tmp_path):
    store = LatentStore(make_store(tmp_path))
    searcher = M.Searcher(M.TrainIndex(store, WINDOW, HOP, log=lambda s: None), songs=2, candidates=8)
    song = M.scaled_song(store, 'g0')
    copy = torch.cat((torch.randn(30, 4), song[123:123+WINDOW], torch.randn(30, 4)))
    hit = searcher.search(copy, [30])[0]                     # 123 is not a multiple of the index hop
    assert hit['error'] < 1e-6 and searcher.index.groups[hit['song']] == 'g0' and hit['train_start'] == 123
    miss = searcher.search(copy, [0])[0]
    assert miss['error'] > .5


def test_run_reports_flags_baseline_and_skips_prompt_prefix(tmp_path):
    store = LatentStore(make_store(tmp_path))
    song = M.scaled_song(store, 'g1')
    copy = torch.cat((torch.randn(50, 4), song[61:61+WINDOW], torch.randn(50, 4)))
    samples = [('copy', copy, 0), ('noise', torch.randn(140, 4), 0), ('prompt_00', copy, 60)]
    report = M.run(store, samples, window=WINDOW, hop=HOP, query_step=STEP, songs=2, candidates=8, flag=.1,
                   baseline=4, self_check=2, cache_dir=tmp_path/'cache', log=lambda s: None)
    files = {f['sample']: f for f in report['files']}
    assert files['copy']['flagged'] >= 1 and files['copy']['min'] < 1e-6
    assert files['copy']['closest']['group'] == 'g1'
    assert files['noise']['flagged'] == 0 and files['noise']['min'] > .5
    assert files['prompt_00']['flagged'] == 0                # the copy lies inside the skipped prefix
    assert report['baseline']['stats']['count'] == 1         # one validation song is long enough
    assert max(report['self_check_errors']) < 1e-6
    again = M.run(store, samples[:1], window=WINDOW, hop=HOP, query_step=STEP, songs=2, candidates=8, flag=.1,
                  baseline=0, self_check=0, cache_dir=tmp_path/'cache', log=lambda s: None)
    assert again['train_windows'] == report['train_windows']


def test_index_cache_rejects_another_corpus(tmp_path):
    store = LatentStore(make_store(tmp_path))
    index = M.TrainIndex(store, WINDOW, HOP, tmp_path/'cache', log=lambda s: None)
    cached = M.TrainIndex(store, WINDOW, HOP, tmp_path/'cache', log=lambda s: None)
    assert np.array_equal(index.features, cached.features) and index.groups == cached.groups
    path = next((tmp_path/'cache').glob('*.npz'))
    data = dict(np.load(path))
    data['fingerprint'] = np.array('0'*64)
    np.savez(path, **data)
    with pytest.raises(ValueError, match='does not match'):
        M.TrainIndex(store, WINDOW, HOP, tmp_path/'cache', log=lambda s: None)


def test_sample_folder_reads_saved_latents_and_skips_real(tmp_path):
    store = LatentStore(make_store(tmp_path))
    folder = tmp_path/'samples_000010'
    folder.mkdir()
    for name in ('uncond_00', 'prompt_00', 'prompt_00_real'):
        (folder/f'{name}.wav').write_bytes(b'')
        np.save(folder/f'{name}.npy', np.ones((50, 4), np.float16))
    (folder/'index.json').write_text(json.dumps({'prompt_seconds': 2, 'files': []}), encoding='utf-8')
    got = M.load_sample_latents(folder, store, {}, 'cpu')
    assert [(n, s) for n, _, s in got] == [('samples_000010/prompt_00', round(2*44100/2048)),
                                           ('samples_000010/uncond_00', 0)]
    assert got[0][1].shape == (50, 4)
