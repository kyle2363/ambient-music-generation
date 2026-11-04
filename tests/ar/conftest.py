import json

import numpy as np
import pytest
import torch

from src.ar.config import ModelConfig
from src.ar.data import prepare_manifest


@pytest.fixture(autouse=True)
def limited_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def tiny_config():
    return ModelConfig(d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                       ff_hidden=64, dropout=0, max_seq_len=128)


@pytest.fixture
def manifest_path(tmp_path):
    cache = tmp_path/'cache'
    cache.mkdir()
    rng = np.random.default_rng(12)
    songs, data, offset = [], [], 0
    for i in range(20):
        t = 20+i
        values = rng.integers(0, 1024, size=(t, 4), dtype=np.int16)
        data.append(values)
        songs.append({'stem': f'song{i}', 'offset': offset, 'T': t})
        offset += t
    # A collaboration and exact duplicate must remain in one content group.
    data.append(data[0])
    songs.append({'stem': 'duplicate', 'offset': offset, 'T': 20})
    offset += 20
    # Different encoded payload, same source identity: must not leak either.
    variant = data[1].copy()
    variant[0, 0] = (variant[0, 0]+1) % 1024
    data.append(variant)
    songs.append({'stem': 'song1', 'offset': offset, 'T': len(variant)})
    offset += len(variant)
    np.concatenate(data).tofile(cache/'cache.bin')
    (cache/'cache.index.json').write_text(json.dumps({'n_q': 4, 'dtype': 'int16', 'frames': offset, 'songs': songs}))
    (cache/'artist_map.json').write_text(json.dumps({'song0': ['A', 'B'], 'duplicate': ['C']}))
    weights = tmp_path/'fake_weights.pth'
    weights.write_bytes(b'fixture codec fingerprint; codec is not loaded in unit tests')
    out = tmp_path/'manifest.json'
    prepare_manifest(cache, out, codec_weights=weights)
    return out
