import json

import pytest
import torch

from src.ar.data import CodeStore, atomic_json, file_hash, fingerprint
from src.ar.project_codebooks import project


def test_projection_preserves_coordinates_splits_and_schedule(manifest_path, tmp_path):
    original = CodeStore(manifest_path)
    out = tmp_path/'prefix.json'
    if original.n_codebooks != 8:
        with pytest.raises(ValueError, match='DAC8'):
            project(manifest_path, out)
        return
    before = file_hash(original.manifest['cache_bin'])
    project(manifest_path, out)
    view = CodeStore(out)
    assert view.fingerprint != original.fingerprint
    assert view.manifest['splits'] == original.manifest['splits']
    for split in ('train', 'val'):
        descriptors = (original.training_descriptors(seed=42, microstep=17, batch_size=4, frames=32)
                       if split == 'train' else original.evaluation_descriptors(split, 32))
        a, lengths = original.batch(descriptors, 32)
        b, projected_lengths = view.batch(descriptors, 32)
        assert torch.equal(a[..., :2], b)
        assert torch.equal(lengths, projected_lengths)
    assert before == file_hash(original.manifest['cache_bin'])
    altered = json.loads(out.read_text())
    altered['splits']['train'], altered['splits']['val'] = altered['splits']['val'], altered['splits']['train']
    altered['fingerprint'] = fingerprint({k: v for k, v in altered.items()
        if k not in ('fingerprint', 'cache_bin', 'cache_index')})
    atomic_json(out, altered)
    with pytest.raises(ValueError, match='source fingerprint'):
        CodeStore(out)
