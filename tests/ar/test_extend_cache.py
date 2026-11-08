from pathlib import Path

import pytest

from tests.ar.test_encode import encoding_setup
from src.ar import encode
from src.ar.extend_cache import extend_cache, resume_plan, COMPATIBLE_IMPLEMENTATIONS
from src.ar.data import CodeStore, atomic_json


def test_extension_reuses_original_work_and_resumes(encoding_setup, tmp_path):
    plan, weights, calls, audio, _ = encoding_setup
    base = tmp_path/'base'
    encode.encode_corpus(plan, base, weights=weights)
    old = CodeStore(base/'manifest.json')
    original_bytes = (base/'cache.bin').read_bytes()
    original_job = (base/'job.json').read_bytes()
    new_file = audio/'new-song.wav'
    new_file.write_bytes(bytes([101]))
    out = tmp_path/'expanded'
    first = extend_cache(base, audio, out, weights=weights, device='cpu', stop_after_chunks=1)
    assert first['added_sources']==1 and not first['complete']
    assert len(calls)==41
    result = extend_cache(base, audio, out, weights=weights, device='cpu')
    assert result['complete'] and result['sources']==21
    assert len(calls)==42
    assert (out/'cache.bin').read_bytes().startswith(original_bytes)
    assert (base/'cache.bin').read_bytes()==original_bytes
    assert (base/'job.json').read_bytes()==original_job
    expanded = CodeStore(out/'manifest.json')
    assert expanded.fingerprint != old.fingerprint
    for split, ids in old.manifest['splits'].items():
        old_stems = {s for gid in ids for s in old.groups[gid]['stems']}
        expanded_stems = {s for gid in expanded.manifest['splits'][split] for s in expanded.groups[gid]['stems']}
        assert old_stems <= expanded_stems
    extend_cache(base, audio, out, weights=weights, device='cpu')
    assert len(calls)==42


def test_exact_duplicate_inherits_existing_split(encoding_setup, tmp_path):
    plan, weights, _, audio, _ = encoding_setup
    base = tmp_path/'base'
    encode.encode_corpus(plan, base, weights=weights)
    original = plan['sources'][0]
    (audio/'duplicate.wav').write_bytes(Path(original['path']).read_bytes())
    out = tmp_path/'expanded'
    extend_cache(base, audio, out, weights=weights, device='cpu')
    new = encode.checked_json(out/'job.json')['sources'][-1]
    assert new['source_id']==original['source_id'] and new['split']==original['split']
    assert len(CodeStore(out/'manifest.json').groups)==20


def test_extension_rejects_changed_original_and_same_output(encoding_setup, tmp_path):
    plan, weights, _, audio, _ = encoding_setup
    base = tmp_path/'base'
    encode.encode_corpus(plan, base, weights=weights)
    (audio/'new-song.wav').write_bytes(bytes([101]))
    with pytest.raises(ValueError, match='separate'):
        extend_cache(base, audio, base, weights=weights, device='cpu')
    Path(plan['sources'][0]['path']).write_bytes(b'changed original')
    with pytest.raises(ValueError, match='missing or changed'):
        extend_cache(base, audio, tmp_path/'expanded', weights=weights, device='cpu')


def test_copy_check_compatibility_requires_identical_plan(tmp_path):
    saved = encode.stamped({'sources': [{'path': 'same', 'split': 'train'}],
        'extension': {'implementation': next(iter(COMPATIBLE_IMPLEMENTATIONS))}})
    atomic_json(tmp_path/'job.json', saved)
    current = encode.stamped({'sources': saved['sources'], 'extension': {'implementation': 'current'}})
    assert resume_plan(current, tmp_path)==saved
    changed = encode.stamped({'sources': [{'path': 'different', 'split': 'train'}],
        'extension': {'implementation': 'current'}})
    with pytest.raises(ValueError, match='inventory or settings'):
        resume_plan(changed, tmp_path)


def test_reused_chunk_is_still_checked_on_resume(encoding_setup, tmp_path):
    plan, weights, _, audio, _ = encoding_setup
    base = tmp_path/'base'
    encode.encode_corpus(plan, base, weights=weights)
    (audio/'new-song.wav').write_bytes(bytes([101]))
    out = tmp_path/'expanded'
    extend_cache(base, audio, out, weights=weights, device='cpu', stop_after_chunks=1)
    # Replace the directory entry, so a hard-linked original stays untouched.
    chunk = next((out/'chunks').glob(plan['sources'][0]['stem']+'*.npy'))
    replacement = chunk.with_suffix('.bad')
    replacement.write_bytes(b'corrupted copy')
    replacement.replace(chunk)
    with pytest.raises(ValueError, match='chunk changed'):
        extend_cache(base, audio, out, weights=weights, device='cpu')
