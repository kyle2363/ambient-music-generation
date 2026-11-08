from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import random
import subprocess

import torch

from .config import ModelConfig
from .model import AudioAR

FORMAT_VERSION = 2
MODEL_TYPE = 'delayed_parallel_ar'


def source_commit():
    try:
        root = Path(__file__).resolve().parents[2]
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', 'src/ar'], cwd=root,
                                        text=True, stderr=subprocess.DEVNULL).strip()
        return commit + ('+dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def source_fingerprint():
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def rng_state():
    return {'torch': torch.get_rng_state(), 'python': random.getstate(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    torch.set_rng_state(state['torch'].cpu())
    random.setstate(state['python'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def save_checkpoint(path, model, *, codec, dataset_fingerprint, train_config,
                    optimizer=None, step=0, microstep=0, valid_tokens=0, metrics=None,
                    best_candidates=None, run_id=None):
    payload = {'format_version': FORMAT_VERSION, 'model_type': MODEL_TYPE,
               'model_config': asdict(model.config), 'model': model.state_dict(),
               'codec': codec, 'dataset_fingerprint': dataset_fingerprint,
               'train_config': train_config, 'optimizer': optimizer.state_dict() if optimizer else None,
               'step': step, 'microstep': microstep, 'valid_tokens': valid_tokens,
               'scheduler': {'completed_updates': step}, 'rng': rng_state(),
               'metrics': metrics or {}, 'best_candidates': best_candidates or [],
               'run_id': run_id, 'source_commit': source_commit(), 'source_fingerprint': source_fingerprint(),
               'sampler': {'algorithm': 'blake2b_seed_microstep_slot_v1', 'next_microstep': microstep}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def read_checkpoint(path, *, dataset_fingerprint=None):
    try:
        payload = torch.load(path, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise ValueError('Cannot load checkpoint safely; AR v2 requires a version 2 checkpoint') from exc
    if not isinstance(payload, dict) or payload.get('format_version') != FORMAT_VERSION or payload.get('model_type') != MODEL_TYPE:
        raise ValueError('This is not a version 2 delayed-parallel AR checkpoint; legacy weights are incompatible')
    required = {'model_config', 'model', 'codec', 'dataset_fingerprint', 'train_config',
                'step', 'microstep', 'valid_tokens', 'scheduler', 'rng', 'sampler'}
    if not required <= payload.keys():
        raise ValueError('Checkpoint is incomplete')
    if dataset_fingerprint is not None and payload['dataset_fingerprint'] != dataset_fingerprint:
        raise ValueError('Checkpoint belongs to a different dataset or split')
    if payload['sampler'].get('next_microstep') != payload['microstep'] or payload['scheduler'].get('completed_updates') != payload['step']:
        raise ValueError('Checkpoint sampling/schedule counters disagree')
    from .data import validate_codec_metadata
    k = validate_codec_metadata(payload['codec'])
    from .config import check_model_codec
    config = ModelConfig(**payload['model_config'])
    if config.n_codebooks != k:
        raise ValueError('Checkpoint model and codec disagree')
    check_model_codec(config, {'model': 'dac_24khz_8kbps_0.0.4', **payload['codec']})
    return payload


def load_model(path, *, device='cpu', dataset_fingerprint=None):
    payload = read_checkpoint(path, dataset_fingerprint=dataset_fingerprint)
    config = ModelConfig(**payload['model_config'])
    model = AudioAR(config)
    model.load_state_dict(payload['model'], strict=True)
    return model.to(device).eval(), payload
