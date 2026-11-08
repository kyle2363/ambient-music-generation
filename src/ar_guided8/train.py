"""Foreground-only slow-guide training. Requires a separately prepared bank."""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from src.ar.checkpoint import rng_state, restore_rng
from src.ar.config import ModelConfig, TrainConfig
from src.ar.data import CodeStore, atomic_json, file_hash, fingerprint
from src.ar.pattern import delayed_pattern, masked_metrics
from src.ar.train import learning_rate, optimizer_for
from src.ar_guided.guide import RECIPE, control, normalize
from src.ar_guided.model import GuidedAR

TYPE = 'oracle_slow_guide_ar_dac8_v1'


def implementation_hash():
    digest = hashlib.sha256()
    for directory in (Path(__file__).parent, Path(__file__).parent.parent/'ar_guided', Path(__file__).parent.parent/'ar'):
        digest.update(directory.name.encode())
        for path in sorted(directory.glob('*.py')):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


class Bank:
    def __init__(self, directory, store):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory/'bank.json').read_text())
        m = self.metadata
        if fingerprint({k: v for k, v in m.items() if k != 'fingerprint'}) != m['fingerprint']:
            raise ValueError('Bank fingerprint differs')
        if set(m['stats']) != {'energy_mean', 'energy_std'} or not all(math.isfinite(v) for v in m['stats'].values()) or m['stats']['energy_std'] < 1:
            raise ValueError('Invalid normalization statistics')
        plan = m['plan']
        if fingerprint({k: v for k, v in plan.items() if k != 'fingerprint'}) != plan['fingerprint']:
            raise ValueError('Plan fingerprint differs')
        if plan['source_fingerprint'] != store.fingerprint or store.n_codebooks != 8 or plan['recipe'] != RECIPE:
            raise ValueError('Eight-book bank requires its exact original DAC8 source')
        if plan['codec'] != store.manifest['codec']:
            raise ValueError('Guide and target codec differ')
        provenance = m.get('statistics_provenance')
        if plan.get('format') == 'slow_guide_plan_v2':
            if not provenance or provenance['bank'] != plan['frozen_bank'] or provenance['stats'] != m['stats'] or provenance['training_source_fingerprint'] != plan['source_fingerprint']:
                raise ValueError('Normalization provenance differs')
        self.rows, self.guides = plan['rows'], {}
        for row in self.rows:
            if row['split'] not in ('train', 'val') or row['group'] not in store.manifest['splits'][row['split']]:
                raise ValueError('Invalid guide split')
            key = fingerprint(row)
            path = self.directory/'items'/f'{key}.pt'
            if file_hash(path) != m['item_hashes'][key]:
                raise ValueError('Guide item hash differs')
            item = torch.load(path, weights_only=True)
            raw = item['raw']
            if item['descriptor'] != row or item['plan'] != plan['fingerprint'] or raw.shape != (32, 13) or not torch.isfinite(raw).all():
                raise ValueError('Malformed guide item')
            self.guides[key] = normalize(raw, m['stats'])
        self.train_rows = [r for r in self.rows if r['split'] == 'train']
        self.train_groups = sorted({r['group'] for r in self.train_rows})
        self.crops_by_group = {g: sorted([r for r in self.train_rows if r['group'] == g], key=lambda r: r['start']) for g in self.train_groups}
        self.val_rows = [r for r in self.rows if r['split'] == 'val']
        if not self.train_rows or not self.val_rows:
            raise ValueError('Guide bank needs both splits')

    def descriptors(self, seed, microstep, batch_size):
        rows = []
        for slot in range(batch_size):
            digest = hashlib.blake2b(f'{seed}:{microstep}:{slot}'.encode(), digest_size=16).digest()
            source = random.Random(int.from_bytes(digest, 'little')).choice(self.train_groups)
            crop_rng = random.Random(f'crop:{seed}:{microstep}:{slot}')
            rows.append(crop_rng.choice(self.crops_by_group[source]))
        return rows

    def batch(self, rows, device):
        return torch.stack([self.guides[fingerprint(r)] for r in rows]).to(device)


def drop_training_guide(guide, *, seed, microstep):
    result = guide.clone()
    for slot in range(guide.size(0)):
        draw = random.Random(f'guide:{seed}:{microstep}:{slot}').random()
        if draw < .25:
            result[slot] = 0
        elif draw < .5:
            result[slot, 8:] = 0
    return result


def loss_for(model, codes, lengths, guide):
    sequence, valid = delayed_pattern(codes, lengths)
    return masked_metrics(model(sequence[:, :-1], guide=guide), sequence[:, 1:], valid[:, 1:])


def save(path, model, optimizer, config, bank, store, step, microstep, valid_tokens):
    payload = {'type': TYPE, 'model_config': asdict(model.config), 'model': model.state_dict(),
               'train_config': config.to_dict(), 'bank_fingerprint': bank.metadata['fingerprint'],
               'dataset_fingerprint': store.fingerprint, 'codec': store.manifest['codec'],
               'recipe': RECIPE, 'implementation': implementation_hash(), 'rng': rng_state(),
               'step': step, 'microstep': microstep, 'valid_tokens': valid_tokens,
               'optimizer': optimizer.state_dict(),
               'statistics_provenance': bank.metadata.get('statistics_provenance'),
               'bank_plan': bank.metadata['plan']['fingerprint']}
    path = Path(path)
    torch.save(payload, path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)


def load(path, *, device='cpu', bank=None, store=None, extend_to=None):
    p = torch.load(path, map_location='cpu', weights_only=True)
    implementation_matches = p.get('implementation') == implementation_hash()
    extension_matches = False  # Historical experiments execute only through the frozen v1 path.
    if p.get('type') != TYPE or p.get('recipe') != RECIPE or not (implementation_matches or extension_matches):
        raise ValueError('Wrong experiment, guide recipe, or implementation')
    if bank and p['bank_fingerprint'] != bank.metadata['fingerprint']:
        raise ValueError('Checkpoint guide bank changed')
    if store and (p['dataset_fingerprint'] != store.fingerprint or p['codec'] != store.manifest['codec']):
        raise ValueError('Checkpoint data or codec changed')
    cfg = TrainConfig(**{**p['train_config'], 'model': ModelConfig(**p['train_config']['model'])})
    if cfg.model.n_codebooks != 8 or p['model_config'] != asdict(cfg.model) or p['microstep'] != p['step']*cfg.grad_accum:
        raise ValueError('Incomplete checkpoint or architecture mismatch')
    model = GuidedAR(cfg.model)
    model.load_state_dict(p['model'], strict=True)
    return model.to(device).eval(), p


@torch.inference_mode()
def evaluate(model, store, bank, config, device, *, training=False):
    was_training = model.training
    model.eval()
    results = {}
    try:
        rows = ([min(bank.crops_by_group[g], key=lambda r: abs(r['start']-(store.groups[g]['frames']-600)//2)) for g in bank.train_groups] if training else bank.val_rows)[:config.eval_windows]
        for condition in ('correct', 'shuffled', 'none'):
            sums = torch.zeros(model.config.n_codebooks, dtype=torch.float64)
            counts = torch.zeros_like(sums)
            for start in range(0, len(rows), config.batch_size):
                batch = rows[start:start+config.batch_size]
                codes, lengths = store.batch(batch, 600)
                guide = control(bank.batch(batch, device), condition, seed=137)
                # Only raw frames 150:600 enter validation CE, despite delayed heads.
                sequence, mask = delayed_pattern(codes.to(device), lengths.to(device))
                raw_frame = torch.arange(sequence.size(1), device=device)[:, None]-1-torch.arange(model.config.n_codebooks, device=device)
                mask &= (raw_frame >= 150)[None]
                with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=config.bf16 and str(device).startswith('cuda')):
                    _, ce, _, count = masked_metrics(model(sequence[:, :-1], guide=guide), sequence[:, 1:], mask[:, 1:])
                sums += (ce.double()*count).cpu()
                counts += count.cpu()
            results[condition] = {'ce': float((sums/counts).mean()), 'per_codebook_ce': (sums/counts).tolist(), 'windows': len(rows)}
        return results
    finally:
        model.train(was_training)


def train(config, bank_dir, *, device='cpu', resume=None, stop_after=2000, max_wall_seconds=None, extend_to=None):
    if config.seconds != 8 or config.prompt_seconds != 2 or config.model.n_codebooks != 8 or config.sample_every:
        raise ValueError('Experiment requires eight books, eight seconds, two-second prompt, explicit listening exports')
    if stop_after < 1 or (max_wall_seconds is not None and max_wall_seconds <= 0):
        raise ValueError('Invalid training bounds')
    if extend_to is not None and (not resume or extend_to <= config.max_steps):
        raise ValueError('Extension requires a checkpoint and a larger total step count')
    torch.set_num_threads(2)
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    store = CodeStore(config.manifest)
    bank = Bank(bank_dir, store)
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not resume and (out/'last.pt').exists():
        raise ValueError('Run already exists; choose new output or explicitly resume this experiment')
    model = GuidedAR(config.model).to(device)
    optimizer = optimizer_for(model, config)
    step = microstep = valid_tokens = 0
    if resume:
        model, p = load(resume, device=device, bank=bank, store=store, extend_to=extend_to)
        saved_config = {k: v for k, v in p['train_config'].items() if k != 'out_dir'}
        requested_config = {k: v for k, v in config.to_dict().items() if k != 'out_dir'}
        if saved_config != requested_config:
            raise ValueError('Resume configuration changed')
        if extend_to is not None:
            config = replace(config, max_steps=extend_to)
        optimizer = optimizer_for(model, config)
        optimizer.load_state_dict(p['optimizer'])
        step, microstep, valid_tokens = p['step'], p['microstep'], p['valid_tokens']
        restore_rng(p['rng'])
    atomic_json(out/'config.json', config.to_dict())
    def persist(path):
        save(path, model, optimizer, config, bank, store, step, microstep, valid_tokens)
    def log(record):
        with (out/'metrics.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps({'step': step, **record}, allow_nan=False)+'\n')
    if step == 0:
        log({'validation': evaluate(model, store, bank, config, device)})
        persist(out/'last.pt')
    history = [json.loads(line) for line in (out/'metrics.jsonl').read_text().splitlines()]
    checks = [r for r in history if 'validation' in r]
    best = min((r['validation']['correct']['ce'] for r in checks), default=float('inf'))
    bad_checks = 0
    for record in reversed(checks):
        if record['step'] < 2000 or record['validation']['correct']['ce'] < best + .02:
            break
        bad_checks += 1
    started = time.monotonic()
    limit = min(extend_to or config.max_steps, step+stop_after)
    initial_extension_lr = (optimizer.param_groups[0]['lr'] if extend_to else None)
    extension_start = step
    try:
        while step < limit:
            if max_wall_seconds and time.monotonic()-started >= max_wall_seconds:
                break
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                if extend_to:
                    progress = min(1.0, (step-extension_start+1) / max(1, extend_to-extension_start))
                    group['lr'] = config.min_lr + (initial_extension_lr-config.min_lr)*0.5*(1+math.cos(progress*math.pi))
                else:
                    group['lr'] = learning_rate(step, config)
            sources = []
            for _ in range(config.grad_accum):
                rows = bank.descriptors(config.seed, microstep, config.batch_size)
                codes, lengths = store.batch(rows, 600)
                guide = drop_training_guide(bank.batch(rows, device), seed=config.seed, microstep=microstep)
                with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=config.bf16 and str(device).startswith('cuda')):
                    loss, _, _, count = loss_for(model, codes.to(device), lengths.to(device), guide)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss before optimizer update')
                (loss/config.grad_accum).backward()
                valid_tokens += int(count.sum())
                microstep += 1
                sources.extend(rows)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            log({'loss_last_microbatch': float(loss.detach()), 'gradient_norm': float(norm),
                 'microstep': microstep, 'valid_tokens': valid_tokens, 'sources': sources,
                 'elapsed_seconds': time.monotonic()-started,
                 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20 if str(device).startswith('cuda') else 0})
            if step % config.eval_every == 0:
                validation = evaluate(model, store, bank, config, device)
                log({'validation': validation, 'fixed_training': evaluate(model, store, bank, config, device, training=True)})
                ce = validation['correct']['ce']
                if ce < best:
                    best = ce
                    persist(out/'best.pt')
                bad_checks = bad_checks+1 if step >= 2000 and ce >= best+.02 else 0
                print(f'step {step}: {validation}', flush=True)
            if step in (2000, 5000):
                persist(out/f'review_{step:06d}.pt')
            if bad_checks >= 3:
                persist(out/'last.pt')
                log({'stopped': 'three validation checks at least 0.02 above best; listening required'})
                break
            if step % config.save_every == 0:
                persist(out/f'step_{step:06d}.pt')
                persist(out/'last.pt')
        persist(out/'last.pt')
    except BaseException as exc:
        atomic_json(out/'interrupted.json', {'step': step, 'microstep': microstep,
                    'error': str(exc), 'resume': 'last completed saved boundary only; partial gradients discarded'})
        raise
    return {'step': step, 'microstep': microstep, 'listening_required': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/ar_guided8.json')
    p.add_argument('--bank', default='data/ar_guide_bank_phase1_b_final')
    p.add_argument('--device', default='cpu')
    p.add_argument('--resume')
    p.add_argument('--stop-after', type=int, default=2000)
    p.add_argument('--max-wall-seconds', type=float)
    p.add_argument('--extend-to', type=int, help='Explicitly extend a completed compatible checkpoint to this total step count')
    a = p.parse_args()
    print(train(TrainConfig.load(a.config), a.bank, device=a.device, resume=a.resume,
                stop_after=a.stop_after, max_wall_seconds=a.max_wall_seconds, extend_to=a.extend_to))


if __name__ == '__main__':
    main()
