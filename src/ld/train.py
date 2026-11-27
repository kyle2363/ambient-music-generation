"""Latent diffusion trainer (foreground only; sustained runs need the user's
readiness). Every random draw is a function of (seed, completed update), so a
resumed run continues exactly. Checkpoints are plain dictionaries loaded with
weights_only=True. EMA weights are kept for sampling (allowed in src/ld only).
Never imports diffusers: audio is decoded by src.ld.generate.

    .venv-ar/Scripts/python.exe -m src.ld.train --config configs/ld_v1_small.json --device cuda --max-minutes 180
    .venv-ar/Scripts/python.exe -m src.ld.train --config configs/ld_v1_small.json --device cuda --resume runs/ld_v1_small/last.pt

init_from in a config warm-starts a new run on the same corpus with model and
EMA weights, a fresh optimizer, and a fresh schedule. The window length may
differ. With expand_depth_on_init, the model can also append identity blocks.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, asdict, field, replace
import json
import math
import os
from pathlib import Path
import time

import torch

from src.ar.data import atomic_json, atomic_replace, file_hash
from .data import LatentStore
from .flow import EVAL_LEVELS, flow_loss, prefix_mask
from .model import LatentDiT, LDModelConfig


@dataclass(frozen=True)
class LDTrainConfig:
    model: LDModelConfig = field(default_factory=LDModelConfig)
    manifest: str = 'data/sao_latents_v1/manifest.json'
    out_dir: str = 'runs/ld_v1_small'
    frames: int = 640
    batch_size: int = 32
    max_steps: int = 60000
    warmup_steps: int = 1000
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    prefix_probability: float = 0.5
    prefix_max_fraction: float = 0.5
    seed: int = 42
    bf16: bool = True
    eval_every: int = 1000
    save_every: int = 500
    snapshot_every: int = 10000
    eval_windows: int = 64
    init_from: str | None = None    # warm start: model and EMA weights of another run, fresh optimizer
    expand_depth_on_init: bool = False

    def __post_init__(self):
        if self.expand_depth_on_init and not self.init_from:
            raise ValueError('expand_depth_on_init requires init_from')

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values['model'] = LDModelConfig(**values.get('model', {}))
        return cls(**values)

    def to_dict(self):
        return asdict(self)


def learning_rate(step, cfg):
    if step < cfg.warmup_steps:
        return cfg.lr*(step+1)/cfg.warmup_steps
    progress = min(1., (step-cfg.warmup_steps)/max(1, cfg.max_steps-cfg.warmup_steps))
    return cfg.min_lr+(cfg.lr-cfg.min_lr)*.5*(1+math.cos(math.pi*progress))


def generator_for(seed, step, salt=0):
    return torch.Generator().manual_seed((seed*1_000_003+step)*7+salt)


def save_checkpoint(path, *, model, ema, optimizer, step, cfg, fingerprint, metrics):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    torch.save({'format': 'ld_checkpoint_v1', 'model': model.state_dict(), 'ema': ema.state_dict(),
                'optimizer': optimizer.state_dict() if optimizer else None, 'step': step,
                'train_config': cfg.to_dict(), 'dataset_fingerprint': fingerprint,
                'metrics': metrics}, temporary)
    atomic_replace(temporary, path)


def load_checkpoint(path, device='cpu'):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get('format') != 'ld_checkpoint_v1':
        raise ValueError(f'{path} is not a latent-diffusion checkpoint')
    return payload


def _load_expanded_depth(target, state, source_layers):
    new_weights = {}
    for index in range(source_layers, len(target.blocks)):
        block = target.blocks[index]
        # Zero the two residual outputs so the block starts as an identity.
        torch.nn.init.zeros_(block.out.weight)
        torch.nn.init.zeros_(block.down.weight)
        new_weights.update({f'blocks.{index}.{name}': value for name, value in block.state_dict().items()})
    if state.keys() & new_weights.keys():
        raise ValueError('init_from checkpoint contains blocks beyond its configured depth')
    target.load_state_dict({**state, **new_weights}, strict=True)


def model_from_checkpoint(path, device='cpu', weights='ema'):
    # Copy only the requested model into device memory; optimizer state stays on CPU.
    payload = load_checkpoint(path)
    cfg = LDTrainConfig.from_dict(payload['train_config'])
    model = LatentDiT(cfg.model).to(device)
    model.load_state_dict(payload[weights], strict=True)
    return model.eval(), payload, cfg


@torch.no_grad()
def evaluate(model, store, windows, cfg, device):
    """Velocity loss per fixed noise level on fixed windows with fixed noise."""
    model.eval()
    results = {}
    for level in EVAL_LEVELS:
        total, n = 0., 0
        for i in range(0, len(windows), cfg.batch_size):
            part = windows[i:i+cfg.batch_size]
            x0 = torch.stack([store.window(g, s, cfg.frames) for g, s in part]).to(device)
            gen = generator_for(cfg.seed, i, salt=int(level*100)+1000)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                loss = flow_loss(model, x0, gen, t=torch.full((len(part),), level))
            total, n = total+float(loss)*len(part), n+len(part)
        results[f'{level:.1f}'] = total/n
    results['mean'] = sum(results.values())/len(EVAL_LEVELS)
    return results


def train(cfg, *, device='cpu', resume=None, max_minutes=None, stop_after=None):
    device = torch.device(device)
    store = LatentStore(cfg.manifest)
    if store.dim != cfg.model.latent_dim:
        raise ValueError('Model and latent corpus disagree on latent size')
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not resume and (out/'last.pt').exists():
        raise ValueError('Run directory already has a checkpoint; use --resume or a new --out-dir')
    torch.manual_seed(cfg.seed)
    model = LatentDiT(cfg.model).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    decay, other = [], []
    for p in model.parameters():
        (decay if p.ndim >= 2 else other).append(p)
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': cfg.weight_decay},
                                   {'params': other, 'weight_decay': 0.}], lr=cfg.lr, betas=(.9, .99),
                                  fused=device.type == 'cuda')
    step, metrics = 0, {}
    if resume:
        payload = load_checkpoint(resume)                  # on the CPU: tensors are copied into place
        saved = {k: v for k, v in LDTrainConfig.from_dict(payload['train_config']).to_dict().items() if k != 'out_dir'}
        if saved != {k: v for k, v in cfg.to_dict().items() if k != 'out_dir'}:
            raise ValueError('Resume requires the original training configuration')
        if payload['dataset_fingerprint'] != store.fingerprint:
            raise ValueError('Latent corpus changed since this run started')
        model.load_state_dict(payload['model'], strict=True)
        ema.load_state_dict(payload['ema'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        step, metrics = payload['step'], payload['metrics']
        del payload
    elif cfg.init_from:
        payload = load_checkpoint(cfg.init_from)
        source_model = LDTrainConfig.from_dict(payload['train_config']).model
        if payload['dataset_fingerprint'] != store.fingerprint:
            raise ValueError('init_from checkpoint was trained on another latent corpus')
        info = {}
        if cfg.expand_depth_on_init:
            if (not 0 < source_model.n_layers < cfg.model.n_layers
                    or replace(source_model, n_layers=cfg.model.n_layers) != cfg.model):
                raise ValueError('Depth expansion requires more layers and an otherwise identical model configuration')
            _load_expanded_depth(model, payload['model'], source_model.n_layers)
            _load_expanded_depth(ema, payload['ema'], source_model.n_layers)
            info['source_layers'] = source_model.n_layers
            info['target_layers'] = cfg.model.n_layers
            print(f'Expanded depth from {source_model.n_layers} to {cfg.model.n_layers} layers', flush=True)
        else:
            if source_model != cfg.model:
                raise ValueError('init_from checkpoint has a different model configuration')
            model.load_state_dict(payload['model'], strict=True)
            ema.load_state_dict(payload['ema'], strict=True)
        info.update(path=str(Path(cfg.init_from).resolve()), step=payload['step'], sha256=file_hash(cfg.init_from))
        atomic_json(out/'init_from.json', info)
        print(f'Warm start from {cfg.init_from} (update {payload["step"]}); fresh optimizer and schedule', flush=True)
        del payload
    params = sum(p.numel() for p in model.parameters())
    atomic_json(out/'config.json', {**cfg.to_dict(), 'parameters': params, 'dataset_fingerprint': store.fingerprint})
    windows = store.eval_windows('val', cfg.frames, cfg.eval_windows)
    print(f'{params/1e6:.1f}M parameters; {len(store.eligible("train", cfg.frames)[0])} training songs; '
          f'{len(windows)} validation windows; starting at update {step}', flush=True)

    def save(path):
        save_checkpoint(path, model=model, ema=ema, optimizer=optimizer, step=step, cfg=cfg,
                        fingerprint=store.fingerprint, metrics=metrics)

    def log(record):
        with (out/'metrics.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record)+'\n')

    if step == 0:
        initial = evaluate(model, store, windows, cfg, device)
        log({'kind': 'validation', 'step': 0, **initial})
        print(f'Initial validation loss {initial["mean"]:.4f}', flush=True)
    started, last_print, window_loss, window_n = time.perf_counter(), time.perf_counter(), 0., 0
    limit = min(cfg.max_steps, step+stop_after) if stop_after is not None else cfg.max_steps
    model.train()
    try:
        while step < limit:
            if max_minutes and time.perf_counter()-started >= max_minutes*60:
                print('Time budget reached', flush=True)
                break
            for group in optimizer.param_groups:
                group['lr'] = learning_rate(step, cfg)
            gen = generator_for(cfg.seed, step)
            x0 = store.train_batch(cfg.batch_size, cfg.frames, cfg.seed, step).to(device, non_blocking=True)
            prefix = prefix_mask(cfg.batch_size, cfg.frames, gen, cfg.prefix_probability, cfg.prefix_max_fraction,
                                 device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg.bf16):
                loss = flow_loss(model, x0, gen, prefix=prefix)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at update {step}')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if not torch.isfinite(norm):
                raise FloatingPointError(f'Nonfinite gradient at update {step}')
            optimizer.step()
            with torch.no_grad():
                for e, p in zip(ema.parameters(), model.parameters()):
                    e.lerp_(p, 1-cfg.ema_decay)
            step += 1
            window_loss, window_n = window_loss+loss.item(), window_n+1
            if time.perf_counter()-last_print > 60 or step == limit:
                rate = window_n/(time.perf_counter()-last_print)
                print(f'update {step} loss {window_loss/window_n:.4f} lr {learning_rate(step-1, cfg):.2e} '
                      f'| {rate:.2f} updates/s', flush=True)
                log({'kind': 'train', 'step': step, 'loss': window_loss/window_n, 'updates_per_second': rate})
                last_print, window_loss, window_n = time.perf_counter(), 0., 0
            if step % cfg.eval_every == 0:
                metrics = {'step': step, 'ema': evaluate(ema, store, windows, cfg, device)}
                log({'kind': 'validation', 'step': step, **metrics['ema']})
                print(f'validation (EMA) update {step}: mean {metrics["ema"]["mean"]:.4f} '
                      + ' '.join(f't={k} {v:.3f}' for k, v in metrics['ema'].items() if k != 'mean'), flush=True)
                model.train()
            if step % cfg.save_every == 0:
                save(out/'last.pt')
            if step % cfg.snapshot_every == 0:
                save(out/f'step_{step:06d}.pt')
    except KeyboardInterrupt:
        print('\nStopped; the last saved checkpoint is kept (rerun with --resume).', flush=True)
        raise SystemExit(130)
    save(out/'last.pt')
    print(f'Saved {out/"last.pt"} at update {step}', flush=True)
    return {'step': step, 'metrics': metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume')
    parser.add_argument('--out-dir')
    parser.add_argument('--max-minutes', type=float, help='Stop and save after this much training time')
    parser.add_argument('--stop-after', type=int, help='Stop after N updates (smoke checks)')
    parser.add_argument('--memory-fraction', type=float,
                        help='Cap PyTorch at this fraction of GPU memory, so an overflow fails with an error '
                             'instead of spilling into shared system memory and crawling')
    args = parser.parse_args()
    values = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.out_dir:
        values['out_dir'] = args.out_dir
    if args.memory_fraction and torch.device(args.device).type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    train(LDTrainConfig.from_dict(values), device=args.device, resume=args.resume, max_minutes=args.max_minutes,
          stop_after=args.stop_after)


if __name__ == '__main__':
    main()
