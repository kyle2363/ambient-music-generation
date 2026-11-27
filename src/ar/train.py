from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import random
import time
import uuid

import torch

from .checkpoint import load_model, restore_rng, save_checkpoint
from .config import TrainConfig
from .data import CodeStore, atomic_json, file_hash
from .model import AudioAR
from .pattern import delayed_pattern, masked_metrics


def learning_rate(completed_updates, config):
    update = completed_updates+1
    if config.warmup_steps and update <= config.warmup_steps:
        return config.lr*update/config.warmup_steps
    progress = min(1.0, max(0.0, (update-config.warmup_steps)/max(1, config.max_steps-config.warmup_steps)))
    return config.min_lr + (config.lr-config.min_lr)*0.5*(1+math.cos(math.pi*progress))


def optimizer_for(model, config):
    matrix, other = [], []
    for parameter in model.parameters():
        (matrix if parameter.ndim >= 2 else other).append(parameter)
    return torch.optim.AdamW([{'params': matrix, 'weight_decay': config.weight_decay},
                              {'params': other, 'weight_decay': 0.0}],
                             lr=config.lr, betas=(.9, .95),
                             fused=True if next(model.parameters()).is_cuda else None)


def predict_batch(model, codes, lengths, store=None, descriptors=None):
    sequence, mask = delayed_pattern(codes, lengths, model.config.vocab_size)
    time = None
    if model.config.time_conditioning:
        from .conditioning import batch_buckets
        time = batch_buckets(store, descriptors, sequence.size(1)-1, device=codes.device)
    return masked_metrics(model(sequence[:, :-1], time_buckets=time), sequence[:, 1:], mask[:, 1:])


@torch.inference_mode()
def evaluate(model, store, descriptors, frames, *, batch_size=4, bf16=False, unigram=None):
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    k = model.config.n_codebooks
    total_ce = torch.zeros(k, dtype=torch.float64)
    total_correct, total_count = torch.zeros_like(total_ce), torch.zeros_like(total_ce)
    base_ce = torch.zeros_like(total_ce)
    try:
        for start in range(0, len(descriptors), batch_size):
            chunk = descriptors[start:start+batch_size]
            codes, lengths = store.batch(chunk, frames)
            codes, lengths = codes.to(device), lengths.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == 'cuda'):
                _, per_cb, correct, counts = predict_batch(model, codes, lengths, store, chunk)
            total_ce += (per_cb.double()*counts).cpu()
            total_correct += correct.cpu()
            total_count += counts.cpu()
            if unigram is not None:
                valid = torch.arange(frames, device=device)[None] < lengths[:, None]
                for cb in range(k):
                    tokens = codes[..., cb][valid].cpu()
                    base_ce[cb] += -unigram[cb, tokens].log().double().sum()
        if bool((total_count == 0).any()):
            raise ValueError('Evaluation set has no valid tokens')
        result = {'ce': float((total_ce/total_count).mean()),
                  'per_codebook_ce': (total_ce/total_count).tolist(),
                  'per_codebook_accuracy': (total_correct/total_count).tolist(),
                  'windows': len(descriptors)}
        if unigram is not None:
            result['unigram_ce'] = float((base_ce/total_count).mean())
            result['per_codebook_unigram_ce'] = (base_ce/total_count).tolist()
        return result
    finally:
        model.train(was_training)


def train_unigram(store):
    import numpy as np
    counts = np.ones((store.n_codebooks, store.vocab_size), dtype=np.float64)  # Laplace smoothing, train only.
    for group_id in store.manifest['splits']['train']:
        group = store.groups[group_id]
        for member in [group, *group.get('variants', [])]:
            codes = store.array[member['offset']:member['offset']+member['frames']]
            for cb in range(store.n_codebooks):
                counts[cb] += np.bincount(codes[:, cb], minlength=store.vocab_size)
    return torch.from_numpy(counts/counts.sum(-1, keepdims=True))


def append_metrics(path, *, kind, run_id, step, valid_tokens=0, train=None, validation=None,
                   lr=None, gradient_norm=None, elapsed=None, throughput=None, memory=None, source=None):
    record = {'kind': kind, 'run_id': run_id, 'step': step, 'valid_tokens': valid_tokens,
              'train': train, 'validation': validation, 'lr': lr, 'gradient_norm': gradient_norm,
              'elapsed_seconds': elapsed, 'valid_tokens_per_second': throughput,
              'peak_allocated_mib': memory, 'source': source}
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps(record, allow_nan=False)+'\n')


def export_samples(model, store, config, step, device):
    from .audio import audio_summary, code_summary, quiet_summary
    from .codecs import make_codec, write_wav
    from .sampling import sample_codes
    frames = math.ceil(config.seconds*store.frame_rate)
    prompts = sample_prompt_descriptors(store, frames, config.prompt_sample_count)
    directory = Path(config.out_dir)/'samples'/f'step_{step:06d}'
    directory.mkdir(parents=True, exist_ok=True)
    codec = make_codec(store.manifest['codec'], device=device)
    report = []
    for kind, count in (('unconditional', config.sample_count), ('continuation', config.prompt_sample_count)):
        for i in range(count):
            prompt = None
            descriptor = None
            if kind == 'continuation':
                descriptor = prompts[i]
                ref, lengths = store.batch([descriptor], frames)
                prompt_frames = min(int(config.prompt_seconds*store.frame_rate), int(lengths[0]))
                prompt = ref[:, :prompt_frames].to(device)
            codes = sample_codes(model, frames, prompt=prompt, seed=config.seed+i)
            audio = codec.decode(codes, samples=round(config.seconds*codec.sample_rate))
            filename = f'{kind}_{i:02d}.wav'
            write_wav(directory/filename, audio, codec.sample_rate)
            generated_from = round((prompt.size(1) if prompt is not None else 0)/store.frame_rate*codec.sample_rate)
            report.append({'file': filename, 'seed': config.seed+i, 'prompt': descriptor,
                           'audio': audio_summary(audio),
                           'generated_quiet': quiet_summary(audio[generated_from:], codec.sample_rate),
                           'codebooks': code_summary(codes),
                           'generated_codebooks': code_summary(codes[:, prompt.size(1) if prompt is not None else 0:])})
    atomic_json(directory/'report.json', report)
    del codec
    return {kind: sum(r['generated_quiet']['quiet_fraction'] for r in rows)/len(rows)
            for kind in ('unconditional', 'continuation')
            if (rows := [r for r in report if r['file'].startswith(kind)])}


def sample_prompt_descriptors(store, frames, count):
    """One mid-song window from each of `count` validation songs spread evenly
    through the sorted validation list (fixed across checkpoints and runs)."""
    windows = store.evaluation_descriptors('val', frames)
    songs = windows[1::3]  # evaluation_descriptors gives each song at .1/.5/.9
    if count <= len(songs):
        return [songs[(i*len(songs))//count] for i in range(count)]
    fallback = songs + windows[0::3] + windows[2::3]  # tiny splits: reuse other windows
    return [fallback[i % len(fallback)] for i in range(count)]


def train(config: TrainConfig, *, device='cpu', resume=None, stop_after=None, compile_model=False,
          max_wall_seconds=None, finalize=True, extend_steps=None):
    """No background training. stop_after/deadline bound smoke and resume checks."""
    if stop_after is not None and stop_after < 1:
        raise ValueError('stop_after must be positive')
    if max_wall_seconds is not None and max_wall_seconds <= 0:
        raise ValueError('max_wall_seconds must be positive')
    if extend_steps is not None:
        if not resume or extend_steps <= 0:
            raise ValueError("--extend-steps requires --resume and a positive update count")
        from .checkpoint import read_checkpoint
        previous = read_checkpoint(resume)
        config = replace(config, max_steps=previous["step"]+extend_steps)
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable')
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    store = CodeStore(config.manifest)
    if config.model.n_codebooks != store.n_codebooks:
        raise ValueError('Training model and cache codebook counts disagree')
    from .config import check_model_codec
    check_model_codec(config.model, store.manifest['codec'])
    frames = math.ceil(config.seconds*store.frame_rate)
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not resume and (out/'last.pt').exists():
        raise ValueError('Run directory already has a checkpoint; use --resume or a new directory')
    model = AudioAR(config.model).to(device)
    optimizer = optimizer_for(model, config)
    step, microstep, valid_tokens = 0, 0, 0
    candidates, run_id = [], uuid.uuid4().hex[:12]
    if resume:
        model, checkpoint = load_model(resume, device=device, dataset_fingerprint=store.fingerprint)
        if checkpoint['codec'] != store.manifest['codec']:
            raise ValueError('Checkpoint and cache codec metadata disagree')
        saved_config, requested = checkpoint['train_config'].copy(), config.to_dict()
        # Normalize older saved model dicts (e.g. no frame_rate key) to current defaults.
        from dataclasses import asdict
        from .config import ModelConfig
        saved_config['model'] = asdict(ModelConfig(**saved_config['model']))
        # Checkpoints from before edge weighting existed trained with it off.
        # Likewise the end cutoff, added later.
        for key, value in (('edge_floor', 1.0), ('edge_start_seconds', 0.0), ('edge_end_seconds', 0.0),
                           ('exclude_end_seconds', 0.0), ('edge_end_floor', None), ('init_from', None)):
            saved_config.setdefault(key, value)
        saved_config.pop('out_dir', None)
        requested.pop('out_dir', None)
        # Audio monitoring does not change weights, the data schedule, or loss.
        for key in ('sample_every', 'sample_count', 'prompt_sample_count'):
            saved_config.pop(key, None)
            requested.pop(key, None)
        if extend_steps is not None:
            saved_config.pop('max_steps', None)
            requested.pop('max_steps', None)
        if saved_config != requested:
            raise ValueError('Resume requires the original training configuration (out_dir may change)')
        if checkpoint.get('optimizer') is None:
            raise ValueError('Checkpoint has no optimizer state for resumption')
        optimizer = optimizer_for(model, config)
        optimizer.load_state_dict(checkpoint['optimizer'])
        step, microstep, valid_tokens = checkpoint['step'], checkpoint['microstep'], checkpoint['valid_tokens']
        if microstep != step*config.grad_accum:
            raise ValueError('Checkpoint is not at a complete accumulation boundary')
        candidates = [c for c in checkpoint.get('best_candidates', []) if Path(c['path']).is_file()]
        run_id = checkpoint.get('run_id') or run_id
        restore_rng(checkpoint['rng'])
    elif config.init_from:
        source, payload = load_model(config.init_from, device=device, dataset_fingerprint=store.fingerprint)
        if payload['codec'] != store.manifest['codec']:
            raise ValueError('Warm-start checkpoint and cache codec metadata disagree')
        from dataclasses import asdict
        from .config import ModelConfig
        if asdict(ModelConfig(**payload['model_config'])) != asdict(config.model):
            raise ValueError('Warm start requires the identical model configuration')
        model.load_state_dict(source.state_dict(), strict=True)
        del source
        atomic_json(out/'init_from.json', {'path': str(Path(config.init_from).resolve()),
                                           'sha256': file_hash(config.init_from), 'step': payload['step'],
                                           'run_id': payload.get('run_id'),
                                           'train_config': payload['train_config']})
    atomic_json(out/'config.json', config.to_dict())
    eval_descriptors = store.evaluation_descriptors('val', frames)[:config.eval_windows]
    started = time.perf_counter()
    initial_tokens = valid_tokens
    last_metrics = {}

    def save(path):
        save_checkpoint(path, model, codec=store.manifest['codec'], dataset_fingerprint=store.fingerprint,
                        train_config=config.to_dict(), optimizer=optimizer, step=step, microstep=microstep,
                        valid_tokens=valid_tokens, metrics=last_metrics, best_candidates=candidates, run_id=run_id)

    if step == 0:
        baseline = evaluate(model, store, eval_descriptors, frames, batch_size=config.batch_size,
                            bf16=config.bf16, unigram=train_unigram(store))
        append_metrics(out/'metrics.jsonl', kind='initial_validation', run_id=run_id, step=step, validation=baseline)
        print(f'Initial validation CE {baseline["ce"]:.4f}; unigram CE {baseline["unigram_ce"]:.4f}', flush=True)
    limit = min(config.max_steps, step+stop_after) if stop_after else config.max_steps
    model.train()
    # Checkpoints, evaluation and sampling keep using the eager module (no _orig_mod keys).
    train_model = torch.compile(model) if compile_model else model
    try:
        while step < limit:
            if max_wall_seconds and time.perf_counter()-started >= max_wall_seconds:
                break
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step, config)
            for group in optimizer.param_groups:
                group['lr'] = lr
            ce_sums = torch.zeros(config.model.n_codebooks, device=device)
            correct_sums, count_sums = torch.zeros_like(ce_sums), torch.zeros_like(ce_sums)
            batch_sources = []
            for _ in range(config.grad_accum):
                descriptors = store.training_descriptors(seed=config.seed, microstep=microstep,
                    batch_size=config.batch_size, frames=frames, fixed_groups=config.fixed_train_groups,
                    fixed_start=config.fixed_start_frame, by_duration=config.sample_by_duration,
                    edge_floor=config.edge_floor, edge_start_seconds=config.edge_start_seconds,
                    edge_end_seconds=config.edge_end_seconds,
                    exclude_end_seconds=config.exclude_end_seconds, edge_end_floor=config.edge_end_floor)
                codes, lengths = store.batch(descriptors, frames)
                codes, lengths = codes.to(device), lengths.to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config.bf16 and device.type == 'cuda'):
                    loss, per_cb, correct, counts = predict_batch(train_model, codes, lengths, store, descriptors)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss; weights were not updated')
                (loss/config.grad_accum).backward()
                ce_sums += per_cb.detach()*counts
                correct_sums += correct
                count_sums += counts
                batch_sources.extend(descriptors)
                microstep += 1
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            valid_tokens += int(count_sums.sum())
            elapsed = time.perf_counter()-started
            train_metrics = {'ce': float((ce_sums/count_sums).mean()),
                             'per_codebook_ce': (ce_sums/count_sums).tolist(),
                             'per_codebook_accuracy': (correct_sums/count_sums).tolist()}
            memory = torch.cuda.max_memory_allocated(device)/2**20 if device.type == 'cuda' else 0
            last_metrics = {'train': train_metrics}
            append_metrics(out/'metrics.jsonl', kind='train', run_id=run_id, step=step, valid_tokens=valid_tokens,
                           train=train_metrics, lr=lr, gradient_norm=float(gradient_norm), elapsed=elapsed,
                           throughput=(valid_tokens-initial_tokens)/max(elapsed, 1e-6), memory=memory,
                           source=batch_sources)
            if step == 1 or step % 100 == 0:
                print(f'step {step}/{config.max_steps} CE={train_metrics["ce"]:.4f} LR={lr:.2e}', flush=True)
            if step % config.eval_every == 0 or step == config.max_steps:
                validation = evaluate(model, store, eval_descriptors, frames,
                                      batch_size=config.batch_size, bf16=config.bf16)
                last_metrics['validation'] = validation
                append_metrics(out/'metrics.jsonl', kind='validation', run_id=run_id, step=step,
                               valid_tokens=valid_tokens, validation=validation, elapsed=time.perf_counter()-started)
                candidate = {'ce': validation['ce'], 'step': step, 'path': str((out/f'candidate_{step:06d}.pt').resolve())}
                if len(candidates) < 5 or validation['ce'] < max(c['ce'] for c in candidates):
                    candidates.append(candidate)
                    candidates.sort(key=lambda c: (c['ce'], c['step']))
                    discarded = candidates[5:]
                    candidates = candidates[:5]
                    save(candidate['path'])
                    for old in discarded:
                        old_path = Path(old['path']).resolve()
                        if old_path.parent == out.resolve() and old_path.name.startswith('candidate_'):
                            old_path.unlink(missing_ok=True)
                    if candidates[0] == candidate:
                        save(out/'best.pt')
                print(f'validation step {step}: CE={validation["ce"]:.4f}', flush=True)
            if step % config.save_every == 0:
                if step % (config.snapshot_every or config.save_every) == 0:
                    save(out/f'step_{step:06d}.pt')
                save(out/'last.pt')
            if config.sample_every and step % config.sample_every == 0 and (config.sample_count or config.prompt_sample_count):
                sample_started = time.perf_counter()
                quiet = export_samples(model, store, config, step, str(device))
                sample_seconds = time.perf_counter()-sample_started
                quiet_text = ', '.join(f'{k} {v:.0%} quiet' for k, v in quiet.items())
                print(f'Audio export: {config.sample_count+config.prompt_sample_count} samples in {sample_seconds:.1f}s ({quiet_text})', flush=True)
                append_metrics(out/'metrics.jsonl', kind='audio_export', run_id=run_id, step=step,
                               elapsed=time.perf_counter()-started,
                               source={'seconds': sample_seconds, 'count': config.sample_count+config.prompt_sample_count,
                                       'mean_quiet_fraction': quiet})
        save(out/'last.pt')
    except KeyboardInterrupt:
        # Only complete optimizer boundaries are resumable. Keep last.pt untouched.
        atomic_json(out/'interrupted.json', {'step': step, 'microstep': microstep,
                                            'message': 'Resume the latest completed checkpoint; partial gradients were discarded.'})
        raise
    except Exception as exc:
        atomic_json(out/'failure.json', {'step': step, 'microstep': microstep, 'error': str(exc),
                                        'peak_allocated_mib': torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else 0})
        raise
    if finalize and step == config.max_steps:
        full = store.evaluation_descriptors('val', frames)
        scores = []
        for candidate in candidates:
            selected, _ = load_model(candidate['path'], device=device, dataset_fingerprint=store.fingerprint)
            validation = evaluate(selected, store, full, frames, batch_size=config.batch_size, bf16=config.bf16)
            scores.append({**candidate, 'full_validation': validation})
            del selected
        if scores:
            chosen = min(scores, key=lambda c: c['full_validation']['ce'])
            import shutil
            shutil.copyfile(chosen['path'], out/'best.pt.tmp')
            (out/'best.pt.tmp').replace(out/'best.pt')
            atomic_json(out/'selection.json', {'selected': chosen, 'candidates': scores,
                                              'test_evaluated': False, 'listening_review_required': True})
    return {'step': step, 'microstep': microstep, 'completed': step == config.max_steps,
            'checkpoint': str(out/'last.pt'), 'metrics': last_metrics}


def main():
    parser = argparse.ArgumentParser(description='Train AR v2 in the foreground. Pilot/full runs require planning computer availability.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--resume')
    parser.add_argument('--extend-steps', type=int, help='Explicitly extend a resumed run by N updates; cosine schedule uses the new total')
    parser.add_argument('--stop-after', type=int, help='Bound this invocation to N additional optimizer updates')
    parser.add_argument('--max-wall-seconds', type=float, help='Stop at an optimizer boundary after this wall-time budget')
    parser.add_argument('--compile', action='store_true', help='torch.compile the training forward (needs triton; eval/sampling stay eager)')
    parser.add_argument('--no-finalize', action='store_true', help='Skip full-validation candidate selection in bounded checks')
    args = parser.parse_args()
    result = train(TrainConfig.load(args.config), device=args.device, resume=args.resume,
                   stop_after=args.stop_after, compile_model=args.compile, max_wall_seconds=args.max_wall_seconds, finalize=not args.no_finalize, extend_steps=args.extend_steps)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
