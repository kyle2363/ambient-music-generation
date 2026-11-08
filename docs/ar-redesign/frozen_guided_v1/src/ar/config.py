from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    n_codebooks: int = 4
    vocab_size: int = 1024
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 4
    ff_hidden: int = 1536
    dropout: float = 0.05
    max_seq_len: int = 2304
    rope_theta: float = 10000.0

    def __post_init__(self):
        for key in ('n_codebooks', 'vocab_size', 'd_model', 'n_layers', 'n_heads',
                    'n_kv_heads', 'ff_hidden', 'max_seq_len'):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError('Model width / query heads / KV heads must divide evenly')
        if (self.d_model // self.n_heads) % 2:
            raise ValueError('RoPE head width must be even')
        if not 0 <= self.dropout < 1 or not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError('Invalid dropout or RoPE theta')


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    manifest: str = 'data/ar_manifest.json'
    out_dir: str = 'runs/ar_base'
    seconds: float = 20.0
    batch_size: int = 4
    grad_accum: int = 8
    max_steps: int = 20000
    warmup_steps: int = 1000
    lr: float = 3e-4
    min_lr: float = 3e-5
    weight_decay: float = 0.01
    seed: int = 42
    bf16: bool = True
    eval_every: int = 500
    save_every: int = 500
    eval_windows: int = 64
    sample_every: int = 500
    sample_count: int = 1
    prompt_sample_count: int = 1
    prompt_seconds: float = 5.0
    # Bounded memorization only. Empty means normal deterministic song sampling.
    fixed_train_groups: int = 0
    fixed_start_frame: int = 750

    def __post_init__(self):
        for key in ('batch_size', 'grad_accum', 'max_steps', 'eval_every', 'save_every', 'eval_windows'):
            if not isinstance(getattr(self, key), int) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if self.warmup_steps < 0 or self.warmup_steps >= self.max_steps:
            raise ValueError('warmup_steps must be in [0, max_steps)')
        if not all(math.isfinite(x) for x in (self.seconds, self.lr, self.min_lr, self.weight_decay, self.prompt_seconds)):
            raise ValueError('Training settings must be finite')
        if not 0 < self.seconds <= 30 or not 0 <= self.min_lr <= self.lr or self.lr <= 0 or self.weight_decay < 0:
            raise ValueError('Invalid crop duration or optimizer settings')
        if int(self.seconds * 75) + self.model.n_codebooks - 1 > self.model.max_seq_len:
            raise ValueError('Crop exceeds delayed model context')
        if self.sample_every < 0 or self.sample_count < 0 or self.prompt_sample_count < 0:
            raise ValueError('Sample intervals and counts cannot be negative')
        if not 0 <= self.prompt_seconds <= self.seconds or self.fixed_train_groups < 0 or self.fixed_start_frame < 0:
            raise ValueError('Invalid prompt or fixed-clip settings')
        if self.model.n_codebooks not in (2, 4, 8) or self.model.vocab_size != 1024:
            raise ValueError('This DAC training pipeline requires two, four or eight 1024-entry codebooks')

    @classmethod
    def load(cls, path: str | Path):
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        value['model'] = ModelConfig(**value.get('model', {}))
        return cls(**value)

    def to_dict(self):
        return asdict(self)
