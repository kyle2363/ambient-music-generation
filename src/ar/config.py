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
    # Codec frame rate (75 = DAC-24k, 50 = EnCodec-32k). Older checkpoints omit it.
    frame_rate: int = 75
    # V4 step 1: bucketed time-since-start / time-to-end embeddings. Older
    # checkpoints omit it and load as unconditional models.
    time_conditioning: bool = False

    def __post_init__(self):
        for key in ('n_codebooks', 'vocab_size', 'd_model', 'n_layers', 'n_heads',
                    'n_kv_heads', 'ff_hidden', 'max_seq_len', 'frame_rate'):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError('Model width / query heads / KV heads must divide evenly')
        if (self.d_model // self.n_heads) % 2:
            raise ValueError('RoPE head width must be even')
        if not isinstance(self.time_conditioning, bool):
            raise ValueError('time_conditioning must be a boolean')
        if not 0 <= self.dropout < 1 or not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError('Invalid dropout or RoPE theta')


def check_model_codec(model: ModelConfig, codec: dict | None = None):
    """Model vocabulary/frame rate must match a registered codec (and its metadata)."""
    from .codecs import SPECS
    matches = [name for name, s in SPECS.items() if s['vocab_size'] == model.vocab_size
               and s['frame_rate'] == model.frame_rate and model.n_codebooks in s['allowed_codebooks']]
    if not matches:
        raise ValueError('Model vocab_size/frame_rate/n_codebooks match no supported codec '
                         '(DAC: 1024/75/2,4,8; EnCodec-32k: 2048/50/4)')
    if codec is not None and (codec.get('model') not in matches or codec['n_codebooks'] != model.n_codebooks):
        raise ValueError('Model configuration and codec metadata disagree')
    return matches[0]


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    manifest: str = 'data/encodec_corpus_v2/manifest.json'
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
    # Sample training sources in proportion to their duration (long tracks get
    # coverage per minute equal to short ones). False keeps uniform-per-source.
    sample_by_duration: bool = False
    # Full step_XXXXXX.pt snapshots (with optimizer, ~0.5 GB at 46M params).
    # 0 means every save_every; last.pt is always refreshed every save_every.
    snapshot_every: int = 0
    # Soft song-edge weighting of training crop starts. A crop whose start is
    # within edge_start_seconds of the song start, or whose end is within
    # edge_end_seconds of the song end, is kept with probability ramping
    # smoothly (smoothstep) from edge_floor at the edge to 1. edge_floor 1 is off
    # and reproduces the uniform-start schedule exactly. Validation is unchanged.
    edge_floor: float = 1.0
    edge_start_seconds: float = 0.0
    edge_end_seconds: float = 0.0
    # Hard cutoff: no training crop reaches the last exclude_end_seconds of its
    # recording, and recordings too short for a full crop before the cutoff are
    # never drawn. 0 is off and reproduces the schedule exactly. Validation is
    # unchanged, so it still includes track endings.
    exclude_end_seconds: float = 0.0
    # Floor of the end ramp alone (None: edge_floor). With exclude_end_seconds
    # this gives the hybrid: nothing in the last exclude_end_seconds, then an
    # S-curve rising from edge_end_floor to 1 over the edge_end_seconds before it.
    edge_end_floor: float | None = None
    # Explicit warm start: a fresh run (new out_dir, fresh optimizer, step 0)
    # whose weights are copied from this checkpoint. The checkpoint must match
    # this config's model, the cache codec and the dataset fingerprint exactly.
    # Crop length and optimizer settings may differ. None is a random init.
    init_from: str | None = None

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
        if math.ceil(self.seconds * self.model.frame_rate) + self.model.n_codebooks - 1 > self.model.max_seq_len:
            raise ValueError('Crop exceeds delayed model context')
        if self.snapshot_every < 0:
            raise ValueError('snapshot_every cannot be negative')
        if self.sample_every < 0 or self.sample_count < 0 or self.prompt_sample_count < 0:
            raise ValueError('Sample intervals and counts cannot be negative')
        if not 0 <= self.prompt_seconds <= self.seconds or self.fixed_train_groups < 0 or self.fixed_start_frame < 0:
            raise ValueError('Invalid prompt or fixed-clip settings')
        edges = (self.edge_floor, self.edge_start_seconds, self.edge_end_seconds)
        if not all(math.isfinite(x) for x in edges) or not 0 < self.edge_floor <= 1 \
                or self.edge_start_seconds < 0 or self.edge_end_seconds < 0:
            raise ValueError('edge_floor must be in (0, 1] and edge ramps non-negative')
        if not math.isfinite(self.exclude_end_seconds) or self.exclude_end_seconds < 0:
            raise ValueError('exclude_end_seconds must be finite and non-negative')
        if self.edge_end_floor is not None and (not math.isfinite(self.edge_end_floor)
                                                or not 0 < self.edge_end_floor <= 1):
            raise ValueError('edge_end_floor must be in (0, 1] when set')
        check_model_codec(self.model)

    @classmethod
    def load(cls, path: str | Path):
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        value['model'] = ModelConfig(**value.get('model', {}))
        return cls(**value)

    def to_dict(self):
        return asdict(self)
