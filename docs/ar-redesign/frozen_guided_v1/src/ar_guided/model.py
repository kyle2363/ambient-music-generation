import torch
from torch import nn

from src.ar.model import AudioAR
from .guide import aligned


class GuidedAR(AudioAR):
    def __init__(self, config):
        super().__init__(config)
        self.guide_projection = nn.Linear(14*config.n_codebooks, config.d_model, bias=False)
        nn.init.normal_(self.guide_projection.weight, std=0.02)

    def forward(self, tokens, cache=None, *, use_cache=False, guide=None):
        bias = None
        if guide is not None:
            if guide.ndim != 3 or guide.size(0) != tokens.size(0) or guide.size(-1) != 14 or guide.size(1) == 0 or not torch.isfinite(guide).all():
                raise ValueError('Invalid guide')
            bias = self.guide_projection(aligned(guide, cache.position if cache else 0,
                                                 tokens.size(1), self.config.n_codebooks))
        return super().forward(tokens, cache, use_cache=use_cache, input_bias=bias)


class BoundGuide(nn.Module):
    """Use the unchanged sampler and its exact prompt/delay/cache behavior."""
    def __init__(self, model, guide):
        super().__init__()
        self.model, self.guide, self.config = model, guide, model.config
        self.train(model.training)

    def forward(self, tokens, cache=None, *, use_cache=False):
        return self.model(tokens, cache, use_cache=use_cache, guide=self.guide)
