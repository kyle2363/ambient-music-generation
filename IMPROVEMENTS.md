# Model Improvement Suggestions

## Tier 1 — Absolutely Implement

### 1. Grouped Multi-Token Prediction (MTP)

Single biggest improvement for FLOP efficiency. Instead of only predicting t+1, predict t+1, t+2, t+3, t+4 with several lightweight heads. DeepMind, Meta, and OpenAI all moved toward variants of this.

- Better representations, lower perplexity, essentially free during inference, faster convergence
- Training compute increases ~5-10%, quality improvement usually larger
- **Fit with delay pattern**: natural offsets map to different codebook slots

### 2. Muon Optimizer

Probably the biggest optimizer improvement since AdamW. For transformers 20M-2B params:
- Fewer training steps, better stability, larger LR, lower validation loss
- Very attractive for single GPU
- No architecture changes required

### 3. QK-Norm Attention

Normalize Q and K before computing attention. Became extremely common.
- Higher LR, smoother loss, fewer attention spikes
- Tiny code change (~5 lines per attention module)

### 4. Better RoPE Scaling

Instead of vanilla theta=10000, use YaRN, LongRoPE, or NTK scaling.
- Even without needing longer context, they train slightly better

---

## Tier 1.5

### Stochastic Depth (DropPath)

Replace dropout with DropPath (drops entire residual paths).
- Better scaling, better convergence
- Dropout 0.05 is fairly old-school now

### Learned Residual Scaling (LayerScale / DeepNet)

Residual branch becomes x + alpha * f(x) instead of x + f(x).
- Tiny change, improves optimization

### Per-Layer LR Scaling

Different learning rates per layer instead of uniform.
- Widely used now

---

## Tier 2 — High Impact

### Hybrid SSM + Attention

Instead of all-attention layers, alternate Attention / Mamba / Attention / Mamba.
- 25-40% less FLOPs, longer context, faster inference
- Music generation has huge local redundancy — ideal use case

### Sliding-Window Attention

Not all layers need global attention.
- Typical: local / local / global / local pattern
- Cuts attention FLOPs dramatically

### Multi-Query KV Cache Compression

Already using GQA — could go further with Compressed KV or MLA.
- Becoming common

---

## Tier 2.5

### Better Conditioning (FiLM / AdaLN)

Instead of token + artist embedding, use artist embedding to modulate LayerNorm:
artist_embedding -> MLP -> scale, shift -> LayerNorm
- Significantly stronger, especially for CFG

### Better Codebook Conditioning

Instead of only delay embedding, learn codebook embedding + frame position embedding.
- Model distinguishes cb0/frame50 vs cb0/frame200 more naturally
