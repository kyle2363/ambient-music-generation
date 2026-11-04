"""
generate.py — Phase 2: Sampling from the trained audio LM.

Delay-pattern sampling: generates a flat token stream from the causal
Transformer, then converts back to parallel codes via flat_to_codes
for DAC decoding.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from .model import AudioLM, ModelConfig, CoarseToFineAudioLM, infer_model_config_from_sd
from .dit import DiT, DiTConfig
from .latent_ae import LatentAE, LatentAEConfig
from .delay_pattern import flat_to_codes
from .scheduler import karras_sigmas, dpmpp_2m_karras
from .encode import CODEBOOK_SIZE, LM_N_CODEBOOKS, FRAME_RATE, decode_audio, save_audio


# ============================================================================
#  Sampling helpers
# ============================================================================
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0: return logits
    return logits / temperature


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0: return logits
    k = min(top_k, logits.size(-1))
    top_values, _ = torch.topk(logits, k)
    threshold = top_values[..., -1:]
    logits = torch.where(logits < threshold, torch.full_like(logits, float('-inf')), logits)
    return logits


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0: return logits
    probs = F.softmax(logits, dim=-1)
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    mask = cumulative <= top_p
    mask[..., 0] = True
    sorted_logits_to_remove = ~mask
    indices_to_remove = sorted_logits_to_remove.scatter(
        -1, sorted_indices, sorted_logits_to_remove)
    logits = logits.masked_fill(indices_to_remove, float('-inf'))
    return logits


def apply_repetition_penalty(logits: torch.Tensor,
                              generated_tokens: torch.Tensor | None,
                              penalty: float) -> torch.Tensor:
    if penalty == 1.0 or generated_tokens is None or generated_tokens.numel() == 0:
        return logits
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., generated_tokens] = True
    return torch.where(mask, logits / penalty, logits)


def _sample_logits(logits: torch.Tensor, temperature: float,
                   top_k: int, top_p: int,
                   generated_tokens: torch.Tensor | None = None,
                   rep_penalty: float = 1.0) -> torch.Tensor:
    """Sample from a distribution ``[B, vocab]`` -> ``[B, 1]``."""
    logits[..., CODEBOOK_SIZE] = float('-inf')
    logits = apply_repetition_penalty(logits, generated_tokens, rep_penalty)
    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


# ============================================================================
#  Delay-pattern sampling (new AudioLM)
# ============================================================================
@torch.no_grad()
def _sample_delay(
    model: AudioLM,
    n_frames: int,
    n_q: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
    use_cache: bool,
    rep_penalty: float = 1.0,
    artist_id: int | None = None,
    guidance_scale: float = 1.0,
) -> torch.Tensor:
    """Sample a flat token stream and convert back to parallel codes.

    Supports CFG: if *artist_id* is not None and *guidance_scale* > 1,
    runs two forward passes (conditional + null) and combines logits.

    Returns: [n_q, n_frames] — parallel codes ready for DAC decode.
    """
    T_delayed = n_frames + n_q - 1
    total_tokens = T_delayed * n_q

    use_cfg = artist_id is not None and guidance_scale > 1.0

    # Initial BOS context: n_q pad tokens (one per codebook slot).
    # Position 0 will become cb0's first frame — replace it with a
    # deterministic valid DAC code so the decoded first frame isn't an
    # out-of-range clamp (CODEBOOK_SIZE → 1023 via the final clamp).
    bos = torch.full((1, n_q), CODEBOOK_SIZE, dtype=torch.long, device=device)
    bos[..., 0] = CODEBOOK_SIZE // 2

    has_code_cond = getattr(model, 'code_cond_emb', None) is not None

    if use_cache:
        null_artist = torch.zeros(1, dtype=torch.long, device=device)
        real_artist = torch.tensor([artist_id], dtype=torch.long, device=device) if use_cfg else None

        if use_cfg:
            h_u, kvs_u = model.body_forward(bos, past_kvs=[], artist_ids=null_artist)
            h_c, kvs_c = model.body_forward(bos, past_kvs=[], artist_ids=real_artist)
        else:
            h_c, kvs_c = model.body_forward(bos, past_kvs=[], artist_ids=real_artist)

        ctx = bos
        gen_ids: list[int] = []
        for pos in range(n_q, total_tokens):
            slot = pos % n_q
            if slot > 0 and has_code_cond:
                cond_sum = 0
                for j in range(slot):
                    cond_token = ctx[:, pos - slot + j]
                    cond_sum = cond_sum + model.code_cond_emb[j](cond_token)
                h_c[:, -1:] = h_c[:, -1:] + cond_sum.unsqueeze(1) / (slot ** 0.5)

            if use_cfg:
                logits_u = model.lm_head(h_u[:, -1:])
                logits_c = model.lm_head(h_c[:, -1:])
                logits = logits_u + guidance_scale * (logits_c - logits_u)
            else:
                logits = model.lm_head(h_c[:, -1:])

            gen_t = torch.tensor([gen_ids], device=device, dtype=torch.long) if gen_ids else None
            token = _sample_logits(logits[:, 0], temperature, top_k, top_p,
                                   generated_tokens=gen_t, rep_penalty=rep_penalty)
            ctx = torch.cat([ctx, token], dim=1)
            if rep_penalty != 1.0:
                gen_ids.append(token.item())

            if pos < total_tokens - 1:
                if use_cfg:
                    h_u, kvs_u = model.body_forward(token, past_kvs=kvs_u, artist_ids=null_artist)
                    h_c, kvs_c = model.body_forward(token, past_kvs=kvs_c, artist_ids=real_artist)
                else:
                    h_c, kvs_c = model.body_forward(token, past_kvs=kvs_c, artist_ids=real_artist)

        flat = ctx
    else:
        ctx = bos
        null_artist = torch.zeros(1, dtype=torch.long, device=device)
        real_artist = torch.tensor([artist_id], dtype=torch.long, device=device) if use_cfg else None
        gen_ids: list[int] = []

        for pos in range(n_q, total_tokens):
            if use_cfg:
                h_u = model.body_forward(ctx, artist_ids=null_artist)
                h_c = model.body_forward(ctx, artist_ids=real_artist)
                slot = pos % n_q
                if slot > 0 and has_code_cond:
                    for j in range(slot):
                        cond_token = ctx[:, pos - slot + j]
                        h_u[:, -1:] = h_u[:, -1:] + model.code_cond_emb[j](cond_token).unsqueeze(0) / (slot ** 0.5)
                        h_c[:, -1:] = h_c[:, -1:] + model.code_cond_emb[j](cond_token).unsqueeze(0) / (slot ** 0.5)
                logits_uncond = model.lm_head(h_u[:, -1:])
                logits_cond = model.lm_head(h_c[:, -1:])
                logits = logits_uncond + guidance_scale * (logits_cond - logits_uncond)
            else:
                h = model.body_forward(ctx, artist_ids=real_artist)
                slot = pos % n_q
                if slot > 0 and has_code_cond:
                    for j in range(slot):
                        cond_token = ctx[:, pos - slot + j]
                        h[:, -1:] = h[:, -1:] + model.code_cond_emb[j](cond_token).unsqueeze(0) / (slot ** 0.5)
                logits = model.lm_head(h[:, -1:])
            gen_t = torch.tensor([gen_ids], device=device, dtype=torch.long) if gen_ids else None
            token = _sample_logits(logits[:, 0], temperature, top_k, top_p,
                                   generated_tokens=gen_t, rep_penalty=rep_penalty)
            ctx = torch.cat([ctx, token], dim=1)
            if rep_penalty != 1.0:
                gen_ids.append(token.item())
        flat = ctx

    # Convert back to parallel codes
    codes = flat_to_codes(flat, n_q, n_frames)  # [B=1, n_q, n_frames]
    # The first column of the delayed matrix is hard-coded BOS tokens;
    # cb0's first frame inherits CODEBOOK_SIZE (the pad value).
    # Clamp to valid DAC indices [0, CODEBOOK_SIZE-1].
    codes = codes.clamp(0, CODEBOOK_SIZE - 1)
    return codes[0]  # [n_q, n_frames]


# ============================================================================
#  Legacy sampling (old parallel-head AudioLM and CoarseToFineAudioLM)
#  Kept for backward compat with old checkpoints.
# ============================================================================
def _sample_logits_legacy(logits, temperature, top_k, top_p,
                          generated_tokens=None, rep_penalty=1.0):
    return _sample_logits(logits, temperature, top_k, top_p,
                          generated_tokens, rep_penalty)


@torch.no_grad()
def _sample_one_frame(
    h: torch.Tensor,
    model,
    n_q: int,
    temperature: float,
    top_k: int,
    top_p: int,
    device: str,
    cond: torch.Tensor | None = None,
    past_codes: torch.Tensor | None = None,
    rep_penalty: float = 1.0,
) -> torch.Tensor:
    if cond is None:
        cond = torch.full((1, 1, n_q), CODEBOOK_SIZE, dtype=torch.long, device=device)
    for k in range(n_q):
        logits = model.ar_heads(h, cond)
        gen_k = past_codes[..., k] if past_codes is not None else None
        sampled = _sample_logits_legacy(logits[:, 0, k], temperature, top_k, top_p, gen_k, rep_penalty)
        cond[:, 0, k] = sampled.squeeze(-1)
    return cond[:, 0, :]


@torch.no_grad()
def _sample_single_legacy(
    model,
    n_frames: int,
    n_q: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
    use_cache: bool,
    rep_penalty: float = 1.0,
) -> torch.Tensor:
    bos_frame = torch.full((1, 1, n_q), CODEBOOK_SIZE, dtype=torch.long, device=device)
    generated: list[torch.Tensor] = []

    def _sf(h, past_codes=None):
        return _sample_one_frame(h, model, n_q, temperature, top_k, top_p, device,
                                 past_codes=past_codes, rep_penalty=rep_penalty)

    if use_cache:
        h, past_kvs = model.body_forward(bos_frame, past_kvs=[])
        frame = _sf(h)
        generated.append(frame)
        for _ in range(n_frames - 1):
            next_input = frame.unsqueeze(1)
            h, past_kvs = model.body_forward(next_input, past_kvs=past_kvs)
            past_codes = torch.stack(generated, dim=1)
            frame = _sf(h, past_codes=past_codes)
            generated.append(frame)
        out = torch.stack(generated, dim=1)
        return out[0].t().contiguous()

    full_seq = [bos_frame]
    for _ in range(n_frames):
        full = torch.cat(full_seq, dim=1)
        h = model.body_forward(full)
        past_codes = torch.cat(full_seq[1:], dim=1) if len(full_seq) > 1 else None
        frame = _sf(h[:, -1:], past_codes=past_codes)
        generated.append(frame)
        full_seq.append(frame.unsqueeze(1))
    out = torch.cat(full_seq[1:], dim=1)
    return out[0].t().contiguous()


@torch.no_grad()
def _sample_two_stage(
    model: CoarseToFineAudioLM,
    n_frames: int,
    temperature: float,
    top_k: int,
    top_p: float,
    device: str,
    use_cache: bool,
    rep_penalty: float = 1.0,
) -> torch.Tensor:
    coarse = model.coarse
    fine = model.fine
    coarse.eval()
    fine.eval()

    n_coarse = coarse.n_codebooks
    n_fine = fine.n_codebooks

    bos_c = torch.full((1, 1, n_coarse), CODEBOOK_SIZE, dtype=torch.long, device=device)
    coarse_codes: list[torch.Tensor] = []
    coarse_hiddens: list[torch.Tensor] = []

    def _sf_coarse(h, past_codes=None):
        return _sample_one_frame(h, coarse, n_coarse, temperature, top_k, top_p, device,
                                 past_codes=past_codes, rep_penalty=rep_penalty)

    if use_cache:
        h, kvs_c = coarse.body_forward(bos_c, past_kvs=[])
        frame = _sf_coarse(h)
        coarse_codes.append(frame)
        coarse_hiddens.append(h)
        for _ in range(n_frames - 1):
            h, kvs_c = coarse.body_forward(frame.unsqueeze(1), past_kvs=kvs_c)
            past_coarse = torch.stack(coarse_codes, dim=1)
            frame = _sf_coarse(h, past_codes=past_coarse)
            coarse_codes.append(frame)
            coarse_hiddens.append(h)
    else:
        full_c = [bos_c]
        for _ in range(n_frames):
            full = torch.cat(full_c, dim=1)
            h = coarse.body_forward(full)
            h_last = h[:, -1:]
            past_coarse = torch.cat(full_c[1:], dim=1) if len(full_c) > 1 else None
            frame = _sf_coarse(h_last, past_codes=past_coarse)
            coarse_codes.append(frame)
            coarse_hiddens.append(h_last)
            full_c.append(frame.unsqueeze(1))

    coarse_out = torch.stack(coarse_codes, dim=1)
    coarse_hidden_all = torch.cat(coarse_hiddens, dim=1)

    bos_f = torch.full((1, 1, n_fine), CODEBOOK_SIZE, dtype=torch.long, device=device)
    fine_codes: list[torch.Tensor] = []

    def _sf_fine(h, past_codes=None):
        return _sample_one_frame(h, fine, n_fine, temperature, top_k, top_p, device,
                                 past_codes=past_codes, rep_penalty=rep_penalty)

    if use_cache:
        prefix_kvs = fine.prime_prefix(coarse_hidden_all)
        h, kvs_f = fine.body_forward(bos_f, past_kvs=prefix_kvs)
        frame = _sf_fine(h)
        fine_codes.append(frame)
        for _ in range(n_frames - 1):
            h, kvs_f = fine.body_forward(frame.unsqueeze(1), past_kvs=kvs_f)
            past_fine = torch.stack(fine_codes, dim=1)
            frame = _sf_fine(h, past_codes=past_fine)
            fine_codes.append(frame)
    else:
        full_f = [bos_f]
        for _ in range(n_frames):
            full = torch.cat(full_f, dim=1)
            h = fine.body_forward(full, coarse_hidden=coarse_hidden_all)
            h_last = h[:, -1:]
            past_fine = torch.cat(full_f[1:], dim=1) if len(full_f) > 1 else None
            frame = _sf_fine(h_last, past_codes=past_fine)
            fine_codes.append(frame)
            full_f.append(frame.unsqueeze(1))

    fine_out = torch.stack(fine_codes, dim=1)
    out = torch.cat([coarse_out, fine_out], dim=2)
    return out[0].t().contiguous()


# ============================================================================
#  Unified sample dispatch
# ============================================================================
@torch.no_grad()
def sample(
    model: AudioLM | CoarseToFineAudioLM,
    n_frames: int,
    n_q: int = LM_N_CODEBOOKS,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_cache: bool = True,
    rep_penalty: float = 1.0,
    artist_id: int | None = None,
    guidance_scale: float = 1.0,
) -> torch.Tensor:
    """Generate ``n_frames`` frames.

    Uses delay-pattern sampling for the new AudioLM; falls back to legacy
    two-stage or parallel-head sampling for old checkpoints.
    If *artist_id* is given and *guidance_scale* > 1, applies CFG.

    Returns ``[n_q, n_frames]`` long tensor.
    """
    if isinstance(model, CoarseToFineAudioLM):
        assert n_q == model.config.n_codebooks
        return _sample_two_stage(
            model, n_frames, temperature, top_k, top_p, device, use_cache, rep_penalty,
        )
    if isinstance(model, AudioLM) and hasattr(model, 'delay_emb'):
        return _sample_delay(
            model, n_frames, n_q, temperature, top_k, top_p, device, use_cache,
            rep_penalty, artist_id=artist_id, guidance_scale=guidance_scale,
        )
    return _sample_single_legacy(
        model, n_frames, n_q, temperature, top_k, top_p, device, use_cache, rep_penalty,
    )


# ============================================================================
#  Generate audio (codes -> waveform)
# ============================================================================
def generate_audio(
    model: AudioLM | CoarseToFineAudioLM,
    seconds: float = 10.0,
    n_q: int = LM_N_CODEBOOKS,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    use_cache: bool = True,
    rep_penalty: float = 1.0,
    n_decode_codebooks: int | None = None,
    artist_id: int | None = None,
    guidance_scale: float = 1.0,
) -> torch.Tensor:
    n_frames = int(seconds * FRAME_RATE)
    codes = sample(
        model, n_frames, n_q=n_q, temperature=temperature,
        top_k=top_k, top_p=top_p, device=device, use_cache=use_cache,
        rep_penalty=rep_penalty,
        artist_id=artist_id, guidance_scale=guidance_scale,
    )  # [n_q, n_frames]
    codes = codes.unsqueeze(0)    # [1, n_q, n_frames]
    if n_decode_codebooks is not None:
        codes = codes[:, :n_decode_codebooks]
    wav = decode_audio(codes, sample_rate=24000, device=device)
    return wav


# ============================================================================
#  Diffusion sampling (unchanged)
# ============================================================================
@torch.no_grad()
def sample_diffusion(
    dit: DiT,
    ae: LatentAE,
    latent_scale: float,
    seconds: float = 10.0,
    n_steps: int = 30,
    sigma_max: float = 2.0,
    sigma_min: float = 0.002,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    T_frames = int(seconds * FRAME_RATE)
    T_latent = (T_frames + ae.config.downsample - 1) // ae.config.downsample
    latent_dim = ae.config.latent_dim
    shape = (1, T_latent, latent_dim)

    sigmas = karras_sigmas(n_steps, sigma_min=sigma_min, sigma_max=sigma_max, device=device)
    z_norm = dpmpp_2m_karras(dit, shape, sigmas)
    z = z_norm * latent_scale
    return z


@torch.no_grad()
def decode_from_z(
    z: torch.Tensor,
    ae: LatentAE,
    seconds: float | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> torch.Tensor:
    ae = ae.to(device)
    ae.eval()
    if seconds is not None:
        T_target = int(seconds * FRAME_RATE)
    else:
        T_target = None
    logits = ae.decode(z, T_target=T_target)
    codes = logits.argmax(dim=-1)
    codes = codes[0].t().contiguous()
    codes = codes.unsqueeze(0)
    wav = decode_audio(codes, sample_rate=24000, device=device)
    return wav


# ============================================================================
#  CLI
# ============================================================================
def _maybe_eval(wav: torch.Tensor, args) -> None:
    """Compute FAD if ``--eval`` was passed."""
    if not getattr(args, 'eval', False):
        return
    try:
        from .eval import compute_fad
    except ImportError:
        print("  FAD: eval.py not available (skipping)")
        return
    try:
        fad = compute_fad(wav, sample_rate=24000, device=args.device)
        print(f"  FAD: {fad:.4f}")
    except Exception as exc:
        print(f"  FAD error: {exc}")


def _cli() -> None:
    import sys as _sys

    from .train import TrainConfig as _TrainConfig
    torch.serialization.add_safe_globals([(_TrainConfig, "__main__.TrainConfig"), _TrainConfig])
    setattr(_sys.modules.get("__main__", _sys.modules["builtins"]), "TrainConfig", _TrainConfig)

    import argparse
    parser = argparse.ArgumentParser(description="Generate audio from trained AudioLM or DiT")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--out", type=str, default="generated.wav")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no_ema", action="store_true",
                        help="Disable EMA weights (default: use EMA if available)")
    parser.add_argument("--n_decode_codebooks", type=int, default=None)
    # Artist conditioning / CFG
    parser.add_argument("--artist", type=str, default=None,
                        help="Artist name for conditioning (requires artist_map.json)")
    parser.add_argument("--guidance_scale", type=float, default=1.0,
                        help="CFG guidance scale (>1 enables CFG, requires --artist)")
    # Diffusion-specific args
    parser.add_argument("--ae_checkpoint", type=str, default=None)
    parser.add_argument("--n_steps", type=int, default=30)
    parser.add_argument("--latent_scale", type=float, default=1.0)
    parser.add_argument("--sigma_max", type=float, default=2.0)
    # Evaluation
    parser.add_argument("--eval", action="store_true",
                        help="Compute FAD against cached reference stats after generation")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    config = ckpt.get("config", None)

    if "dit" in ckpt:
        from .dit import DiT, DiTConfig
        from .latent_ae import LatentAE, LatentAEConfig

        ae_cfg_dict = ckpt.get("ae_config", {})
        sd = ckpt["dit"]
        if any(k.startswith("_orig_mod.") for k in sd):
            sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
        if "input_proj.weight" in sd:
            latent_dim = sd["input_proj.weight"].shape[1]
        else:
            latent_dim = ae_cfg_dict.get("latent_dim", 768)
        dit_cfg = DiTConfig(latent_dim=latent_dim)
        model = DiT(dit_cfg).to(args.device)

        use_ema = not args.no_ema
        if use_ema and "ema_model" in ckpt:
            ema_sd = ckpt["ema_model"]
            if any(k.startswith("_orig_mod.") for k in ema_sd):
                ema_sd = {k.replace("_orig_mod.", "", 1): v for k, v in ema_sd.items()}
            model.load_state_dict(ema_sd)
            print("using EMA weights (DiT)")
        else:
            model.load_state_dict(sd)
        model.eval()

        if not args.ae_checkpoint:
            from pathlib import Path as _Path
            ckpt_dir = _Path(args.checkpoint).parent
            for name in ("ae_best.pt", "ae_last.pt"):
                candidate = ckpt_dir / name
                if candidate.exists():
                    args.ae_checkpoint = str(candidate)
                    break
        if not args.ae_checkpoint:
            print("ERROR: DiT checkpoint requires --ae_checkpoint or ae_best.pt sibling")
            _sys.exit(1)

        ae_ckpt = torch.load(args.ae_checkpoint, map_location=args.device, weights_only=False)
        ae_sd = ae_ckpt.get("model", ae_ckpt)
        if any(k.startswith("_orig_mod.") for k in ae_sd):
            ae_sd = {k.replace("_orig_mod.", "", 1): v for k, v in ae_sd.items()}
        latent_proj_w = ae_sd["latent_proj.weight"]
        latent_unproj_w = ae_sd["latent_unproj.weight"]
        ae_cfg = LatentAEConfig(
            d_model=latent_proj_w.size(1),
            latent_dim=latent_unproj_w.size(1),
            downsample=ae_cfg_dict.get("downsample", 2),
            n_blocks=ae_cfg_dict.get("n_blocks", 2),
        )
        ae = LatentAE(ae_cfg).to(args.device)
        ae.load_state_dict(ae_sd)
        ae.eval()

        latent_scale = ckpt.get("latent_scale", args.latent_scale)
        print(f"DiT checkpoint loaded (latent_scale={latent_scale:.4f})")

        if args.seed is not None:
            torch.manual_seed(args.seed)

        z = sample_diffusion(model, ae, latent_scale, seconds=args.seconds,
                             n_steps=args.n_steps, sigma_max=args.sigma_max,
                             device=args.device)
        wav = decode_from_z(z, ae, seconds=args.seconds, device=args.device)
        save_audio(wav, args.out, sample_rate=24000)
        print(f"wrote {args.out}  ({wav.shape[-1]} samples)")
        _maybe_eval(wav, args)
        return

    elif "coarse" in ckpt:
        n_coarse = config.coarse_codebooks if hasattr(config, "coarse_codebooks") else 2
        fine_lm_keys = [k for k in ckpt["fine"] if k.startswith("lm_heads.")]
        if fine_lm_keys:
            n_fine = max(int(k.split(".")[1]) for k in fine_lm_keys) + 1
        else:
            n_fine = config.fine_codebooks if hasattr(config, "fine_codebooks") else 4
        coarse_cfg_kwargs = infer_model_config_from_sd(ckpt.get("coarse", {}))
        coarse_cfg_kwargs.pop("n_codebooks", None)
        coarse_cfg_kwargs.pop("num_artists", None)
        coarse_cfg = ModelConfig(n_codebooks=n_coarse, **coarse_cfg_kwargs)
        fine_cfg = ModelConfig(
            n_codebooks=n_fine,
            d_model=coarse_cfg.d_model,
            n_heads=coarse_cfg.n_heads,
            n_kv_heads=coarse_cfg.n_kv_heads,
            n_layers=coarse_cfg.n_layers // 2,
            d_ff=coarse_cfg.d_ff,
            dropout=coarse_cfg.dropout,
            max_seq_len=coarse_cfg.max_seq_len,
            vocab_size=coarse_cfg.vocab_size,
            rope_theta=coarse_cfg.rope_theta,
            tie_weights=coarse_cfg.tie_weights,
        )
        model = CoarseToFineAudioLM(coarse_config=coarse_cfg, fine_config=fine_cfg).to(args.device)
        model.coarse.load_state_dict(ckpt["coarse"])
        use_ema = not args.no_ema
        if use_ema and "ema_model" in ckpt:
            ema_sd = ckpt["ema_model"]
            coarse_sd = {k.replace("coarse.", "", 1): v for k, v in ema_sd.items() if k.startswith("coarse.")}
            fine_sd = {k.replace("fine.", "", 1): v for k, v in ema_sd.items() if k.startswith("fine.")}
            model.coarse.load_state_dict(coarse_sd)
            model.fine.load_state_dict(fine_sd)
            print("using EMA weights (two-stage)")
        else:
            model.fine.load_state_dict(ckpt["fine"])
        model.eval()
    else:
        from .model import _LegacyParallelAudioLM
        model_weight_key = "model"
        use_ema = not args.no_ema
        if use_ema and "ema_model" in ckpt:
            model_weight_key = "ema_model"
            print("using EMA weights")
        model_sd = ckpt[model_weight_key]
        if any(k.startswith("_orig_mod.") for k in model_sd):
            model_sd = {k.replace("_orig_mod.", "", 1): v for k, v in model_sd.items()}
        # Detect checkpoint type: delay-pattern vs parallel-head
        if "delay_emb.weight" in model_sd:
            cfg_kwargs = infer_model_config_from_sd(model_sd)
            model = AudioLM(ModelConfig(**cfg_kwargs)).to(args.device)
        else:
            cfg_kwargs = infer_model_config_from_sd(model_sd)
            cfg = ModelConfig(**cfg_kwargs)
            model = _LegacyParallelAudioLM(cfg).to(args.device)
        model.load_state_dict(model_sd, strict=False)
        model.eval()

    # Resolve artist name → ID for CFG (same ID scheme as AudioCodeDataset)
    artist_id = None
    if args.artist is not None:
        _map_path = (Path(args.checkpoint).parent.parent / "data" / "encoded_cache" / "artist_map.json")
        if not _map_path.exists():
            _map_path = Path("data/encoded_cache/artist_map.json")
        if _map_path.exists():
            import json as _json
            with open(_map_path) as _fh:
                _am = _json.load(_fh)
            _all_names = {"__unknown__"}
            for _v in _am.values():
                _artists = _v if isinstance(_v, list) else [_v]
                _all_names.update(_artists)
            _all_names = sorted(_all_names)
            _name_to_id = {n: i for i, n in enumerate(_all_names)}
            artist_id = _name_to_id.get(args.artist)
            if artist_id is None:
                _lc = {k.lower(): v for k, v in _name_to_id.items()}
                artist_id = _lc.get(args.artist.lower())
            if artist_id is not None and artist_id > 0:
                print(f"artist '{args.artist}' → id {artist_id}")
            elif artist_id == 0:
                print(f"artist '{args.artist}' matched unknown, using unconditional")
                artist_id = None
        if args.guidance_scale > 1 and artist_id is None and args.artist is not None:
            print(f"WARNING: artist '{args.artist}' not found in artist_map.json; falling back to unconditional generation")

    if args.seed is not None:
        torch.manual_seed(args.seed)

    n_q = model.config.n_codebooks
    wav = generate_audio(model, seconds=args.seconds, n_q=n_q,
                         temperature=args.temperature, top_k=args.top_k,
                         top_p=args.top_p, device=args.device,
                         rep_penalty=args.repetition_penalty,
                         n_decode_codebooks=args.n_decode_codebooks,
                         artist_id=artist_id,
                         guidance_scale=args.guidance_scale)
    save_audio(wav, args.out, sample_rate=24000)
    print(f"wrote {args.out}  ({wav.shape[-1]} samples)")
    _maybe_eval(wav, args)


if __name__ == "__main__":
    _cli()
