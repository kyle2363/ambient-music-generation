"""Frozen VAE wrapper. A tiny randomly initialised Oobleck autoencoder stands in
for the Stable Audio Open weights, so no download happens here."""
import numpy as np
import pytest
import soundfile as sf
import torch

pytest.importorskip('diffusers')

from src.ld.vae import OobleckVAE, load_stereo


@pytest.fixture(scope='module')
def tiny_dir(tmp_path_factory):
    from diffusers import AutoencoderOobleck
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp('tiny_vae')
    AutoencoderOobleck(encoder_hidden_size=8, downsampling_ratios=[2, 4], channel_multiples=[1, 2],
                       decoder_channels=8, decoder_input_channels=4).save_pretrained(path)
    return path


def test_encode_decode_shapes_and_exact_length(tiny_dir):
    vae = OobleckVAE(tiny_dir, strict=False)
    assert (vae.hop_length, vae.latent_dim, vae.channels, vae.sample_rate) == (8, 4, 2, 44100)
    audio = torch.randn(2, 803)                       # not a multiple of the hop
    latents = vae.encode(audio)
    assert latents.shape == (101, 4) and latents.dtype == torch.float32
    assert vae.decode(latents).shape == (2, 808)
    assert vae.decode(latents, samples=803).shape == (2, 803)
    assert torch.equal(latents, vae.encode(audio))    # posterior mean, not a sample


def test_rejects_wrong_shapes_and_lengths(tiny_dir):
    vae = OobleckVAE(tiny_dir, strict=False)
    with pytest.raises(ValueError):
        vae.encode(torch.randn(1, 800))               # mono
    with pytest.raises(ValueError):
        vae.decode(torch.randn(10, 5))
    with pytest.raises(ValueError):
        vae.decode(torch.randn(10, 4), samples=81)    # longer than the latents cover


def test_strict_requires_stable_audio_geometry(tiny_dir):
    with pytest.raises(ValueError, match='geometry'):
        OobleckVAE(tiny_dir)


def test_load_stereo_keeps_channels_and_copies_mono(tmp_path):
    rng = np.random.default_rng(0)
    stereo = rng.uniform(-.5, .5, size=(1000, 2)).astype(np.float32)
    sf.write(tmp_path/'stereo.wav', stereo, 48000, subtype='FLOAT')
    sf.write(tmp_path/'mono.wav', stereo[:, 0], 44100, subtype='FLOAT')
    wav, rate = load_stereo(tmp_path/'stereo.wav')
    assert rate == 48000 and torch.equal(wav, torch.from_numpy(stereo.T.copy()))
    wav, rate = load_stereo(tmp_path/'mono.wav')
    assert rate == 44100 and wav.shape == (2, 1000) and torch.equal(wav[0], wav[1])
