import math

import pytest
import torch

from src.ar.audio import duration_frames, validate_codec
from src.ar.checkpoint import save_checkpoint
from src.ar.data import CodeStore
from src.ar.generate import generate
from src.ar.model import AudioAR


class FakeCodec:
    def load(self, path, seconds=None):
        return torch.zeros(1, round((seconds if seconds is not None else .1)*24000))

    def encode(self, waveform):
        return torch.full((1, math.ceil(waveform.size(-1)/320), 4), 17, dtype=torch.long)

    def decode(self, codes, samples=None):
        assert ((codes >= 0) & (codes < 1024)).all()
        return torch.zeros(samples)


def test_audio_duration_and_prompt_contract(tiny_config):
    model = AudioAR(tiny_config).eval()
    audio, codes = generate(model, {}, seconds=.101, prompt_path='fake.wav', prompt_seconds=.02,
                            temperature=0, codec=FakeCodec())
    assert audio.numel() == round(.101*24000)
    assert codes.size(1) == math.ceil(.101*75)
    assert (codes[:, :2] == 17).all()
    with pytest.raises(ValueError, match='Prompt duration'):
        generate(model, {}, seconds=.1, prompt_seconds=.2, codec=FakeCodec())
    with pytest.raises(ValueError, match='longer than total'):
        generate(model, {}, seconds=.1, prompt_path='long.wav', codec=FakeCodec())
    for value in (0, -1, float('nan'), 31):
        with pytest.raises(ValueError):
            duration_frames(value, tiny_config)


def test_wrong_codec_hash_rejected(manifest_path):
    metadata = CodeStore(manifest_path).manifest['codec']
    with pytest.raises(ValueError, match='fingerprint'):
        validate_codec(metadata, manifest_path)


@pytest.mark.parametrize('frames', [1, 75, 300])
def test_dac_odd_stride_duration_padding(frames):
    from types import SimpleNamespace
    from src.ar.audio import Codec
    codec = Codec.__new__(Codec)
    codec.device = 'cpu'
    codec.model = SimpleNamespace(
        decoder_rates=[8, 5, 4, 2],
        quantizer=SimpleNamespace(from_codes=lambda x: (torch.ones(1, 1, x.size(-1)), None, None)),
        decode=lambda z: torch.ones(1, 1, z.size(-1)*320-8),
    )
    codes = torch.zeros(1, frames, 4, dtype=torch.long)
    wav = codec.decode(codes, samples=frames*320)
    assert wav.numel() == frames*320
    assert (wav == 1).all()  # Not zero padding at the audio boundary.
    for count in (1, 2, 3, 4):
        def from_codes(x):
            assert x.size(1) == count
            return torch.ones(1, 1, x.size(-1)), None, None
        codec.model.quantizer.from_codes = from_codes
        assert codec.decode(codes, n_codebooks=count).numel() == frames*320
    with pytest.raises(ValueError, match='n_codebooks'):
        codec.decode(codes, n_codebooks=0)


def test_gui_construction_uses_ar_only(monkeypatch):
    pytest.importorskip('gradio')
    from src.ar.gui import build_ui
    app = build_ui()
    text = str(app.config)
    assert 'AR Music Generator v2' in text
    assert 'AE checkpoint' not in text
    assert 'Guidance' not in text
