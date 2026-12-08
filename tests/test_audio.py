import struct

import numpy as np
import pytest

from eqrole.speech.acoustic import count_units, prosody_features
from eqrole.speech.audio_utils import AudioError, concat, pcm16_to_wav, read_wav, resample, write_wav

from .conftest import speech_like


def test_pcm16_roundtrip():
    x = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    y, sr = read_wav(write_wav(x, 16000))
    assert sr == 16000 and np.allclose(x, y, atol=1e-4)


def test_float32_wav_from_browser():
    x = np.array([0.0, 0.25, -0.25, 0.5], dtype="<f4")
    data = x.tobytes()
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
    wav = header + fmt + b"data" + struct.pack("<I", len(data)) + data
    y, sr = read_wav(wav)
    assert sr == 16000 and np.allclose(y, x)


def test_stereo_and_streaming_size():
    pcm = np.array([1000, -1000, 2000, -2000], dtype="<i2").tobytes()
    wav = bytearray(pcm16_to_wav(pcm, 8000, channels=2))
    wav[40:44] = struct.pack("<I", 0xFFFFFFFF)  # 流式 WAV 的无效 data 长度
    y, sr = read_wav(bytes(wav))
    assert sr == 8000 and len(y) == 2 and np.allclose(y, 0)


def test_invalid_wav():
    with pytest.raises(AudioError):
        read_wav(b"hello")


def test_resample_and_concat():
    x = np.ones(48000, dtype=np.float32)
    assert len(resample(x, 48000, 16000)) == 16000
    out = concat([(x[:16000], 16000), (x[:24000], 24000)], 16000, gap_s=0.5)
    assert len(out) == 16000 + 8000 + 16000


def test_prosody_features():
    x = speech_like(2.0, 16000)
    p = prosody_features(x, 16000, "今天考试没考好")
    assert p.duration_s == 2.0
    assert 0.2 < p.pause_ratio < 0.5
    assert p.speech_rate_cps and p.speech_rate_cps > 0
    assert -20 < p.energy_db < 0
    silent = prosody_features(np.zeros(16000, dtype=np.float32), 16000)
    assert silent.speech_rate_cps is None


def test_count_units():
    assert count_units("我考了52分, so sad") == 6
