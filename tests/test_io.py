"""Tests for WAV input/output."""

import numpy as np
import pytest

from fourier_audio import io, signals

SR = 8000


def test_wav_roundtrip_preserves_signal(tmp_path):
    x = signals.make_tone(440.0, SR, 1.0, amplitude=0.5)
    path = tmp_path / "tone.wav"
    io.write_wav(path, SR, x)
    sr_back, x_back = io.read_wav(path)
    assert sr_back == SR
    # 16-bit quantization: values agree to within one quantization step.
    assert np.max(np.abs(x_back - x)) < 1.0 / 32767 + 1e-12


def test_write_clips_instead_of_wrapping(tmp_path):
    x = np.array([2.0, -2.0, 0.5, -0.5])  # first two are out of range
    path = tmp_path / "loud.wav"
    io.write_wav(path, SR, x)
    _, x_back = io.read_wav(path)
    assert x_back[0] == pytest.approx(1.0, abs=1e-4)
    assert x_back[1] == pytest.approx(-1.0, abs=1e-4)


def test_read_rejects_non_wav(tmp_path):
    path = tmp_path / "memo.m4a"
    path.write_bytes(b"not audio")
    with pytest.raises(ValueError, match="convert to WAV"):
        io.read_wav(path)


def test_read_rejects_silent_wav(tmp_path):
    path = tmp_path / "silent.wav"
    io.write_wav(path, SR, np.zeros(SR))
    with pytest.raises(ValueError, match="silent"):
        io.read_wav(path)


def test_synthetic_example_is_deterministic():
    noisy_a, clean_a = signals.make_synthetic_example()
    noisy_b, clean_b = signals.make_synthetic_example()
    assert np.array_equal(noisy_a, noisy_b)
    assert np.array_equal(clean_a, clean_b)


def test_add_hum_hits_target_rms():
    clean = signals.make_tone(440.0, SR, 2.0, amplitude=0.6)
    noisy = signals.add_hum(clean, SR, rms_fraction=0.30)
    hum_rms = signals.rms(noisy - clean)
    assert hum_rms == pytest.approx(0.30 * signals.rms(clean), rel=1e-9)
