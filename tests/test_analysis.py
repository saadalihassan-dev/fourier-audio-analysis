"""Tests for spectrum computation, peak detection, and reconstruction.

All signals here are synthetic with known ground truth, which is what
makes exact assertions possible: we know which frequencies we put in,
so we can check that the analysis finds them.
"""

import numpy as np
import pytest

from fourier_audio import analysis, signals

SR = 8000


def two_tone_signal(noise_std=0.0, seed=0):
    """440 Hz (amp 0.6) + 880 Hz (amp 0.3), optionally with noise."""
    x = signals.make_tone(440.0, SR, 2.0, amplitude=0.6) + signals.make_tone(
        880.0, SR, 2.0, amplitude=0.3
    )
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        x = x + noise_std * rng.standard_normal(len(x))
    return x


def test_peak_detection_finds_known_frequencies():
    x = two_tone_signal()
    freqs, mags = analysis.compute_spectrum(x, SR)
    peaks = analysis.find_peaks(freqs, mags, max_peaks=2)
    found = [f for f, _ in peaks]
    bin_width = SR / len(x)
    # Strongest peak is the 440 Hz tone, second is 880 Hz; each within
    # one frequency bin of the true value.
    assert abs(found[0] - 440.0) <= bin_width
    assert abs(found[1] - 880.0) <= bin_width


def test_peak_amplitudes_match_tone_amplitudes():
    x = two_tone_signal()
    freqs, mags = analysis.compute_spectrum(x, SR, window=None)
    peaks = dict(analysis.find_peaks(freqs, mags, max_peaks=2))
    # 440 and 880 Hz fall exactly on bins for a 2 s signal at 8 kHz
    # (bin width 0.5 Hz), so unwindowed amplitudes are exact.
    assert peaks[440.0] == pytest.approx(0.6, abs=1e-9)
    assert peaks[880.0] == pytest.approx(0.3, abs=1e-9)


def test_peak_detection_with_noise_and_hum():
    noisy, _clean = signals.make_synthetic_example()
    freqs, mags = analysis.compute_spectrum(noisy, signals.EXAMPLE_SAMPLE_RATE)
    peaks = analysis.find_peaks(freqs, mags, max_peaks=3)
    found = [f for f, _ in peaks]
    bin_width = signals.EXAMPLE_SAMPLE_RATE / len(noisy)
    # All three planted components (440, 880, 60 Hz) are recovered.
    for expected in (440.0, 880.0, 60.0):
        assert any(abs(f - expected) <= bin_width for f in found), (
            f"expected a peak near {expected} Hz, found {found}"
        )


def test_reconstruction_mse_decreases_as_k_grows():
    x = two_tone_signal(noise_std=0.05)
    ks = [2, 10, 50, 200, 1000]
    mses = [mse for _, mse in analysis.mse_curve(x, ks)]
    # Top-k sets are nested, so by Parseval's theorem the error can only
    # shrink; with broadband noise present it shrinks strictly.
    assert all(later < earlier for earlier, later in zip(mses, mses[1:]))


def test_full_reconstruction_is_exact():
    x = two_tone_signal(noise_std=0.05)
    n_bins = len(np.fft.rfft(x))
    recon = analysis.reconstruct_top_k(x, n_bins)
    assert analysis.mean_squared_error(x, recon) < 1e-24


def test_reconstruction_with_few_components_captures_tones():
    # Two pure tones live in two rfft bins, so top-2 reconstruction of a
    # noiseless two-tone signal is already (numerically) exact.
    x = two_tone_signal()
    assert analysis.reconstruction_mse(x, 2) < 1e-24


def test_mse_of_identical_signals_is_zero():
    x = two_tone_signal()
    assert analysis.mean_squared_error(x, x) == 0.0


def test_spectrum_frequency_axis():
    x = two_tone_signal()
    freqs, mags = analysis.compute_spectrum(x, SR)
    assert freqs[0] == 0.0
    assert freqs[-1] == pytest.approx(SR / 2)  # Nyquist
    assert len(freqs) == len(mags) == len(x) // 2 + 1
