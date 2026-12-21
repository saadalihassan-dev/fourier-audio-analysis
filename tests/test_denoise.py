"""Tests for the notch filter and SNR measurement.

Ground truth comes from synthetic signals: we know the clean signal and
exactly how much hum was added, so SNR before/after can be asserted
rather than eyeballed.
"""

import numpy as np
import pytest

from fourier_audio import analysis, denoise, signals

SR = 8000


def clean_tones():
    return signals.make_tone(440.0, SR, 2.0, amplitude=0.6) + signals.make_tone(
        880.0, SR, 2.0, amplitude=0.3
    )


def test_snr_of_identical_signals_is_infinite():
    x = clean_tones()
    assert denoise.snr_db(x, x) == float("inf")


def test_snr_matches_known_power_ratio():
    clean = clean_tones()
    # Noise with exactly 1/100 the signal power -> SNR = 20 dB.
    noise = 0.1 * clean  # amplitude ratio 0.1 -> power ratio 0.01
    assert denoise.snr_db(clean, clean + noise) == pytest.approx(20.0, abs=1e-9)


def test_notch_removes_hum_band_power():
    clean = clean_tones()
    noisy = signals.add_hum(clean, SR, hum_hz=60.0, rms_fraction=0.30)
    denoised = denoise.notch_filter(noisy, SR)
    reduction = denoise.band_power_reduction_db(noisy, denoised, SR)
    assert reduction > 40.0  # band is essentially emptied


def test_denoising_improves_snr_hum_only():
    clean = clean_tones()
    result = denoise.evaluate_hum_removal(clean, SR)
    # Injected hum at 30% RMS -> SNR before is 10*log10(1/0.3^2) ~ 10.46 dB.
    assert result["snr_before_db"] == pytest.approx(10.46, abs=0.05)
    # A notch removes a pure tone almost completely (60 Hz is a bin
    # center here), so the improvement is dramatic.
    assert result["improvement_db"] > 20.0


def test_denoising_improves_snr_on_synthetic_example():
    noisy, clean = signals.make_synthetic_example()
    denoised = denoise.notch_filter(noisy, signals.EXAMPLE_SAMPLE_RATE)
    before = denoise.snr_db(clean, noisy)
    after = denoise.snr_db(clean, denoised)
    # The example also has broadband noise, which the notch cannot
    # remove, so the gain is positive but bounded.
    assert after > before


def test_notch_preserves_out_of_band_tone():
    clean = clean_tones()
    noisy = signals.add_hum(clean, SR)
    denoised = denoise.notch_filter(noisy, SR)
    freqs, mags = analysis.compute_spectrum(denoised, SR, window=None)
    peaks = dict(analysis.find_peaks(freqs, mags, max_peaks=2))
    # The 440 Hz tone is far outside the 55-65 Hz notch: untouched.
    assert peaks[440.0] == pytest.approx(0.6, abs=1e-9)
    assert peaks[880.0] == pytest.approx(0.3, abs=1e-9)


def test_notch_at_50hz_for_european_mains():
    clean = clean_tones()
    noisy = signals.add_hum(clean, SR, hum_hz=50.0)
    denoised = denoise.notch_filter(noisy, SR, center_hz=50.0)
    assert denoise.snr_db(clean, denoised) > denoise.snr_db(clean, noisy) + 20.0
