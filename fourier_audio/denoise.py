"""Frequency-domain denoising: 60 Hz hum removal and SNR measurement.

The denoiser is a *notch filter* implemented directly on the FFT: zero
out every frequency bin in a narrow band around the hum frequency
(55-65 Hz by default), then inverse-transform back to the time domain.

SNR (signal-to-noise ratio) is measured in decibels:

    SNR_dB = 10 * log10(P_signal / P_noise)

where P is mean-square power and the "noise" is whatever differs between
the measured signal and a known clean reference. That is why honest SNR
numbers need ground truth: either a synthetic signal whose clean version
we generated, or a real recording with hum injected at a known level
(see ``evaluate_hum_removal``). Without a reference, the measurable
quantity is *band-power reduction* -- how much energy the notch removed
from the hum band -- which ``band_power_reduction_db`` reports.
"""

from __future__ import annotations

import numpy as np

from .signals import add_hum


def notch_filter(
    samples: np.ndarray,
    sample_rate: int,
    center_hz: float = 60.0,
    width_hz: float = 10.0,
) -> np.ndarray:
    """Zero the FFT bins in ``[center_hz - width/2, center_hz + width/2]``.

    Everything outside the notch band passes through unchanged. The
    trade-off is inherent to the method: any genuine signal energy inside
    the band is removed too, and real mains hum also has harmonics at
    120 Hz, 180 Hz, ... that a single 60 Hz notch does not touch (call
    this function once per harmonic, or widen the band, if needed).
    """
    samples = np.asarray(samples, dtype=np.float64)
    n = len(samples)
    spectrum = np.fft.rfft(samples)
    frequencies = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    lo = center_hz - width_hz / 2.0
    hi = center_hz + width_hz / 2.0
    spectrum[(frequencies >= lo) & (frequencies <= hi)] = 0.0
    return np.fft.irfft(spectrum, n=n)


def snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR of ``noisy`` relative to the ``clean`` reference, in dB.

    The noise is ``noisy - clean``. Returns ``inf`` if there is no noise
    at all. A 10 dB SNR means the signal has 10x the noise power; every
    +10 dB is another factor of 10.
    """
    clean = np.asarray(clean, dtype=np.float64)
    noise = np.asarray(noisy, dtype=np.float64) - clean
    p_signal = float(np.mean(clean**2))
    p_noise = float(np.mean(noise**2))
    if p_noise <= 0.0:
        return float("inf")
    if p_signal <= 0.0:
        return float("-inf")
    return 10.0 * np.log10(p_signal / p_noise)


def band_power(samples: np.ndarray, sample_rate: int, lo_hz: float, hi_hz: float) -> float:
    """Total spectral power (sum of |X|^2) in the band [lo_hz, hi_hz]."""
    spectrum = np.fft.rfft(np.asarray(samples, dtype=np.float64))
    frequencies = np.fft.rfftfreq(len(samples), d=1.0 / sample_rate)
    mask = (frequencies >= lo_hz) & (frequencies <= hi_hz)
    return float(np.sum(np.abs(spectrum[mask]) ** 2))


def band_power_reduction_db(
    before: np.ndarray,
    after: np.ndarray,
    sample_rate: int,
    lo_hz: float = 55.0,
    hi_hz: float = 65.0,
) -> float:
    """How much band power filtering removed, in dB (positive = removed).

    This needs no ground-truth reference, so it is the honest metric for
    a recording whose clean version is unknown. After an ideal notch the
    band is essentially empty and this value is very large; treat
    anything above ~60 dB as "band emptied" rather than a precise figure.
    """
    p_before = band_power(before, sample_rate, lo_hz, hi_hz)
    p_after = band_power(after, sample_rate, lo_hz, hi_hz)
    if p_before <= 0.0 or p_after <= 0.0:
        return float("nan")
    return 10.0 * np.log10(p_before / p_after)


def evaluate_hum_removal(
    clean: np.ndarray,
    sample_rate: int,
    hum_hz: float = 60.0,
    rms_fraction: float = 0.30,
    width_hz: float = 10.0,
) -> dict:
    """Measure notch performance against a known clean reference.

    Injects hum at a known level (hum RMS = ``rms_fraction`` of the
    signal RMS, so SNR before filtering is 10*log10(1/rms_fraction^2),
    about 10.5 dB at the default 0.30), applies the notch, and reports
    SNR before/after. Works for both the synthetic example (clean =
    generated tones) and a real recording (clean = your original file);
    in the second case the hum is artificial and known, the signal is
    real -- state the method that way when quoting the numbers.

    Returns a dict with ``noisy`` and ``denoised`` signals plus
    ``snr_before_db``, ``snr_after_db``, and ``improvement_db``.
    """
    noisy = add_hum(clean, sample_rate, hum_hz=hum_hz, rms_fraction=rms_fraction)
    denoised = notch_filter(noisy, sample_rate, center_hz=hum_hz, width_hz=width_hz)
    before = snr_db(clean, noisy)
    after = snr_db(clean, denoised)
    return {
        "noisy": noisy,
        "denoised": denoised,
        "snr_before_db": before,
        "snr_after_db": after,
        "improvement_db": after - before,
    }
