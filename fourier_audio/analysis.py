"""FFT spectrum analysis: spectra, peak detection, and reconstruction.

Conventions used throughout:

- We use ``numpy.fft.rfft`` because audio samples are real numbers, and
  the DFT of a real signal is conjugate-symmetric -- the negative
  frequencies carry no extra information, so ``rfft`` only returns the
  non-negative half.
- Frequency bin ``k`` corresponds to ``k * sample_rate / n`` Hz, so the
  frequency resolution is ``sample_rate / n`` Hz: longer recordings
  resolve frequencies more finely.
- Magnitudes are scaled to a one-sided *amplitude* spectrum: a pure sine
  of amplitude A shows up as a peak of height approximately A (exactly A
  when the tone falls on a bin center and no window is applied).
"""

from __future__ import annotations

import numpy as np


def compute_spectrum(
    samples: np.ndarray,
    sample_rate: int,
    window: str | None = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frequencies_hz, magnitudes)`` for a real signal.

    ``window`` is ``"hann"`` (default) or ``None``. Windowing tapers the
    signal to zero at both ends before the FFT, which greatly reduces
    spectral leakage -- energy from one tone smearing into neighboring
    bins -- at the cost of slightly wider peaks. Use the windowed
    spectrum for *measuring* frequencies; reconstruction (below) uses the
    unwindowed FFT because windowing would distort the rebuilt signal.
    """
    samples = np.asarray(samples, dtype=np.float64)
    n = len(samples)
    if window is None:
        weights = np.ones(n)
    elif window == "hann":
        weights = np.hanning(n)
    else:
        raise ValueError(f"Unknown window: {window!r} (use 'hann' or None)")

    spectrum = np.fft.rfft(samples * weights)
    frequencies = np.fft.rfftfreq(n, d=1.0 / sample_rate)

    # One-sided amplitude scaling: divide by the window sum (so a sine
    # reads its true amplitude), then double every bin except DC and
    # Nyquist, whose energy has no negative-frequency partner.
    magnitudes = np.abs(spectrum) / np.sum(weights)
    magnitudes[1:] *= 2.0
    if n % 2 == 0:
        magnitudes[-1] /= 2.0  # undo doubling at the Nyquist bin
    return frequencies, magnitudes


def find_peaks(
    frequencies: np.ndarray,
    magnitudes: np.ndarray,
    max_peaks: int = 5,
    min_separation_hz: float = 10.0,
    threshold_ratio: float = 0.05,
) -> list[tuple[float, float]]:
    """Find dominant frequencies as local maxima of the spectrum.

    A bin is a peak candidate if it is strictly greater than its left
    neighbor and at least its right neighbor, and its magnitude is at
    least ``threshold_ratio`` times the largest magnitude. Candidates are
    then accepted strongest-first, skipping any that fall within
    ``min_separation_hz`` of an already-accepted peak (a single tone with
    leakage produces a cluster of high bins; we want one peak per tone).

    Returns ``[(frequency_hz, magnitude), ...]`` sorted by magnitude,
    strongest first. Frequencies are bin centers, so each is accurate to
    within half a bin width (``sample_rate / (2n)`` Hz).
    """
    frequencies = np.asarray(frequencies, dtype=np.float64)
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    if len(magnitudes) < 3:
        return []

    threshold = threshold_ratio * float(np.max(magnitudes))
    candidates = [
        i
        for i in range(1, len(magnitudes) - 1)
        if magnitudes[i] > magnitudes[i - 1]
        and magnitudes[i] >= magnitudes[i + 1]
        and magnitudes[i] >= threshold
    ]
    # Strongest first, so separation filtering keeps the true peak of a
    # cluster rather than a shoulder bin.
    candidates.sort(key=lambda i: magnitudes[i], reverse=True)

    peaks: list[tuple[float, float]] = []
    for i in candidates:
        if all(abs(frequencies[i] - f) >= min_separation_hz for f, _ in peaks):
            peaks.append((float(frequencies[i]), float(magnitudes[i])))
        if len(peaks) >= max_peaks:
            break
    return peaks


def reconstruct_top_k(samples: np.ndarray, k: int) -> np.ndarray:
    """Rebuild a signal keeping only its ``k`` largest FFT components.

    "Largest" means largest magnitude in the rfft. Keeping the top-k bins
    is the best k-component approximation in the least-squares sense:
    by Parseval's theorem, the squared error equals the energy in the
    bins we dropped, so dropping the smallest bins minimizes the error.
    """
    samples = np.asarray(samples, dtype=np.float64)
    n = len(samples)
    spectrum = np.fft.rfft(samples)
    if k >= len(spectrum):
        return samples.copy()
    keep = np.argsort(np.abs(spectrum))[::-1][:k]
    truncated = np.zeros_like(spectrum)
    truncated[keep] = spectrum[keep]
    return np.fft.irfft(truncated, n=n)


def mean_squared_error(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error between two signals: mean((a - b)^2)."""
    return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def reconstruction_mse(samples: np.ndarray, k: int) -> float:
    """MSE of the top-k reconstruction against the original signal."""
    return mean_squared_error(samples, reconstruct_top_k(samples, k))


def mse_curve(samples: np.ndarray, ks: list[int]) -> list[tuple[int, float]]:
    """Return ``[(k, mse), ...]`` for each k in ``ks``.

    MSE is non-increasing in k: the top-(k+1) reconstruction keeps every
    bin the top-k one kept, plus one more, so its error can only shrink.
    """
    return [(k, reconstruction_mse(samples, k)) for k in ks]
