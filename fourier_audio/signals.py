"""Synthetic example signals.

Everything in this module is SYNTHETIC: signals are generated from sine
waves and seeded random noise so the analysis pipeline can be demonstrated
and tested against known ground truth. Numbers measured on these signals
describe the synthetic example only -- they are not measurements of any
real recording. See README.md for how to run the toolkit on your own
recording instead.
"""

from __future__ import annotations

import numpy as np

EXAMPLE_SAMPLE_RATE = 8000  # Hz; low rate keeps the example file small


def make_tone(
    frequency_hz: float,
    sample_rate: int,
    duration_s: float,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    """Return a pure sine tone: ``amplitude * sin(2*pi*f*t + phase)``."""
    t = np.arange(int(round(sample_rate * duration_s))) / sample_rate
    return amplitude * np.sin(2 * np.pi * frequency_hz * t + phase)


def rms(samples: np.ndarray) -> float:
    """Root-mean-square amplitude: sqrt(mean(x^2))."""
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2)))


def add_hum(
    samples: np.ndarray,
    sample_rate: int,
    hum_hz: float = 60.0,
    rms_fraction: float = 0.30,
) -> np.ndarray:
    """Return ``samples`` plus a synthetic mains hum at a known level.

    The hum is a sine at ``hum_hz`` scaled so its RMS equals
    ``rms_fraction`` times the signal's RMS. Injecting hum at a *known*
    level is what makes before/after SNR measurements meaningful: the
    original signal stays available as ground truth.
    """
    t = np.arange(len(samples)) / sample_rate
    # A sine with amplitude A has RMS A/sqrt(2), so scale by sqrt(2) to
    # hit the target RMS exactly.
    hum = rms_fraction * rms(samples) * np.sqrt(2.0) * np.sin(2 * np.pi * hum_hz * t)
    return samples + hum


def make_synthetic_example(
    sample_rate: int = EXAMPLE_SAMPLE_RATE,
    duration_s: float = 5.0,
    seed: int = 0,
    noise_std: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the bundled synthetic example: (noisy, clean).

    ``clean`` is a 440 Hz tone (A4) plus a quieter 880 Hz harmonic.
    ``noisy`` adds a 60 Hz hum (15% amplitude) and light Gaussian noise
    (seeded, so the example is identical on every run). The broadband
    noise matters: without it, reconstruction and denoising would look
    artificially perfect, which is exactly the kind of misleading demo
    this project avoids.
    """
    rng = np.random.default_rng(seed)
    clean = (
        make_tone(440.0, sample_rate, duration_s, amplitude=0.6)
        + make_tone(880.0, sample_rate, duration_s, amplitude=0.3)
    )
    hum = make_tone(60.0, sample_rate, duration_s, amplitude=0.15)
    noise = noise_std * rng.standard_normal(len(clean))
    return clean + hum + noise, clean
