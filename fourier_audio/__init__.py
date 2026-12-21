"""Fourier audio analysis toolkit.

A small, dependency-light toolkit for analyzing audio with the FFT:

- ``fourier_audio.io``        -- read/write WAV files (stdlib ``wave`` first)
- ``fourier_audio.signals``   -- synthetic example signals (clearly labeled)
- ``fourier_audio.analysis``  -- spectrum, peak detection, reconstruction
- ``fourier_audio.denoise``   -- 60 Hz hum notch filter and SNR measurement

The command-line entry points live in ``scripts/analyse.py`` and
``scripts/denoise.py``. See README.md for usage and LEARN.md for the
underlying Fourier concepts.
"""

from . import analysis, denoise, io, signals

__all__ = ["analysis", "denoise", "io", "signals"]
__version__ = "1.0.0"
