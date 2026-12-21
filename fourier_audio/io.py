"""WAV file input/output.

The primary reader uses Python's standard-library ``wave`` module, which
handles uncompressed PCM WAV files (8/16/24/32-bit integer samples) with no
third-party dependency. If ``wave`` cannot parse a file (for example a
floating-point WAV, which some recorders produce), we fall back to
``scipy.io.wavfile`` when SciPy happens to be installed.

All audio is returned as a mono float64 NumPy array scaled to roughly
[-1, 1]. Multi-channel files are averaged down to mono (the same thing
``ffmpeg -ac 1`` does), so content panned to one side is not lost.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def _pcm_bytes_to_float(raw: bytes, sampwidth: int) -> np.ndarray:
    """Convert raw little-endian PCM bytes to floats in [-1, 1]."""
    if sampwidth == 1:
        # 8-bit PCM is unsigned, centered at 128.
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    if sampwidth == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if sampwidth == 3:
        # 24-bit samples: view the bytes as (n, 3), pad each to 4 bytes,
        # then reinterpret as int32 and shift right by 8 to sign-extend.
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((len(triplets), 4), dtype=np.uint8)
        padded[:, 1:] = triplets
        return padded.view("<i4").ravel().astype(np.float64) / float(2**31)
    if sampwidth == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(2**31)
    raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")


def _read_with_wave(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wav:
        n_channels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    samples = _pcm_bytes_to_float(raw, sampwidth)
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return sample_rate, samples


def _read_with_scipy(path: Path) -> tuple[int, np.ndarray]:
    from scipy.io import wavfile

    sample_rate, data = wavfile.read(path)
    samples = data.astype(np.float64)
    if np.issubdtype(data.dtype, np.integer):
        samples = samples / float(np.iinfo(data.dtype).max)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return int(sample_rate), samples


def read_wav(path: str | Path) -> tuple[int, np.ndarray]:
    """Read a WAV file, returning ``(sample_rate, mono_float_samples)``.

    Raises ``ValueError`` with conversion instructions if the file cannot
    be read by either the stdlib reader or the SciPy fallback.
    """
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError(
            f"Cannot read {path.suffix or 'that file'} directly; convert to WAV first, e.g.:\n"
            f"  ffmpeg -i {path} -ac 1 -ar 16000 recording.wav"
        )
    try:
        sample_rate, samples = _read_with_wave(path)
    except (wave.Error, EOFError, ValueError):
        try:
            sample_rate, samples = _read_with_scipy(path)
        except ImportError:
            raise ValueError(
                "This WAV uses a format the standard library cannot read "
                "(probably floating-point samples). Convert it to 16-bit PCM:\n"
                f"  ffmpeg -i {path} -ac 1 -ar 16000 -sample_fmt s16 recording.wav"
            ) from None
    if len(samples) == 0 or float(np.max(np.abs(samples))) <= 0.0:
        raise ValueError("Recording appears silent (all zeros). Re-record and retry.")
    return sample_rate, samples


def write_wav(path: str | Path, sample_rate: int, samples: np.ndarray) -> None:
    """Write mono float samples to a 16-bit PCM WAV file.

    Samples are clipped to [-1, 1] before quantization, so values outside
    that range saturate instead of wrapping around. Scaling uses 32768
    (matching the reader's division) so a write/read roundtrip preserves
    values to within half a quantization step.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(samples * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(int(sample_rate))
        wav.writeframes(pcm.tobytes())
