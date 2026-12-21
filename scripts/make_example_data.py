"""Regenerate the bundled synthetic example data and plots.

Writes examples/synthetic_example.wav plus the three README plots
(spectrum, reconstruction, denoised). The example is SYNTHETIC --
generated tones + hum + seeded noise -- and every plot title says so.

Usage:
    python scripts/make_example_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from fourier_audio import analysis, denoise, io, signals

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples"
LABEL = "synthetic example"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noisy, clean = signals.make_synthetic_example()
    sr = signals.EXAMPLE_SAMPLE_RATE
    io.write_wav(EXAMPLES / "synthetic_example.wav", sr, noisy)
    print(f"Wrote {EXAMPLES}/synthetic_example.wav (synthetic)")

    plots = EXAMPLES / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    # Spectrum
    frequencies, magnitudes = analysis.compute_spectrum(noisy, sr)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(frequencies, magnitudes)
    ax.set_xlim(0, 2000)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Spectrum — {LABEL}")
    fig.tight_layout()
    fig.savefig(plots / "spectrum.png", dpi=120)
    plt.close(fig)

    # Reconstruction (top 50 components, first 50 ms)
    recon = analysis.reconstruct_top_k(noisy, 50)
    m = int(0.05 * sr)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    t_ms = np.arange(m) / sr * 1000
    ax.plot(t_ms, noisy[:m], label="original")
    ax.plot(t_ms, recon[:m], label="top-50 reconstruction", linestyle="--")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Reconstruction — {LABEL} (first 50 ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "reconstruction.png", dpi=120)
    plt.close(fig)

    # Denoised vs noisy (first 50 ms; the example is stationary)
    denoised = denoise.notch_filter(noisy, sr)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(t_ms, noisy[:m], label="with 60 Hz hum")
    ax.plot(t_ms, denoised[:m], label="denoised (notch)", linestyle="--")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Denoising — {LABEL} (first 50 ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots / "denoised.png", dpi=120)
    plt.close(fig)

    print(f"Plots written to {plots}/")
    print(
        "Synthetic-example SNR: "
        f"{denoise.snr_db(clean, noisy):.2f} dB -> {denoise.snr_db(clean, denoised):.2f} dB "
        "(synthetic ground truth; see README)"
    )


if __name__ == "__main__":
    main()
