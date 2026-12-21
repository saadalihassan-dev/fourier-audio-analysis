"""Analyze audio with the FFT: spectrum, dominant frequencies, reconstruction.

Usage:
    python scripts/analyse.py                     # bundled synthetic example
    python scripts/analyse.py my-recording.wav    # your own recording

With no argument it analyzes the bundled SYNTHETIC example (440 Hz +
880 Hz tones with 60 Hz hum and light noise) so the whole pipeline can be
seen working before you record anything. Numbers from the synthetic
example describe that generated signal only.

Outputs: printed dominant frequencies and a reconstruction-MSE table,
plus plots/spectrum.png and plots/reconstruction.png under --out-dir
(default: examples/plots for the synthetic example, ./plots otherwise).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the fourier_audio package importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from fourier_audio import analysis, io, signals

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_input(path_arg: str | None) -> tuple[int, np.ndarray, str, bool]:
    """Return (sample_rate, samples, label, is_synthetic)."""
    if path_arg:
        sample_rate, samples = io.read_wav(path_arg)
        return sample_rate, samples, Path(path_arg).name, False
    noisy, _clean = signals.make_synthetic_example()
    return (
        signals.EXAMPLE_SAMPLE_RATE,
        noisy,
        "synthetic example",
        True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", help="WAV file to analyze (default: synthetic example)")
    parser.add_argument("--out-dir", help="directory for plots (default: examples/plots or ./plots)")
    parser.add_argument("--peaks", type=int, default=5, help="number of dominant frequencies to report")
    parser.add_argument(
        "--ks",
        type=int,
        nargs="+",
        default=[10, 50, 200, 1000],
        help="component counts for the reconstruction MSE table",
    )
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample_rate, samples, label, is_synthetic = load_input(args.input)
    n = len(samples)
    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "examples" / "plots" if is_synthetic else Path("plots")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Signal: {label} | {n} samples at {sample_rate} Hz ({n / sample_rate:.1f} s)")

    # --- Spectrum and dominant frequencies ---
    frequencies, magnitudes = analysis.compute_spectrum(samples, sample_rate)
    peaks = analysis.find_peaks(frequencies, magnitudes, max_peaks=args.peaks)
    print("Dominant frequencies:")
    for freq, mag in peaks:
        print(f"  {freq:8.1f} Hz   amplitude ~{mag:.3f}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(frequencies, magnitudes)
    ax.set_xlim(0, min(2000, sample_rate / 2))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Spectrum — {label}")
    fig.tight_layout()
    fig.savefig(out_dir / "spectrum.png", dpi=120)
    plt.close(fig)

    # --- Reconstruction from the top-k Fourier components ---
    print("\nReconstruction MSE vs number of components:")
    for k, mse in analysis.mse_curve(samples, args.ks):
        print(f"  top {k:>5} components: MSE = {mse:.6f}")

    recon = analysis.reconstruct_top_k(samples, 50)
    m = int(0.05 * sample_rate)  # first 50 ms
    fig, ax = plt.subplots(figsize=(8, 3.5))
    t_ms = np.arange(m) / sample_rate * 1000
    ax.plot(t_ms, samples[:m], label="original")
    ax.plot(t_ms, recon[:m], label="top-50 reconstruction", linestyle="--")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Reconstruction — {label} (first 50 ms)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "reconstruction.png", dpi=120)
    plt.close(fig)

    print(f"\nPlots saved to {out_dir}/spectrum.png and {out_dir}/reconstruction.png")
    if is_synthetic:
        print("Reminder: these numbers describe the synthetic example only.")
        print("Run on your own recording: python scripts/analyse.py your-recording.wav")


if __name__ == "__main__":
    main()
