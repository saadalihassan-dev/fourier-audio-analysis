"""Remove 60 Hz mains hum with a frequency-domain notch filter.

Usage:
    python scripts/denoise.py                        # synthetic example, SNR vs ground truth
    python scripts/denoise.py my-recording.wav       # notch a recording, write *_denoised.wav
    python scripts/denoise.py --evaluate my-rec.wav  # hum-injection SNR test on your recording

Three modes:

1. No argument: the bundled SYNTHETIC example, whose clean reference is
   known exactly, so SNR before/after is measured against ground truth.
   These numbers describe the synthetic signal only.
2. A WAV path: applies the notch and writes ``<name>_denoised.wav`` next
   to the input. Reports 55-65 Hz band-power reduction (measurable
   without ground truth).
3. ``--evaluate`` with a WAV path: treats your recording as the clean
   reference, injects 60 Hz hum at a known level (hum RMS = 30% of the
   recording's RMS), notches it out, and reports SNR before/after against
   your original. The hum is artificial and known; the signal is yours.
   Quote it that way ("60 Hz hum-injection test").

A large SNR improvement is expected in modes 1 and 3: a notch removes a
pure tone almost completely. Real hum also has 120/180 Hz harmonics and
slight frequency drift, and the notch removes any genuine signal energy
in 55-65 Hz -- see LEARN.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from fourier_audio import denoise, io, signals

REPO_ROOT = Path(__file__).resolve().parent.parent


def loudest_window(samples: np.ndarray, sample_rate: int, seconds: float = 0.05) -> tuple[int, int]:
    """Start/end indices of the highest-energy short window, for plotting."""
    m = max(1, int(seconds * sample_rate))
    if len(samples) <= m:
        return 0, len(samples)
    energy = np.convolve(samples**2, np.ones(m), mode="valid")
    start = int(np.argmax(energy))
    return start, start + m


def save_plot(noisy: np.ndarray, denoised: np.ndarray, sample_rate: int, label: str, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start, end = loudest_window(noisy, sample_rate)
    t_ms = np.arange(start, end) / sample_rate * 1000
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(t_ms, noisy[start:end], label="with 60 Hz hum")
    ax.plot(t_ms, denoised[start:end], label="denoised (notch)", linestyle="--")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Denoising — {label} (loudest 50 ms)")
    ax.legend()
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "denoised.png", dpi=120)
    plt.close(fig)
    print(f"Plot saved to {out_dir}/denoised.png")


def report_snr(before: float, after: float) -> None:
    print(f"SNR before denoising: {before:.2f} dB")
    print(f"SNR after denoising:  {after:.2f} dB")
    print(f"SNR improvement:      {after - before:.2f} dB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", help="WAV file to denoise (default: synthetic example)")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="hum-injection SNR test: treat the input as clean, add known hum, measure removal",
    )
    parser.add_argument("--hum-hz", type=float, default=60.0, help="hum frequency (use 50 outside the Americas)")
    parser.add_argument("--width-hz", type=float, default=10.0, help="notch width in Hz")
    parser.add_argument("--out-dir", help="directory for the plot (default: examples/plots or ./plots)")
    args = parser.parse_args()

    if args.input is None:
        # Mode 1: synthetic example with known ground truth.
        noisy, clean = signals.make_synthetic_example()
        sample_rate = signals.EXAMPLE_SAMPLE_RATE
        label = "synthetic example"
        denoised = denoise.notch_filter(noisy, sample_rate, args.hum_hz, args.width_hz)
        print(f"Signal: {label}")
        print("Method: SNR against the synthetic clean reference (tones without hum/noise)")
        report_snr(denoise.snr_db(clean, noisy), denoise.snr_db(clean, denoised))
        out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / "examples" / "plots"
        save_plot(noisy, denoised, sample_rate, label, out_dir)
        print("Reminder: these numbers describe the synthetic example only.")
        return

    sample_rate, samples = io.read_wav(args.input)
    label = Path(args.input).name
    out_dir = Path(args.out_dir) if args.out_dir else Path("plots")
    print(f"Signal: {label} | {len(samples)} samples at {sample_rate} Hz ({len(samples) / sample_rate:.1f} s)")

    if args.evaluate:
        # Mode 3: hum-injection evaluation against the user's recording.
        result = denoise.evaluate_hum_removal(
            samples, sample_rate, hum_hz=args.hum_hz, width_hz=args.width_hz
        )
        print("Method: synthetic 60 Hz hum injected at 30% RMS; SNR vs your original recording")
        report_snr(result["snr_before_db"], result["snr_after_db"])
        save_plot(result["noisy"], result["denoised"], sample_rate, label, out_dir)
        return

    # Mode 2: notch the recording and write the result.
    denoised = denoise.notch_filter(samples, sample_rate, args.hum_hz, args.width_hz)
    out_path = Path(args.input).with_name(Path(args.input).stem + "_denoised.wav")
    io.write_wav(out_path, sample_rate, denoised)
    lo, hi = args.hum_hz - args.width_hz / 2, args.hum_hz + args.width_hz / 2
    reduction = denoise.band_power_reduction_db(samples, denoised, sample_rate, lo, hi)
    reduction_str = ">60 dB (band essentially emptied)" if reduction > 60 else f"{reduction:.1f} dB"
    print(f"{lo:.0f}-{hi:.0f} Hz band power reduction: {reduction_str}")
    print(f"Denoised audio written to {out_path}")
    save_plot(samples, denoised, sample_rate, label, out_dir)


if __name__ == "__main__":
    main()
