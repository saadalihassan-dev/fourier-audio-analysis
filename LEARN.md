# LEARN.md — Fourier concepts behind this project

A walkthrough of the ideas the code uses, written to be read alongside
`fourier_audio/`. If you can explain each section out loud without
looking, you can defend this project in an interview.

## The 60-second explanation

> "I built a small audio analysis toolkit around the FFT. It computes a
> signal's frequency spectrum, detects the dominant tones, and rebuilds
> the signal from its strongest Fourier components while measuring the
> reconstruction error. It also removes 60 Hz mains hum with a
> frequency-domain notch filter. The interesting parts are the
> measurement questions: how finely can you resolve frequencies, why
> does windowing matter, and how do you measure denoising improvement
> honestly when you don't have a clean reference? I verify everything
> against synthetic signals with known ground truth, and the
> hum-injection test gives real recordings a measurable SNR too."

## 1. From samples to spectrum: the DFT

A recording is a sequence of numbers $x[0], \dots, x[N-1]$ sampled
$f_s$ times per second. The **Discrete Fourier Transform** decomposes it
into sinusoids:

$$X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-2\pi i k n / N}, \qquad k = 0, \dots, N-1$$

Each $X[k]$ is a complex number: its magnitude says how much of
frequency $k f_s / N$ is present, its phase says where that sinusoid
starts. Three consequences drive everything in this project:

- **Frequency resolution.** Adjacent bins are $\Delta f = f_s / N$ Hz
  apart. A 5-second recording at 8 kHz has $N = 40000$, so
  $\Delta f = 0.2$ Hz. Longer recordings resolve frequencies more
  finely — resolution is bought with time, not with sample rate.
- **Nyquist limit.** The highest representable frequency is $f_s / 2$.
  Anything above it in the original sound folds back down as a false
  lower frequency (*aliasing*), which is why recorders low-pass filter
  before sampling.
- **Real signals are symmetric.** For real $x[n]$,
  $X[N-k] = \overline{X[k]}$, so the negative frequencies are redundant.
  NumPy's `rfft` returns only bins $0 \dots N/2$, and `irfft` rebuilds
  the signal from them. That is why `analysis.py` uses `rfft`
  everywhere.

The DFT as written costs $O(N^2)$ operations — every output bin sums
over every input sample. The **FFT** is not a different transform; it is
a family of algorithms that compute the *same* DFT in $O(N \log N)$ by
recursively splitting even/odd indices (Cooley–Tukey). At $N = 40000$
that is the difference between ~1.6 billion and ~600 thousand
operations.

## 2. Spectral leakage and windowing

The DFT implicitly treats your finite recording as one period of an
infinitely repeating signal. If a tone does not complete a whole number
of cycles inside the recording, the repeated signal has a jump
discontinuity at the seam, and that jump spreads the tone's energy
across many neighboring bins. This smearing is **spectral leakage**:
a single pure tone shows up as a tall peak with skirts instead of one
clean spike.

The standard fix is **windowing**: multiply the signal by a smooth
taper (here, a Hann window) that fades to zero at both ends, removing
the seam discontinuity. The trade-off:

- Leakage (skirts/sidelobes) drops dramatically — a quiet tone near a
  loud one becomes visible.
- The peak itself gets *wider* (the main lobe broadens), so two tones
  very close together are harder to separate.

In `compute_spectrum` the windowed spectrum is used for *measuring*
frequencies and amplitudes. Reconstruction deliberately uses the
unwindowed FFT: windowing changes the signal, so a windowed spectrum
cannot rebuild the original. That distinction — window for measurement,
not for reconstruction — is worth being able to state.

Amplitude scaling: dividing $|X[k]|$ by the sum of the window weights
(and doubling non-DC bins for the one-sided spectrum) makes a sine of
amplitude $A$ read as a peak of height $\approx A$. The test suite
checks this exactly for tones that land on bin centers.

## 3. Peak detection

`find_peaks` is deliberately simple and explainable:

1. A bin is a candidate if it beats its left neighbor, ties or beats
   its right neighbor, and exceeds 5% of the largest magnitude.
2. Candidates are accepted strongest-first; any candidate within
   10 Hz of an accepted peak is skipped (one tone with leakage makes a
   *cluster* of high bins — we want one peak per tone).

Limits to know: reported frequencies are bin centers, accurate to
within $\Delta f / 2$. Two tones closer than the separation (or closer
than the window's main lobe) merge into one peak. A standard refinement
is *parabolic interpolation* — fit a parabola to the peak bin and its
two neighbors to estimate the true frequency between bins. That is a
good "how would you improve this?" answer (see exercises).

## 4. Reconstruction from top-k components, and MSE

Keeping only the $k$ largest-magnitude FFT bins and inverse-transforming
gives a rebuilt signal. Why is this the *best* $k$-component
approximation? **Parseval's theorem**: total energy is preserved between
domains,

$$\sum_n |x[n]|^2 = \frac{1}{N} \sum_k |X[k]|^2$$

so the squared reconstruction error equals the energy in the bins we
dropped. Dropping the smallest bins minimizes the dropped energy — top-k
is optimal in the least-squares sense, not just a heuristic.

**MSE** (mean squared error) is $\frac{1}{N}\sum_n (x[n] - \hat{x}[n])^2$.
Because top-$(k{+}1)$ keeps every bin top-$k$ kept, plus one more, MSE
is *monotonically non-increasing* in $k$ — the test suite asserts this.
The synthetic example shows the shape nicely (synthetic numbers):

| k | MSE |
|---|---|
| 10 | 0.002500 |
| 50 | 0.002467 |
| 200 | 0.002370 |
| 1000 | 0.002009 |

The floor at ~0.0025 is the broadband noise variance ($0.05^2$): tones
and hum occupy a few bins, so top-10 already captures everything except
noise, and later components only nibble at noise energy. "MSE vs k"
curves are a compression story: most of a tonal signal's energy is
concentrated in very few components.

## 5. Notch filtering and SNR

Mains hum is (mostly) a 60 Hz sinusoid leaking into recordings from
power wiring. The **notch filter** here is implemented directly on the
FFT: zero every bin in 55–65 Hz, inverse-transform. Everything outside
the band is untouched.

**SNR** in decibels is a power ratio:

$$\text{SNR}_{dB} = 10 \log_{10}\frac{P_{\text{signal}}}{P_{\text{noise}}}$$

+10 dB = 10× the power ratio; +3 dB ≈ 2×. SNR is only defined against a
known clean reference — "noise" means *difference from ground truth*.
Two honest ways to get one:

- **Synthetic ground truth:** generate the clean signal yourself, add
  hum/noise, measure. Verifies the code; says nothing about real audio.
- **Hum injection:** take a real recording as ground truth, add hum at
  a *known* level (here: hum RMS = 30% of signal RMS, so SNR before
  filtering is $10\log_{10}(1/0.3^2) \approx 10.5$ dB), remove it, and
  measure against the original. The hum is artificial; the signal is
  real. This is what `denoise.py --evaluate` does.

Without any reference, the measurable quantity is **band-power
reduction**: how much energy the notch removed from 55–65 Hz. That is
what plain `denoise.py recording.wav` reports.

Limits of the brick-wall FFT notch, worth volunteering before an
interviewer asks:

- Real hum has harmonics at 120, 180, 240 Hz… and drifts slightly; one
  60 Hz notch misses those. (Fix: notch each harmonic, or track the
  hum frequency adaptively.)
- Any genuine signal energy in 55–65 Hz is removed too — a bass note
  at 60 Hz would be collateral damage.
- Zeroing bins is a rectangular frequency response; its impulse
  response rings in the time domain, which can smear transients. A
  smoother notch (raised-cosine edges) trades depth for less ringing.
- The whole-signal FFT assumes the hum is stationary. For time-varying
  noise, a short-time Fourier transform (STFT) with per-frame filtering
  is the standard next step.

## 6. Interview questions and model answers

**Q: What's the difference between the DFT and the FFT?**
A: The DFT is the transform — the definition that maps samples to
frequency bins. The FFT is a fast algorithm for computing it,
$O(N \log N)$ instead of $O(N^2)$, exploiting the periodicity of the
complex exponentials via divide and conquer. Same output, less work.

**Q: Why `rfft` instead of `fft`?**
A: Audio samples are real, so the DFT is conjugate-symmetric and the
negative-frequency half is redundant. `rfft` computes only the
non-negative half — half the memory and work — and `irfft` knows how to
rebuild the real signal from it.

**Q: Your peak says 440.0 Hz. How sure are you?**
A: Within half a bin width, $\Delta f / 2 = f_s / (2N)$. For the
5-second example that's 0.1 Hz. To do better I'd use parabolic
interpolation on the peak and its neighbors, or zero-pad (which
interpolates the spectrum but doesn't add true resolution — a
distinction interviewers like to probe).

**Q: What is spectral leakage and how do you handle it?**
A: The DFT treats the recording as periodic; a tone that doesn't
complete whole cycles creates a seam discontinuity that smears energy
across bins. I apply a Hann window before measuring the spectrum,
which suppresses the leakage skirts at the cost of a wider main lobe.
Reconstruction uses the unwindowed FFT so the rebuilt signal isn't
distorted.

**Q: Why does reconstruction MSE decrease monotonically with k?**
A: Parseval: squared error equals the energy in the dropped bins.
Top-(k+1) drops a strict subset of what top-k dropped, so its error is
never larger. It's also why top-k is the optimal k-component
approximation.

**Q: Your denoiser improved SNR by 7.4 dB on the example. Is that good?**
A: That number is on a synthetic signal with broadband noise the notch
can't touch, so the gain is bounded by the noise floor. On a hum-only
signal the same notch gains 20+ dB because it removes a pure tone
almost completely. The honest summary is before/after SNR *with the
method stated*, not the improvement alone — and on real recordings I
use hum injection so the reference is known.

**Q: What breaks first on real audio?**
A: Non-stationarity. Speech and music change over time; a single
whole-file FFT averages over all of it, so peaks blur and the notch
assumes constant hum. The fix is an STFT — windowed FFTs over short
frames — which gives a spectrogram and per-frame filtering.

**Q: How would you remove hum that drifts between 59.5 and 60.5 Hz?**
A: Widen the notch (more collateral damage), or estimate the hum
frequency per frame with an STFT and notch adaptively. A phase-locked
approach — fit and subtract a sinusoid with slowly varying frequency —
preserves more of the band. Trade-offs everywhere; the right choice
depends on how much genuine 55–65 Hz content the recording has.

**Q: Complexity of your pipeline?**
A: Dominated by the FFTs: $O(N \log N)$ time, $O(N)$ memory. Peak
detection is $O(N)$ plus a sort of candidates; reconstruction sorts bin
magnitudes, $O(N \log N)$. Everything is linearithmic or better, so it
handles minutes of audio easily.

## 7. Exercises to go deeper

1. **Hand-code the DFT** for $N = 8$ with the definition sum, and check
   it against `np.fft.fft`. Then time both at $N = 4096$ and explain
   the gap.
2. **Parabolic peak interpolation:** implement sub-bin frequency
   estimation in `find_peaks` and add a test with a tone at 443.7 Hz.
3. **Window comparison:** plot spectra of the same tone with no window,
   Hann, and Blackman; measure peak width and sidelobe level. Which
   would you pick to detect a quiet tone next to a loud one?
4. **Harmonic notch:** extend `notch_filter` to also notch 120/180 Hz,
   inject hum with harmonics, and measure the improvement over the
   single notch.
5. **Spectrogram:** implement an STFT (e.g., 1024-sample Hann frames,
   50% overlap) and plot a spectrogram of your own voice recording.
   Where do vowels show up?
6. **Compression angle:** for your own recording, find the smallest $k$
   with MSE below 1% of signal power. How does $k$ scale with recording
   length, and why?
