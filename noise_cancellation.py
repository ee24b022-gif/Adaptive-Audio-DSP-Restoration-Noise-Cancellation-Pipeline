"""
Automatic Hum Detection & Noise Cancellation Engine
====================================================
Paste each cell into a separate Jupyter notebook cell.
"""

# ═══════════════════════════════════════════════════════════════════
#  CELL 1 — Imports
# ═══════════════════════════════════════════════════════════════════
import numpy as np
import scipy.signal as signal
import scipy.ndimage as ndimage
import soundfile as sf
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ═══════════════════════════════════════════════════════════════════
#  CELL 2 — Signal Generator
# ═══════════════════════════════════════════════════════════════════

def generate_signal(hum_freq=500.0, seed=42):
    """
    Generates a clean musical signal corrupted with:
      - A narrowband hum at hum_freq Hz (hidden from the detector)
      - Broadband white Gaussian noise (hiss)
    """
    np.random.seed(seed)
    Fs       = 44100
    duration = 5.0
    t = np.linspace(0, duration, int(Fs * duration), endpoint=False)

    # Clean signal: two musical tones
    clean = (np.sin(2 * np.pi * 3000.0  * t)
           + 0.5 * np.sin(2 * np.pi * 659.25 * t))
    clean /= np.max(np.abs(clean))

    hum  = 0.3 * np.sin(2 * np.pi * hum_freq * t)   # unknown to detector
    hiss = 0.05 * np.random.randn(len(t))

    corrupted = clean + hum + hiss

    sf.write('clean_signal.wav',     clean,     Fs)
    sf.write('corrupted_signal.wav', corrupted, Fs)
    print(f"✅ Signals saved  |  Fs = {Fs} Hz  |  Hum hidden @ {hum_freq} Hz")
    return clean, corrupted, Fs


clean_audio, corrupted_audio, Fs = generate_signal(hum_freq=500.0)


# ═══════════════════════════════════════════════════════════════════
#  CELL 3 — Automatic Hum Detector
# ═══════════════════════════════════════════════════════════════════

# ── 1. Manual Welch PSD ──────────────────────────────────────────────────────

def manual_welch(audio, fs, nperseg=8192):
    """
    Segment-loop Welch PSD with Blackman window.
    Avoids scipy's sliding_window_view crash on large arrays.
    Blackman window gives lower spectral leakage than Hann,
    producing sharper and more accurately localised peaks.
    """
    n       = len(audio)
    nperseg = min(nperseg, n)
    step    = nperseg // 2
    win     = np.blackman(nperseg)
    scale   = 1.0 / (fs * np.sum(win ** 2))
    n_segs  = max(1, (n - nperseg) // step + 1)
    psd     = np.zeros(nperseg // 2 + 1)

    for k in range(n_segs):
        s   = k * step
        seg = audio[s : s + nperseg] * win
        psd += np.abs(np.fft.rfft(seg)) ** 2

    psd  *= scale / n_segs
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, psd


# ── 2. Spectral Floor — Minimum Statistics ───────────────────────────────────

def estimate_spectral_floor(psd_db, kernel_fraction=0.08):
    """
    Minimum-statistics spectral floor using scipy.ndimage.

    Why minimum instead of median?
    ──────────────────────────────
    Median filter rises between clustered peaks (e.g., hum at 500 Hz
    and a signal at 600 Hz), causing the weaker peak to fall below
    the elevated floor and be missed entirely.

    Minimum filter always tracks *below* all peaks so the weaker
    hum still stands above the floor.
    A follow-up uniform smooth removes jagged artefacts without
    re-inflating the floor back up toward the peaks.
    """
    kernel       = max(int(len(psd_db) * kernel_fraction) | 1, 51)
    floor_min    = ndimage.minimum_filter(psd_db, size=kernel,
                                         mode='reflect')
    floor_smooth = ndimage.uniform_filter(floor_min,
                                         size=kernel // 4 | 1,
                                         mode='reflect')
    return floor_smooth


# ── 3. Harmonic Scoring + Amplitude Guard ────────────────────────────────────

def score_candidate(f0, freqs, residual, psd_db, threshold_db, tol_hz=5.0):
    """
    Count confirmed harmonics of candidate fundamental f0.

    Amplitude Guard
    ───────────────
    Real hum harmonics decay with harmonic number and are always
    weaker than (or close to) f0.
    A music note that is STRONGER than the hum fundamental cannot
    be a true harmonic — it is rejected, preventing the algorithm
    from notching musical content.
    """
    freq_res = freqs[1] - freqs[0]
    tol      = max(2, int(np.ceil(tol_hz / freq_res)))
    nyquist  = freqs[-1]

    idx_f0      = np.searchsorted(freqs, f0)
    win_f0      = slice(max(0, idx_f0 - tol),
                        min(len(psd_db), idx_f0 + tol + 1))
    power_f0_db = np.max(psd_db[win_f0])

    if np.max(residual[win_f0]) < threshold_db:
        return 0, []          # fundamental not prominent enough

    confirmed = []
    for n in range(1, int(nyquist / f0) + 1):
        i  = np.searchsorted(freqs, n * f0)
        lo = max(0, i - tol)
        hi = min(len(psd_db), i + tol + 1)

        if np.max(residual[lo:hi]) > threshold_db:
            best_bin       = lo + np.argmax(residual[lo:hi])
            harmonic_power = psd_db[best_bin]

            # Amplitude guard: harmonic ≤ fundamental + 6 dB
            if harmonic_power <= power_f0_db + 6.0:
                confirmed.append(freqs[best_bin])

    return len(confirmed), confirmed


# ── 4. Parabolic Sub-bin Interpolation ───────────────────────────────────────

def parabolic_interpolate(freqs, spectrum, peak_idx):
    """
    3-point parabola fit for sub-bin peak localisation.

      δ = 0.5 × (α − γ) / (α − 2β + γ)
      refined_freq = freqs[k] + δ × bin_width

    Reduces frequency error from ±5 Hz (bin width) down to ±0.1 Hz.
    """
    if peak_idx <= 0 or peak_idx >= len(spectrum) - 1:
        return freqs[peak_idx]

    alpha = spectrum[peak_idx - 1]
    beta  = spectrum[peak_idx]
    gamma = spectrum[peak_idx + 1]

    denom = alpha - 2 * beta + gamma
    if abs(denom) < 1e-10:
        return freqs[peak_idx]

    delta    = 0.5 * (alpha - gamma) / denom
    freq_res = freqs[1] - freqs[0]
    return freqs[peak_idx] + delta * freq_res


# ── 5. Zero-Padded FFT Fine Refinement ───────────────────────────────────────

def zeropad_refine(audio, fs, f0_coarse, n_pad=8, tol_hz=15.0):
    """
    Sub-Hz frequency refinement via zero-padded FFT.

    Zero-padding N× gives N× finer bin spacing (sinc interpolation).
    With 5s @ 44100 Hz and n_pad=8:
      Original bin width    ≈ 5.38 Hz
      Zero-padded bin width ≈ 0.025 Hz

    Parabolic interpolation on top gives < 1 mHz accuracy.
    """
    N        = len(audio) * n_pad
    spectrum = np.abs(np.fft.rfft(audio, n=N))
    freqs    = np.fft.rfftfreq(N, d=1.0 / fs)

    lo = np.searchsorted(freqs, f0_coarse - tol_hz)
    hi = np.searchsorted(freqs, f0_coarse + tol_hz)
    if lo >= hi:
        return f0_coarse

    local_spec  = spectrum[lo:hi]
    local_freqs = freqs[lo:hi]
    peak_idx    = np.argmax(local_spec)

    if 0 < peak_idx < len(local_spec) - 1:
        return parabolic_interpolate(local_freqs, local_spec, peak_idx)
    return local_freqs[peak_idx]


# ── 6. Temporal Stationarity Validation ──────────────────────────────────────

def stationarity_score(audio, fs, f0, nperseg=1024, tol_hz=5.0):
    """
    Measures how time-constant a frequency component is.

    Hum is a pure sinusoid — amplitude constant across all frames
    → temporal variance ≈ 0 → stationarity score ≈ 1.0

    Music/speech — amplitude changes over time
    → temporal variance > 0 → stationarity score < 0.85

    Score guide:
      > 0.90  → almost certainly hum
      0.75–0.90 → possibly hum (sustained note)
      < 0.75  → music or speech, not hum
    """
    f, t, Sxx = signal.spectrogram(audio, fs, nperseg=nperseg)
    bin_idx   = np.argmin(np.abs(f - f0))
    tol_bins  = max(1, int(np.ceil(tol_hz / (f[1] - f[0]))))
    lo        = max(0, bin_idx - tol_bins)
    hi        = min(Sxx.shape[0], bin_idx + tol_bins + 1)

    mag_over_time = np.mean(np.abs(Sxx[lo:hi, :]), axis=0)
    cv            = np.std(mag_over_time) / (np.mean(mag_over_time) + 1e-10)
    return float(1.0 - min(cv, 1.0))


# ── 7. Main Detector ─────────────────────────────────────────────────────────

def detect_hum(audio, fs,
               candidate_range=(30, 800),
               nperseg=8192,
               threshold_db=5.0,
               min_harmonics=1,
               prominence_db=4.0):
    """
    Fully automatic hum detector — no prior knowledge of hum frequency.

    Pass 1 — Harmonic structure scoring   (50/60 Hz mains hum)
    Pass 2 — Stationarity-ranked fallback (pure-tone motor/mechanical hum)
    """
    freqs, psd = manual_welch(audio, fs, nperseg)
    psd_db     = 10 * np.log10(psd + 1e-30)
    floor_db   = estimate_spectral_floor(psd_db)
    residual   = psd_db - floor_db

    lo = np.searchsorted(freqs, candidate_range[0])
    hi = np.searchsorted(freqs, candidate_range[1])

    peak_idx, _ = signal.find_peaks(residual[lo:hi], prominence=prominence_db)
    peak_idx   += lo
    cand_freqs  = freqs[peak_idx]

    print(f"🔎 {len(cand_freqs)} candidate peak(s) in "
          f"[{candidate_range[0]}–{candidate_range[1]}] Hz: "
          f"{np.round(cand_freqs, 1)}")

    # ── Pass 1: harmonic scoring ──────────────────────────────────────────────
    best_score, best_f0, best_harmonics = 0, None, []
    for f0 in cand_freqs:
        score, harmonics = score_candidate(f0, freqs, residual,
                                           psd_db, threshold_db)
        stat = stationarity_score(audio, fs, f0)
        print(f"   f0 = {f0:.1f} Hz  →  {score} harmonic(s)  |  "
              f"stationarity = {stat:.3f}")
        if score > best_score:
            best_score, best_f0, best_harmonics = score, f0, harmonics

    if best_score >= min_harmonics:
        hum_freqs = np.array(sorted(set(best_harmonics)))
        print(f"\n✅ PASS 1 — Fundamental = {best_f0:.1f} Hz  "
              f"({len(hum_freqs)} freq(s) to notch)")

    elif len(peak_idx):
        # ── Pass 2: stationarity-ranked single-tone ───────────────────────────
        print("\n⚠️  Pass 1 found no harmonic structure.")
        print("   Running Pass 2 — stationarity-ranked single-tone search…")

        ranked = sorted(
            [(freqs[i], stationarity_score(audio, fs, freqs[i]), residual[i])
             for i in peak_idx],
            key=lambda x: (x[1], x[2]),
            reverse=True
        )

        for f_cand, stat, prom in ranked:
            print(f"   {f_cand:.1f} Hz  |  stationarity = {stat:.3f}  |  "
                  f"prominence = {prom:.1f} dB")

        best_f0   = ranked[0][0]
        hum_freqs = np.array([best_f0])
        print(f"\n✅ PASS 2 — Best candidate = {best_f0:.1f} Hz  "
              f"(stationarity = {ranked[0][1]:.3f})")

    else:
        hum_freqs, best_f0 = np.array([]), None
        print("\n✅ No hum detected — signal appears clean.")

    return hum_freqs, best_f0, freqs, psd_db, floor_db


# ── Run Detector ──────────────────────────────────────────────────────────────
hum_freqs, hum_f0, psd_freqs, psd_db, floor_db = detect_hum(
    corrupted_audio, Fs,
    candidate_range=(30, 800),
    nperseg=8192,
    threshold_db=5.0,
    min_harmonics=1,
    prominence_db=4.0,
)

# ── Frequency Refinement ──────────────────────────────────────────────────────
if hum_f0 is not None:
    coarse_idx   = np.argmin(np.abs(psd_freqs - hum_f0))
    f0_parabolic = parabolic_interpolate(psd_freqs, psd_db, coarse_idx)
    f0_refined   = zeropad_refine(corrupted_audio, Fs,
                                  f0_parabolic, n_pad=8, tol_hz=15.0)

    # Sanity check: reject if refinement drifted > 10 Hz
    if abs(f0_refined - hum_f0) > 10.0:
        print(f"⚠️  Refinement drifted — using parabolic estimate")
        f0_refined = f0_parabolic

    hum_freqs_refined = np.array([f0_refined])
    Q_dynamic         = 50.0

    print(f"\n📐 Frequency Refinement:")
    print(f"   Coarse  (Welch bin)    : {hum_f0:.4f} Hz")
    print(f"   Stage A (parabolic)    : {f0_parabolic:.4f} Hz")
    print(f"   Stage B (zero-pad FFT) : {f0_refined:.4f} Hz")
    print(f"   Notch Q = {Q_dynamic:.0f}  →  "
          f"bandwidth = {f0_refined / Q_dynamic:.2f} Hz")
else:
    hum_freqs_refined = np.array([])
    Q_dynamic         = 50.0


# ═══════════════════════════════════════════════════════════════════
#  CELL 4 — Restoration Pipeline
# ═══════════════════════════════════════════════════════════════════

def compute_snr(clean, estimate):
    """
    Production-grade Phase-Aligned SNR Calculator.
    Finds and corrects alignment shifts caused by filter group delays
    to calculate the true mathematical SNR.
    """
    # Compute cross-correlation to find any timing lag
    # Focus on the first second of audio (44100 samples) for robust lag estimation
    correlation = signal.correlate(clean[:44100], estimate[:44100], mode='same')
    lags = signal.correlation_lags(len(clean[:44100]), len(estimate[:44100]), mode='same')
    lag = lags[np.argmax(correlation)]
    
    # Realign the estimate signal if a lag is detected:
    # - If lag < 0: The estimate is delayed by |lag| samples. Shift left to align.
    # - If lag > 0: The estimate is advanced by |lag| samples. Shift right to align.
    if lag < 0:
        shift = abs(lag)
        estimate_aligned = np.pad(estimate, (0, shift))[shift:]
    elif lag > 0:
        shift = lag
        estimate_aligned = np.pad(estimate, (shift, 0))[:-shift]
    else:
        estimate_aligned = estimate.copy()
        
    n = min(len(clean), len(estimate_aligned))
    noise = estimate_aligned[:n] - clean[:n]
    return 10 * np.log10(np.mean(clean[:n] ** 2) / (np.mean(noise ** 2) + 1e-30))


def apply_notch_cascade(audio, fs, hum_freqs, Q=50.0):
    """
    Zero-phase IIR notch cascade (filtfilt).
    filtfilt = forward + backward pass → zero phase, zero delay.
    Q = 50 → 3-dB bandwidth = f0 / 50 (e.g. 10 Hz at 500 Hz).
    """
    out = audio.copy()
    ba  = []
    for f in hum_freqs:
        if 0 < f < fs / 2:
            b, a = signal.iirnotch(f, Q, fs)
            out  = signal.filtfilt(b, a, out)
            ba.append((b, a))
    return out, ba


snr_in = compute_snr(clean_audio, corrupted_audio)

# ── Stage I: Notch ────────────────────────────────────────────────────────────
print("=" * 58)
print("STAGE I — IIR Notch Filter")
print("=" * 58)

if len(hum_freqs_refined) == 0:
    print("  ✅ No hum detected — notch stage skipped.")
    stage1 = corrupted_audio.copy()
    stage1 /= np.max(np.abs(stage1))
    snr_s1 = snr_in
else:
    stage1, notch_ba = apply_notch_cascade(
        corrupted_audio, Fs, hum_freqs_refined, Q=Q_dynamic
    )
    stage1 /= np.max(np.abs(stage1))
    sf.write('stage1_notch.wav', stage1, Fs)

    snr_s1 = compute_snr(clean_audio, stage1)
    print(f"  Notch @ {hum_freqs_refined[0]:.4f} Hz  "
          f"|  Q = {Q_dynamic:.0f}  "
          f"|  BW = {hum_freqs_refined[0] / Q_dynamic:.2f} Hz")
    print(f"  SNR input       : {snr_in:.2f} dB")
    print(f"  SNR after notch : {snr_s1:.2f} dB  "
          f"(Δ {snr_s1 - snr_in:+.2f} dB)")


# ── Stage II: 3-Band FIR EQ ──────────────────────────────────────────────────
print("\n" + "=" * 58)
print("STAGE II — 3-Band FIR Equalizer (Hiss Suppression)")
print("=" * 58)

num_taps    = 101
low_cutoff  = 300    # Hz — low / mid split
high_cutoff = 4000   # Hz — mid / high split
                     # 3000 Hz note sits safely inside the mid band

lpf = signal.firwin(num_taps, low_cutoff,
                    fs=Fs, pass_zero='lowpass')
bpf = signal.firwin(num_taps, [low_cutoff, high_cutoff],
                    fs=Fs, pass_zero='bandpass')
hpf = signal.firwin(num_taps, high_cutoff,
                    fs=Fs, pass_zero='highpass')

stage2 = (1.0  * signal.lfilter(lpf, 1.0, stage1)
        + 1.0  * signal.lfilter(bpf, 1.0, stage1)
        + 0.05 * signal.lfilter(hpf, 1.0, stage1))
stage2 /= np.max(np.abs(stage2))
sf.write('stage2_restored.wav', stage2, Fs)

delay  = (num_taps - 1) // 2
snr_s2 = compute_snr(clean_audio, stage2[delay:])

print(f"  Bands  :  0–{low_cutoff} Hz  "
      f"|  {low_cutoff}–{high_cutoff} Hz  "
      f"|  {high_cutoff}+ Hz")
print(f"  Gains  :  1.0  |  1.0  |  0.05  "
      f"({20 * np.log10(0.05):.0f} dB on hiss)")
print(f"  SNR after EQ : {snr_s2:.2f} dB  "
      f"(Δ {snr_s2 - snr_in:+.2f} dB total)")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 58)
print("  SUMMARY")
print("=" * 58)
print(f"  {'Corrupted (input)':<30} {snr_in:>7.2f} dB")
print(f"  {'Stage I  — Notch':<30} {snr_s1:>7.2f} dB   Δ {snr_s1 - snr_in:+.2f}")
print(f"  {'Stage II — EQ (restored)':<30} {snr_s2:>7.2f} dB   Δ {snr_s2 - snr_in:+.2f}")


# ═══════════════════════════════════════════════════════════════════
#  CELL 5 — Visualization
# ═══════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(15, 16), constrained_layout=True)
fig.suptitle('Automatic Hum Detection & Noise Cancellation Engine',
             fontsize=14, fontweight='bold')
gs  = GridSpec(3, 2, figure=fig, height_ratios=[1.3, 1, 1])

# ── Row 1: PSD + detection overlay ───────────────────────────────────────────
ax_psd   = fig.add_subplot(gs[0, :])
residual = psd_db - floor_db

ax_psd.plot(psd_freqs, psd_db,   color='steelblue', lw=0.8,
            label='PSD (corrupted)')
ax_psd.plot(psd_freqs, floor_db, color='orange',    lw=1.5, ls='--',
            label='Spectral floor (min-stats)')
ax_psd.fill_between(psd_freqs, floor_db, psd_db,
                    where=(residual > 5),
                    color='red', alpha=0.20,
                    label='Peaks above floor')

if hum_f0 is not None:
    ax_psd.axvline(hum_f0, color='red', lw=1.5, ls='--',
                   label=f'Detected hum ≈ {hum_f0:.1f} Hz')

if len(hum_freqs_refined):
    ax_psd.axvline(hum_freqs_refined[0], color='lime', lw=1.5, ls=':',
                   label=f'Refined  =  {hum_freqs_refined[0]:.4f} Hz')

ax_psd.set_xlim(0, min(Fs / 2, 6000))
ax_psd.set_xlabel('Frequency (Hz)')
ax_psd.set_ylabel('Power (dB)')
ax_psd.set_title('Spectral Analysis — Automatic Hum Detection')
ax_psd.legend(loc='upper right', fontsize=8)
ax_psd.grid(True, alpha=0.3)


# ── Rows 2 & 3: Spectrograms ──────────────────────────────────────────────────
def plot_spec(ax, audio, fs, title, snr=None):
    f, t, S = signal.spectrogram(audio, fs, nperseg=1024)
    im = ax.pcolormesh(t, f,
                       10 * np.log10(S + 1e-12),
                       shading='gouraud',
                       vmin=-100, vmax=-20,
                       cmap='inferno')
    ttl = title if snr is None else f"{title}   SNR = {snr:.1f} dB"
    ax.set_title(ttl, fontsize=9, fontweight='bold')
    ax.set_ylim(0, 5000)
    ax.set_ylabel('Freq (Hz)')
    return im


plot_spec(fig.add_subplot(gs[1, 0]), clean_audio,     Fs,
          '① Clean Reference')
plot_spec(fig.add_subplot(gs[1, 1]), corrupted_audio, Fs,
          '② Corrupted Input',    snr_in)
plot_spec(fig.add_subplot(gs[2, 0]), stage1,          Fs,
          '③ After Notch Filter', snr_s1)
im = plot_spec(fig.add_subplot(gs[2, 1]), stage2[delay:], Fs,
               '④ Fully Restored',    snr_s2)

for ax in fig.axes[1:]:
    ax.set_xlabel('Time (s)')

fig.colorbar(im, ax=fig.axes[1:], label='Power (dB/Hz)', shrink=0.6)
plt.savefig('hum_detection_engine.png', dpi=200, bbox_inches='tight')
plt.show()
print("📊 Saved hum_detection_engine.png")
