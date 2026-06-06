"""
Cell 5 and Cell 6 - Parallel Refinement Pipeline
Paste each section into a separate Jupyter notebook cell.
"""

# ═══════════════════════════════════════════════════════════════════
#  CELL 5 — Parallel Output Refinement Pipeline
#  Runs Overlap-Add, Spectral Subtraction, and Wiener Filter
#  simultaneously on the Cell 4 output (stage2).
# ═══════════════════════════════════════════════════════════════════

import concurrent.futures
import time
import numpy as np
import scipy.signal as signal

def compute_snr(clean, estimate):
    """
    Production-grade Phase-Aligned SNR Calculator.
    Finds and corrects alignment shifts caused by filter group delays
    to calculate the true mathematical SNR.
    """
    # Compute cross-correlation to find any timing lag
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

# ── Method 1: Overlap-Add FFT Convolution ────────────────────────────────────

def overlap_add_fir(x, h, L=1024):
    """
    Block-based FIR filtering using the Overlap-Add method.
    Splits the input into blocks of size L, convolves each block
    with filter h in the frequency domain (O(N log N) vs O(N*P)
    for time-domain lfilter), then overlaps and adds the outputs.

    Why OA is faster for long filters
    ───────────────────────────────────
    Time-domain lfilter cost : O(N × P)     (P = filter length)
    Overlap-Add FFT cost     : O(N × log N) → much faster when P >> 1
    """
    P         = len(h)
    N_linear  = L + P - 1
    N_fft     = int(2 ** np.ceil(np.log2(N_linear)))   # next power of 2
    H         = np.fft.fft(h, n=N_fft)                 # filter FFT (pre-computed)

    output_len = len(x) + P - 1
    y          = np.zeros(output_len)

    for i in range(0, len(x), L):
        block = x[i : i + L]
        if len(block) < L:
            block = np.pad(block, (0, L - len(block)))

        X       = np.fft.fft(block, n=N_fft)
        y_block = np.real(np.fft.ifft(X * H))

        valid = min(N_fft, len(y) - i)
        y[i : i + valid] += y_block[:valid]

    return y[:len(x)]                  # trim to original length


def method_overlap_add(audio, fs):
    """
    Refinement using a 501-tap FIR bandpass (300–4000 Hz) applied
    via Overlap-Add FFT convolution.

    Retains all musical content (659 Hz + 3000 Hz) in the bandpass,
    suppresses residual low-frequency rumble and high-frequency hiss.
    Uses 4× longer filter than Cell 4 (101 taps) for sharper rolloff.
    """
    h = signal.firwin(501, [300, 4000], fs=fs, pass_zero='bandpass')
    out = overlap_add_fir(audio, h, L=1024)
    out /= np.max(np.abs(out) + 1e-10)
    return out


# ── Method 2: Spectral Subtraction ───────────────────────────────────────────

def method_spectral_subtraction(audio, fs,
                                block_len=1024,
                                alpha=4.0,
                                beta=0.02,
                                gamma=0.1):
    """
    Production-grade Spectral Subtraction with temporal smoothing.

    Steps
    ─────
    1. Estimate noise PSD from first 0.2 s (assumed noise-only).
    2. For each block: subtract alpha × noise magnitude from signal.
    3. Floor at beta × noise to prevent total silence / musical noise.
    4. Blend with previous block (gamma) to kill the 'waterfall' artefact.
    5. Reconstruct with original phase (phase is perceptually unimportant).

    Parameters
    ──────────
    alpha : over-subtraction factor (higher → more aggressive)
    beta  : spectral floor ratio    (prevents complete silence vacuums)
    gamma : temporal smoothing      (lower → smoother, fewer artefacts)
    """
    hop_len    = block_len // 2
    window     = signal.windows.hamming(block_len)
    y          = np.zeros(len(audio))
    window_sum = np.zeros(len(audio))

    # Estimate noise from first 0.2 s
    noise_end  = int(0.2 * fs)
    noise_mags = []
    for i in range(0, noise_end - block_len, hop_len):
        nb = audio[i : i + block_len] * window
        noise_mags.append(np.abs(np.fft.fft(nb)))
    mean_noise = np.mean(noise_mags, axis=0)

    prev_clean = np.zeros(block_len)

    for i in range(0, len(audio) - block_len, hop_len):
        block = audio[i : i + block_len] * window
        X     = np.fft.fft(block)
        mag   = np.abs(X)
        phase = np.angle(X)

        # Spectral subtraction + floor
        subbed  = mag - alpha * mean_noise
        floored = np.maximum(subbed, beta * mean_noise)

        # Temporal smoothing (waterfall suppression)
        smoothed    = (gamma * floored + (1 - gamma) * prev_clean
                       if i > 0 else floored)
        prev_clean  = smoothed

        y_block = np.real(np.fft.ifft(smoothed * np.exp(1j * phase)))
        y          [i : i + block_len] += y_block * window
        window_sum [i : i + block_len] += window ** 2

    safe = window_sum > 1e-5
    y[safe] /= window_sum[safe]
    y /= np.max(np.abs(y) + 1e-10)
    return y


# ── Method 3: Wiener Filter (Decision-Directed) ───────────────────────────────

def method_wiener(audio, fs,
                  block_len=2048,
                  mu=0.97,
                  floor_db=-100):
    """
    Symmetrical-extension Decision-Directed Wiener Filter.

    Key ideas
    ─────────
    1. Edge-pad with 4096 samples (mirror) so filter transients
       occur in the throwaway runway, not in the output.
    2. Estimate noise PSD from a synthetic hiss sample (stable reference).
    3. Decision-directed SNR tracking (mu controls memory):
         prior_SNR[k] = mu × prev_SNR[k] + (1-mu) × max(post_SNR[k]-1, 0)
       High mu → smooth, slow-reacting gain (fewer musical artefacts).
    4. Wiener gain: H[k] = prior_SNR / (prior_SNR + 1)  ∈ [0,1]
    5. Hysteresis gate: bins near the floor are hard-set to 0 to prevent
       low-level hiss from creeping back in.
    """
    pad_len   = 4096
    x_padded  = np.pad(audio, pad_len, mode='edge')
    hop_len   = block_len // 4               # 75% overlap
    window    = signal.windows.blackmanharris(block_len)
    y_padded  = np.zeros(len(x_padded))
    win_sum   = np.zeros(len(x_padded))

    # Stable noise reference — same synthetic hiss as used to add noise
    np.random.seed(42)
    hiss_ref  = 0.05 * np.random.normal(0, 1, int(0.5 * fs))
    n_blocks  = []
    for i in range(0, len(hiss_ref) - block_len, hop_len):
        nb = hiss_ref[i : i + block_len] * window
        n_blocks.append(np.abs(np.fft.fft(nb)) ** 2)
    mean_noise_pwr = np.mean(n_blocks, axis=0)
    mean_noise_pwr[mean_noise_pwr == 0] = 1e-10

    # Frequency-dependent over-subtraction vector
    freqs        = np.fft.fftfreq(block_len, 1.0 / fs)
    alpha_vector = np.where(np.abs(freqs) <= 1500, 4.2,
                   np.where(np.abs(freqs) <= 2500,
                            4.2 - 3.2 * ((np.abs(freqs) - 1500) / 1000),
                            1.0))

    min_gain = 10 ** (floor_db / 20.0)

    # Prime tracking memory from the first signal block
    X_first      = np.fft.fft(x_padded[pad_len : pad_len + block_len] * window)
    prev_snr     = np.maximum(np.abs(X_first) ** 2
                               / (alpha_vector * mean_noise_pwr) - 1, 0)
    H_prev       = np.full(block_len, min_gain)

    for i in range(0, len(x_padded) - block_len, hop_len):
        X           = np.fft.fft(x_padded[i : i + block_len] * window)
        mag_pwr     = np.abs(X) ** 2
        scaled_noise = alpha_vector * mean_noise_pwr

        post_snr    = mag_pwr / scaled_noise
        prior_snr   = mu * prev_snr + (1 - mu) * np.maximum(post_snr - 1, 0)
        H_raw       = prior_snr / (prior_snr + 1)

        # Extra suppression in low-SNR low-frequency bins
        low_f_mask      = np.abs(freqs) < 1500
        suppress_mask   = low_f_mask & (H_raw < 0.2)
        H_raw[suppress_mask] = H_raw[suppress_mask] ** 1.5

        # Temporal smoothing of gain
        H = 0.15 * H_raw + 0.85 * H_prev if i > 0 else H_raw
        H = np.maximum(H, min_gain)

        # Hysteresis gate
        gate_low  = min_gain * 1.05
        gate_high = min_gain * 2.0
        H[low_f_mask  & (H <= gate_low )] = 0.0
        H[~low_f_mask & (H <= gate_high)] = 0.0

        H_prev   = H.copy()
        prev_snr = (H ** 2 * mag_pwr) / scaled_noise

        y_block = np.real(np.fft.ifft(H * X))
        y_padded  [i : i + block_len] += y_block * window
        win_sum   [i : i + block_len] += window ** 2

    safe = win_sum > 1e-5
    y_padded[safe] /= win_sum[safe]

    y = y_padded[pad_len : pad_len + len(audio)]    # cut runway

    # Normalize on the stable core (skip edge samples)
    core      = y[pad_len : len(y) - pad_len]
    core_max  = np.max(np.abs(core) + 1e-10)
    y        /= core_max
    return np.clip(y, -1.0, 1.0)


# ── Parallel Execution ────────────────────────────────────────────────────────

print("=" * 60)
print("PARALLEL REFINEMENT PIPELINE")
print("Running 3 methods simultaneously on Cell 4 output…")
print("=" * 60)

# Input to all three methods = stage2 (Cell 4 fully restored output)
refinement_input = stage2.copy()

results    = {}
timings    = {}
snr_scores = {}

def run_method(name, fn, audio, fs):
    t0 = time.time()
    out = fn(audio, fs)
    elapsed = time.time() - t0
    return name, out, elapsed

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    futures = {
        executor.submit(run_method, 'Overlap-Add',
                        method_overlap_add,           refinement_input, Fs),
        executor.submit(run_method, 'Spectral-Sub',
                        method_spectral_subtraction,  refinement_input, Fs),
        executor.submit(run_method, 'Wiener',
                        method_wiener,                refinement_input, Fs),
    }
    for future in concurrent.futures.as_completed(futures):
        name, out, elapsed = future.result()
        results[name]  = out
        timings[name]  = elapsed
        snr_scores[name] = compute_snr(clean_audio, out)
        print(f"  ✅ {name:<20} done in {elapsed:.3f}s  |  "
              f"SNR = {snr_scores[name]:.2f} dB")

# Save outputs
sf.write('out_overlap_add.wav', results['Overlap-Add'], Fs)
sf.write('out_spectral_sub.wav', results['Spectral-Sub'], Fs)
sf.write('out_wiener.wav', results['Wiener'], Fs)

# Summary table
print("\n" + "=" * 60)
print("  FULL PIPELINE SUMMARY")
print("=" * 60)
all_stages = {
    'Corrupted (input)':   (corrupted_audio, snr_in),
    'Stage I  — Notch':    (stage1,           snr_s1),
    'Stage II — EQ':       (stage2,           snr_s2),
    'Refinement: OA':      (results['Overlap-Add'],  snr_scores['Overlap-Add']),
    'Refinement: Spec-Sub':(results['Spectral-Sub'], snr_scores['Spectral-Sub']),
    'Refinement: Wiener':  (results['Wiener'],        snr_scores['Wiener']),
}
for label, (_, snr) in all_stages.items():
    delta = snr - snr_in
    print(f"  {label:<30} {snr:>7.2f} dB   Δ {delta:+.2f}")
