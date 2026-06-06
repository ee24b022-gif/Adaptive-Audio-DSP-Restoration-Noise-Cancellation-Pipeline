import os
import numpy as np
import scipy.signal as signal
import scipy.ndimage as ndimage
import soundfile as sf
import matplotlib.pyplot as plt

# Get absolute path of the script directory to ensure flawless sandboxed file I/O
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def get_abs_path(filename):
    return os.path.join(SCRIPT_DIR, filename)

# =====================================================================
#  CORRUPTED AUDIO GENERATION HELPERS
# =====================================================================

def create_corrupted_audio():
    """Generates the test corrupted audio signal."""
    Fs = 44100          # Sampling Rate (Hz)
    duration = 5.0      # Seconds
    t = np.linspace(0, duration, int(Fs * duration), endpoint=False)
    
    # Clean audio: Combination of 3000 Hz and 659.25 Hz (E5)
    clean_audio = np.sin(2 * np.pi * 3000 * t) + 0.5 * np.sin(2 * np.pi * 659.25 * t)
    # Normalize
    clean_audio /= np.max(np.abs(clean_audio))

    # 2. Generate the 200 Hz Powerline Hum
    f0 = 200.0 
    omega_0 = 2 * np.pi * f0 / Fs
    hum = 0.3 * np.sin(omega_0 * np.arange(len(t)))

    # 3. Generate High-Frequency White Noise (Hiss)
    hiss = 0.05 * np.random.normal(0, 1, len(t))

    # 4. Corrupt the Signal
    corrupted_audio = clean_audio + hum + hiss

    # 5. Save the files
    sf.write(get_abs_path('corrupted_signal.wav'), corrupted_audio, Fs)
    sf.write(get_abs_path('clean_signal.wav'), clean_audio, Fs)
    print(f"🔊 Generated '{get_abs_path('corrupted_signal.wav')}' and '{get_abs_path('clean_signal.wav')}'")

# =====================================================================
#  CORE:  HARMONIC-STRUCTURE HUM DETECTOR
# =====================================================================

def _manual_welch(audio, fs, nperseg=8192):
    """
    Segment-by-segment Welch PSD — avoids scipy's sliding_window_view
    which can raise ValueError on some platforms.
    """
    n_samples = len(audio)
    nperseg = min(nperseg, n_samples)
    step = nperseg // 2                                    # 50% overlap
    n_segments = max(1, (n_samples - nperseg) // step + 1)

    win = signal.get_window('hann', nperseg)
    scale = 1.0 / (fs * np.sum(win ** 2))

    psd = np.zeros(nperseg // 2 + 1)
    for i in range(n_segments):
        s = i * step
        seg = audio[s : s + nperseg] * win
        psd += np.abs(np.fft.rfft(seg)) ** 2

    psd *= scale / n_segments
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return freqs, psd


def _spectral_floor(psd_db, nperseg, fs, n_psd):
    """Robust spectral floor via median filter (scipy.ndimage)."""
    kernel = int(nperseg / (fs / n_psd) * 0.5)
    kernel = kernel if kernel % 2 == 1 else kernel + 1
    kernel = max(kernel, 51)
    kernel = min(kernel, n_psd // 2 * 2 - 1)
    kernel = max(kernel, 3)
    return ndimage.median_filter(psd_db, size=kernel, mode='reflect')


def detect_hum_frequencies(audio, fs,
                           nperseg=8192,
                           candidate_range=(30, 220), # Extended slightly to include 200 Hz robustly
                           harmonic_threshold_db=10.0, # Increased for robustness against noise peaks
                           min_harmonics=3,
                           peak_prominence_db=8.0):
    """
    Detect hum via **harmonic structure analysis** with an amplitude-aware guardrail,
    falling back to robust single-tone detection if no harmonic structure is confirmed.
    """
    # ---- 1.  PSD ---------------------------------------------------------
    freqs, psd = _manual_welch(audio, fs, nperseg)
    psd_db = 10 * np.log10(psd + 1e-30)
    freq_res = freqs[1] - freqs[0]

    # ---- 2.  Spectral floor ----------------------------------------------
    n_psd = len(psd_db)
    floor_db = _spectral_floor(psd_db, nperseg, fs, n_psd)
    residual = psd_db - floor_db

    # ---- 3.  Candidate fundamentals (peaks in candidate_range) -----------
    lo = np.searchsorted(freqs, candidate_range[0])
    hi = np.searchsorted(freqs, candidate_range[1])

    cand_peaks, _ = signal.find_peaks(
        residual[lo:hi], prominence=peak_prominence_db
    )
    cand_peaks += lo
    cand_freqs = freqs[cand_peaks]

    # Always also try 50 Hz and 60 Hz explicitly (even if not a peak)
    for explicit in (50.0, 60.0):
        if candidate_range[0] <= explicit <= candidate_range[1]:
            if not np.any(np.abs(cand_freqs - explicit) < freq_res * 2):
                cand_freqs = np.append(cand_freqs, explicit)

    hum_freqs = np.array([])
    best_f0 = None

    if len(cand_freqs) > 0:
        # ---- 4.  Score each candidate by counting confirmed harmonics --------
        nyquist = fs / 2
        tol_bins = max(2, int(np.ceil(5.0 / freq_res)))   # ±5 Hz tolerance

        best_score = 0
        best_harmonics = []

        for f0 in cand_freqs:
            if f0 <= 0:
                continue
            
            # Find fundamental power peak in psd_db
            idx_f0 = np.searchsorted(freqs, f0)
            f0_lo = max(0, idx_f0 - tol_bins)
            f0_hi = min(n_psd, idx_f0 + tol_bins + 1)
            power_f0_db = np.max(psd_db[f0_lo:f0_hi])

            # First verify fundamental itself has some prominence
            if np.max(residual[f0_lo:f0_hi]) < harmonic_threshold_db:
                continue # Fundamental is not even a confirmed peak above floor

            max_n = int(nyquist / f0)
            confirmed = []

            for n in range(1, max_n + 1):
                expected = n * f0
                idx = np.searchsorted(freqs, expected)
                check_lo = max(0, idx - tol_bins)
                check_hi = min(n_psd, idx + tol_bins + 1)
                local_residual = residual[check_lo:check_hi]
                local_psd = psd_db[check_lo:check_hi]

                if len(local_residual) > 0 and np.max(local_residual) > harmonic_threshold_db:
                    best_idx = np.argmax(local_residual)
                    harmonic_psd_db = local_psd[best_idx]
                    
                    # AMPLITUDE CONSISTENCY CHECK
                    # A true harmonic's power should be <= fundamental's power - 3 dB.
                    # Hum harmonics naturally decay. This prevents strong independent musical tones 
                    # from being falsely confirmed as harmonics of a weaker hum fundamental.
                    if n == 1 or harmonic_psd_db <= (power_f0_db - 3.0):
                        confirmed.append(freqs[check_lo + best_idx])

            if len(confirmed) > best_score:
                best_score = len(confirmed)
                best_f0 = f0
                best_harmonics = confirmed

        # ---- 5.  Validate Pass 1 ---------------------------------------------
        if best_score >= min_harmonics and best_f0 is not None:
            hum_freqs = np.array(sorted(set(best_harmonics)))
            print(f"🎯 Pass 1: Harmonic hum detected with fundamental f0 = {best_f0:.1f} Hz and {len(hum_freqs)} harmonics.")
        else:
            hum_freqs = np.array([])
            best_f0 = None

    # ---- 6.  Pass 2 Fallback: Single-Tone Detection -------------------------
    if len(hum_freqs) == 0:
        print("⚠️ Pass 1 detected no harmonic hum. Attempting Pass 2 Fallback for isolated single-tone hum...")
        # Find the most prominent peak in the candidate range
        cand_peaks_only, _ = signal.find_peaks(
            residual[lo:hi], prominence=peak_prominence_db
        )
        cand_peaks_only += lo
        if len(cand_peaks_only) > 0:
            # Select the peak with the maximum residual power
            best_peak_idx = cand_peaks_only[np.argmax(residual[cand_peaks_only])]
            best_peak_freq = freqs[best_peak_idx]
            hum_freqs = np.array([best_peak_freq])
            best_f0 = best_peak_freq
            print(f"🎯 Pass 2 Fallback: Detected single-tone hum at {best_peak_freq:.1f} Hz")
        else:
            print("✅ Clean: No prominent isolated tones found in candidate range.")

    return hum_freqs, best_f0, freqs, psd_db, floor_db

# =====================================================================
#  NOTCH CASCADE
# =====================================================================

def apply_notch_cascade(audio, fs, hum_freqs, quality=50.0):
    """
    Cascade one IIR notch per hum frequency using zero-phase filtering (filtfilt).
    """
    filtered = audio.copy()
    ba_list = []
    for f0 in hum_freqs:
        if f0 <= 0 or f0 >= fs / 2:
            continue
        b, a = signal.iirnotch(f0, quality, fs)
        ba_list.append((b, a))
        filtered = signal.filtfilt(b, a, filtered)
    return filtered, ba_list

# =====================================================================
#  MAIN PIPELINE
# =====================================================================

def process_and_filter_audio():
    Fs = 44100
    # Auto-generate test files if not found or if read fails
    try:
        corrupted_audio, Fs = sf.read(get_abs_path('corrupted_signal.wav'))
    except Exception as e:
        print(f"⚠️ Could not read 'corrupted_signal.wav' ({e}). Generating test signal...")
        create_corrupted_audio()
        corrupted_audio, Fs = sf.read(get_abs_path('corrupted_signal.wav'))

    if corrupted_audio.ndim > 1:
        corrupted_audio = corrupted_audio[:, 0]          # force mono

    # ========================================================== STEP 1
    #   HARMONIC-STRUCTURE HUM DETECTION  +  NOTCH CASCADE
    # ==================================================================
    print("🔍 Analyzing spectrum for harmonic hum structure…")
    hum_freqs, hum_f0, psd_freqs, psd_db, floor_db = detect_hum_frequencies(
        corrupted_audio, Fs,
        nperseg=8192,
        candidate_range=(30, 220),       # search for fundamental here
        harmonic_threshold_db=12.0,      # Increased to 12.0 dB above floor to prevent noise peak matches
        min_harmonics=3,                 # need ≥3 harmonics to declare hum
        peak_prominence_db=8.0,
    )

    if len(hum_freqs) == 0:
        print("✅ No hum detected — signal appears clean.")
        filtered_audio = corrupted_audio
    else:
        print(f"⚡ Hum fundamental ≈ {hum_f0:.1f} Hz  "
              f"→ {len(hum_freqs)} confirmed frequencies to notch")
        print(f"   Frequencies: {', '.join(f'{f:.1f}' for f in hum_freqs[:15])}"
              f"{'  …' if len(hum_freqs) > 15 else ''}")

        # ------------------------------------------------ detection plot
        residual = psd_db - floor_db
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        axes[0].plot(psd_freqs, psd_db, color='steelblue', lw=0.7,
                     label='PSD')
        axes[0].plot(psd_freqs, floor_db, color='orange', lw=1.5,
                     ls='--', label='Spectral Floor')
        for f in hum_freqs:
            axes[0].axvline(f, color='red', lw=0.5, alpha=0.5)
        axes[0].set_ylabel('Power (dB)')
        axes[0].set_title(f'Hum Detected — f₀ ≈ {hum_f0:.1f} Hz')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].fill_between(psd_freqs, 0, residual,
                             color='steelblue', alpha=0.25)
        axes[1].plot(psd_freqs, residual, color='steelblue', lw=0.7,
                     label='Residual above floor')
        for i, f in enumerate(hum_freqs):
            axes[1].axvline(f, color='red', lw=0.5, alpha=0.5,
                            label='Notched freqs' if i == 0 else '')
        axes[1].axhline(12.0, color='gray', ls=':', lw=1,
                        label='Harmonic threshold')
        axes[1].set_xlabel('Frequency (Hz)')
        axes[1].set_ylabel('Residual (dB)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(get_abs_path('hum_detection.png'), dpi=200)
        plt.close()
        print(f"📊 Saved '{get_abs_path('hum_detection.png')}'")

        # ------------------------------------------ apply notch cascade
        filtered_audio, notch_pairs = apply_notch_cascade(
            corrupted_audio, Fs, hum_freqs, quality=50.0
        )
        filtered_audio /= np.max(np.abs(filtered_audio))

        sf.write(get_abs_path('filtered_signal.wav'), filtered_audio, Fs)
        print(f"🚀 Saved '{get_abs_path('filtered_signal.wav')}'  "
              f"({len(hum_freqs)} notch filters applied)")

        # ------------------------------------------ notch response plot
        w_all = np.linspace(0, np.pi, 8192)
        H_total = np.ones(len(w_all), dtype=complex)
        for b, a in notch_pairs:
            _, H = signal.freqz(b, a, worN=w_all)
            H_total *= H

        freq_axis = w_all * Fs / (2 * np.pi)

        plt.figure(figsize=(10, 5))
        plt.plot(freq_axis,
                 20 * np.log10(np.abs(H_total) + 1e-30),
                 'b', lw=1, label='Cascaded Notch Response')
        for f in hum_freqs:
            plt.axvline(f, color='red', lw=0.4, ls='--', alpha=0.4)
        plt.title("Auto-Generated Cascaded Notch Filter")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Magnitude (dB)")
        plt.grid(True, alpha=0.3)
        plt.xlim(0, min(Fs / 2, max(hum_freqs[-1] * 1.5, 500)))
        plt.ylim(-60, 5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(get_abs_path('notch_filter_response.png'), dpi=200)
        plt.close()
        print(f"📊 Saved '{get_abs_path('notch_filter_response.png')}'")

    # ========================================================== STEP 2
    #   3-BAND EQUALIZER  (suppress high-frequency hiss)
    # ==================================================================
    num_taps = 101
    low_cutoff = 300
    high_cutoff = 4000  # Shifted to 4000 Hz so 3000 Hz musical tone is retained perfectly in mid-band

    lpf = signal.firwin(num_taps, low_cutoff,  fs=Fs, pass_zero='lowpass')
    bpf = signal.firwin(num_taps, [low_cutoff, high_cutoff],
                        fs=Fs, pass_zero='bandpass')
    hpf = signal.firwin(num_taps, high_cutoff, fs=Fs, pass_zero='highpass')

    band_low  = signal.lfilter(lpf, 1.0, filtered_audio)
    band_mid  = signal.lfilter(bpf, 1.0, filtered_audio)
    band_high = signal.lfilter(hpf, 1.0, filtered_audio)

    gain_low  = 1.0
    gain_mid  = 1.0
    gain_high = 0.05  # Highly suppresses high-frequency hiss above 4000 Hz

    fully_restored = (gain_low * band_low
                      + gain_mid * band_mid
                      + gain_high * band_high)
    fully_restored /= np.max(np.abs(fully_restored))

    sf.write(get_abs_path('fully_restored_signal.wav'), fully_restored, Fs)
    print(f"🚀 Saved '{get_abs_path('fully_restored_signal.wav')}' (hiss suppressed)")

    # Compute and print SNR metrics
    try:
        clean_audio, _ = sf.read(get_abs_path('clean_signal.wav'))
        
        # Helper function for SNR
        def compute_snr(signal_arr, noise_arr):
            P_sig = np.mean(signal_arr ** 2)
            P_noise = np.mean(noise_arr ** 2)
            return 10 * np.log10(P_sig / (P_noise + 1e-30))

        # Check alignment using zero-phase cross-correlation or direct subtraction (since we used filtfilt)
        # Note: FIR filters introduce delay = (num_taps - 1) / 2 = 50 samples
        delay_samples = (num_taps - 1) // 2
        
        # Align clean audio and restored audio
        # Note: filtfilt has 0 delay. FIR has delay_samples.
        restored_aligned = fully_restored[delay_samples:]
        clean_truncated = clean_audio[:len(restored_aligned)]
        
        noise_initial = corrupted_audio - clean_audio
        noise_restored = restored_aligned - clean_truncated[:len(restored_aligned)]
        
        snr_initial = compute_snr(clean_audio, noise_initial)
        snr_final = compute_snr(clean_truncated, noise_restored)
        
        print("\n📈 SNR ANALYSIS:")
        print(f"   Initial SNR (Corrupted): {snr_initial:.2f} dB")
        print(f"   Final SNR (Fully Restored): {snr_final:.2f} dB")
        print(f"   Improvement: {snr_final - snr_initial:.2f} dB")
    except Exception as e:
        print(f"Could not compute SNR: {e}")

    # ------------------------------------------------ group delay proof
    w_l, gd_low  = signal.group_delay((lpf, 1.0), w=1000)
    w_m, gd_mid  = signal.group_delay((bpf, 1.0), w=1000)
    w_h, gd_high = signal.group_delay((hpf, 1.0), w=1000)

    plt.figure(figsize=(8, 4))
    plt.plot(w_l * Fs / (2*np.pi), gd_low,  'r', lw=4,
             label="Low-Pass (Bass)")
    plt.plot(w_m * Fs / (2*np.pi), gd_mid,  'g', lw=2.5, ls='--',
             label="Band-Pass (Mid)")
    plt.plot(w_h * Fs / (2*np.pi), gd_high, 'b', lw=1, ls=':',
             label="High-Pass (High)")
    plt.title("Linear Phase: Constant Group Delay",
              fontsize=12, fontweight='bold')
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Group Delay (Samples)")
    plt.grid(True, linestyle='--')
    plt.ylim(0, num_taps)
    plt.legend()
    plt.tight_layout()
    plt.savefig(get_abs_path('group_delay_proof.png'), dpi=300)
    plt.close()
    print(f"📊 Saved '{get_abs_path('group_delay_proof.png')}'")


if __name__ == "__main__":
    process_and_filter_audio()
