
# ============================================================
# CELL 1 — Signal Generator (run this first)
# ============================================================
import numpy as np
import scipy.signal as signal
import soundfile as sf
import matplotlib.pyplot as plt

def create_corrupted_audio():
    Fs = 44100
    duration = 5.0
    t = np.linspace(0, duration, int(Fs * duration), endpoint=False)

    # Clean signal: 3000 Hz (primary) + 659.25 Hz (E5 overtone)
    clean_audio = (np.sin(2 * np.pi * 3000 * t)
                   + 0.5 * np.sin(2 * np.pi * 659.25 * t))
    clean_audio /= np.max(np.abs(clean_audio))

    # Hum: pure 200 Hz sinusoid  ← THIS is your actual hum frequency
    hum = 0.3 * np.sin(2 * np.pi * 200.0 * t)

    # Hiss: broadband white noise
    hiss = 0.05 * np.random.normal(0, 1, len(t))

    corrupted = clean_audio + hum + hiss

    sf.write('clean_signal.wav',     clean_audio, Fs)
    sf.write('corrupted_signal.wav', corrupted,   Fs)
    print("✅ Saved clean_signal.wav and corrupted_signal.wav")
    return clean_audio, corrupted, Fs

clean_audio, corrupted_audio, Fs = create_corrupted_audio()
