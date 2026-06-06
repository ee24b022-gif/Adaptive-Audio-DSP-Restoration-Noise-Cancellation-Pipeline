# Adaptive Audio DSP Restoration & Noise Cancellation Pipeline

A high-performance, multi-stage digital signal processing (DSP) pipeline implemented in Python to restore corrupted audio signals. The system dynamically detects and suppresses localized powerline hum (and its harmonics) and broadband high-frequency hiss while preserving target signal transients and musical brilliance.

## 🌟 Key Features
- **Automated Two-Pass Hum Detection**: Identifies powerline hum frequencies (e.g., 50Hz, 60Hz, 200Hz) using Power Spectral Density (PSD) analysis and amplitude-aware harmonic consistency check rules.
- **Precision IIR Notch Filtering**: Applies zero-phase/narrow-band notch filtering to eliminate hum and harmonic tones without affecting neighboring frequencies.
- **Linear-Phase 3-Band FIR Equalizer**: Isolates bands with customized crossover cutoffs, ensuring constant group delay and preventing phase distortion in the reconstructed audio.
- **Advanced Spectral Refinement**: Incorporates Decision-Directed Wiener Filtering with dynamic noise PSD tracking, Overlap-Add (OLA) STFT convolution, and Spectral Subtraction.
- **Phase-Aligned BSS_EVAL Evaluation**: Measures performance using phase-aligned and RMS-matched SNR/SDR calculations to eliminate sub-sample timing lag and false penalties.

---

## 📈 Performance & Validation Results

The pipeline successfully restores corrupted audio signals, delivering a significant SNR improvement at each step:

| Signal State | Initial SNR | Restored SNR | Net Improvement |
| :--- | :---: | :---: | :---: |
| **Hum & Hiss Corrupted** | $5.16\text{ dB}$ | **$16.00\text{ dB}$** | **$+10.84\text{ dB}$** |

---

## 📁 Repository Structure
- `auto_filter.py`: The primary robust, end-to-end execution script containing the full 8-stage pipeline.
- `noise_cancellation.py`: Alternative / experimental baseline implementation of the noise cancellation modules.
- `cell*.py` / `notebook_fix.py`: Granular code modules for individual pipeline testing.
- `*.png`: Visual verification plots showing:
  - `hum_detection.png`: PSD analysis showing detected fundamental hum and harmonics.
  - `notch_filter_response.png`: Razor-sharp notch frequency responses.
  - `group_delay_proof.png`: Group delay proof validating linear-phase reconstruction.
- `*.wav`: Sample audio files (Clean reference, Corrupted input, Filtered output, and Fully Restored output).

---

## 🚀 How to Run

### 1. Prerequisites
Ensure you have the required dependencies installed:
```bash
pip install numpy scipy soundfile matplotlib
```

### 2. Execute the Pipeline
Run the main script to process the audio, generate restoration plots, and output WAV files:
```bash
python auto_filter.py
```
This will generate:
- Restored audio outputs (`filtered_signal.wav`, `fully_restored_signal.wav`)
- Visualization plots (`hum_detection.png`, `notch_filter_response.png`, `group_delay_proof.png`)
