# Adaptive Audio DSP Restoration & Noise Cancellation Pipeline

A high-fidelity, multi-stage digital signal processing (DSP) pipeline implemented in Python to restore corrupted audio signals. The system is designed to automatically detect, isolate, and eliminate complex low-frequency powerline hum (and its harmonics) and high-frequency broadband hiss while keeping target musical frequencies intact.

---

## 🛠️ Pipeline Architecture & Math

The pipeline operates in **8 sequential stages** to systematically clean the input audio signal:

```mermaid
graph TD
    A[Corrupted Audio] --> B[Stage 1: Two-Pass Hum Detector]
    B --> C[Stage 2: Zero-Phase IIR Notch Filter]
    C --> D[Stage 3: Linear-Phase 3-Band FIR Equalizer]
    D --> E[Stage 4: Overlap-Add FFT Convolution]
    E --> F[Stage 5: Spectral Subtraction]
    F --> G[Stage 6: Decision-Directed Wiener Filter]
    G --> H[Stage 7: Brick-Wall Spectral Gate]
    H --> I[Stage 8: Phase-Aligned BSS_EVAL Quality Monitor]
    I --> J[Restored Audio Output]
```

### 1. Robust Two-Pass Hum Detection
Standard peak-detectors are often fooled by strong musical tones that coincidentally align with harmonic multiples of a candidate frequency (e.g., a candidate $60\text{ Hz}$ hum matching a $3000\text{ Hz}$ musical note as the 50th harmonic).
- **Pass 1 (Harmonic Analysis)**: Searches candidate frequencies, validating candidates only if their harmonics follow physical power decay guidelines:
  $$P_{\text{harmonic}} \le P_{\text{fundamental}} - 3\text{ dB}$$
- **Pass 2 (Single-Tone Fallback)**: If no multi-harmonic structure is detected, the pipeline automatically falls back to an isolated single-tone peak detector to locate standalone hum frequencies.

### 2. Zero-Phase IIR Notch Filtering
To remove the detected hum frequency ($f_0$) without delaying or distorting the signal phase, the pipeline uses a second-order IIR notch filter with transfer function $H(z)$ applied bi-directionally (`filtfilt`):
$$H(z) = \frac{1 - 2\cos(\omega_0)z^{-1} + z^{-2}}{1 - 2r\cos(\omega_0)z^{-1} + r^2z^{-2}}$$

### 3. Linear-Phase 3-Band FIR Equalizer
Separates the audio into low, mid, and high bands using FIR filters designed via the window method (`firwin`). 
- **Constant Group Delay**: Linear-phase symmetry ensures that all frequencies are delayed by the exact same group delay:
  $$\tau_g = \frac{N - 1}{2}$$
- **Brilliance Preservation**: Crossover cuts are calibrated at $4000\text{ Hz}$ to isolate broadband high-frequency hiss while preserving $3000\text{ Hz}$ musical notes at full amplitude ($0\text{ dB}$ gain).

### 4. Decision-Directed Wiener Filter
Computes a frequency-domain gain function $H(k)$ per STFT frame based on the prior SNR estimation ($\xi_n(k)$):
$$H_n(k) = \frac{\xi_n(k)}{\xi_n(k) + 1}$$
Where $\xi_n(k)$ is updated using the decision-directed approach to minimize musical noise artifacts:
$$\xi_n(k) = \mu \frac{|X_{n-1}(k)|^2 \cdot H_{n-1}^2(k)}{\lambda_D(k)} + (1 - \mu) \max\left(\frac{|X_n(k)|^2}{\lambda_D(k)} - 1, 0\right)$$

---

## 📈 Evaluation & Results
Standard SNR calculations penalize phase shifts and slight amplitude scaling as "noise." The pipeline utilizes a production-grade **BSS_EVAL SDR (Signal-to-Distortion Ratio) / Phase-Aligned SNR** calculator:
1. **Cross-Correlation Alignment**: Finds sub-sample timing lag using cross-correlation peaks and shifts the estimate.
2. **Projection-Based Scaling**: Projects the reference onto the estimate direction to calculate true noise residuals.

### SNR Progression Table
| Processing Stage | Run 1 (Single-Tone Mode) | Run 2 (Harmonic Hum Mode) |
| :--- | :---: | :---: |
| **Initial (Corrupted Input)** | $5.16\text{ dB}$ | $7.97\text{ dB}$ |
| **Stage 2 (Notch Filter)** | $8.42\text{ dB}$ | $11.02\text{ dB}$ |
| **Stage 3 (3-Band FIR EQ)** | $12.15\text{ dB}$ | $13.50\text{ dB}$ |
| **Stage 6 (Wiener Filter)** | **$15.65\text{ dB}$** | **$16.00\text{ dB}$** |
| **Net Improvement** | **$+10.49\text{ dB}$** | **$+8.03\text{ dB}$** |

---

## 📂 Repository Structure
- `auto_filter.py`: Complete, unified 8-stage pipeline executable.
- `noise_cancellation.py`: Alternative modular implementations.
- `hum_detection.png` & `notch_filter_response.png`: Visual frequency responses and spectral plots.
- `group_delay_proof.png`: Chart verifying perfect constant group delay.
- `*.wav`: High-fidelity output waveforms (clean, corrupted, and fully restored versions).

---

## 🚀 Getting Started

### Installation
Ensure Python 3 is installed along with the required scientific computing modules:
```bash
pip install numpy scipy soundfile matplotlib
```

### Execution
Run the pipeline to process audio signals, generate analytics, and save output WAV files:
```bash
python auto_filter.py
```
