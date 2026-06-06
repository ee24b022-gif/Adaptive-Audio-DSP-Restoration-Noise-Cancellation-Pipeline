"""
Cell 6 — Comparison Plot
"""

# ═══════════════════════════════════════════════════════════════════
#  CELL 6 — Comparison Plot
# ═══════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(20, 24), constrained_layout=True)
fig.suptitle('Full Noise Cancellation Pipeline — Method Comparison',
             fontsize=15, fontweight='bold')

gs = GridSpec(4, 3, figure=fig,
              height_ratios=[1.4, 1, 1, 0.55])


# ── Row 1: PSD comparison ─────────────────────────────────────────────────────
ax_psd = fig.add_subplot(gs[0, :])

colors = {
    'Corrupted':   ('steelblue',  0.6, '-',  1.0),
    'EQ (Stage2)': ('orange',     0.8, '-',  1.5),
    'Overlap-Add': ('limegreen',  1.0, '--', 1.5),
    'Spec-Sub':    ('orchid',     1.0, '-',  1.5),
    'Wiener':      ('tomato',     1.0, ':',  2.0),
}

psd_signals = {
    'Corrupted':   corrupted_audio,
    'EQ (Stage2)': stage2,
    'Overlap-Add': results['Overlap-Add'],
    'Spec-Sub':    results['Spectral-Sub'],
    'Wiener':      results['Wiener'],
}

for label, audio_arr in psd_signals.items():
    c, a, ls, lw = colors[label]
    f_psd, psd_val = manual_welch(audio_arr, Fs, nperseg=8192)
    ax_psd.plot(f_psd,
                10 * np.log10(psd_val + 1e-30),
                color=c, alpha=a, ls=ls, lw=lw, label=label)

ax_psd.set_xlim(0, 6000)
ax_psd.set_ylim(-130, -40)
ax_psd.set_xlabel('Frequency (Hz)', fontsize=11)
ax_psd.set_ylabel('Power (dB)', fontsize=11)
ax_psd.set_title('PSD Comparison — All Methods', fontsize=11, fontweight='bold')
ax_psd.legend(loc='upper right', fontsize=9)
ax_psd.grid(True, alpha=0.3)


# ── Rows 2 & 3: Spectrograms ──────────────────────────────────────────────────
spec_signals = [
    (clean_audio,             '① Clean Reference',       None),
    (corrupted_audio,         '② Corrupted Input',       snr_in),
    (stage2,                  '③ Cell 4 — EQ Output',    snr_s2),
    (results['Overlap-Add'],  '④ Overlap-Add FFT Conv',  snr_scores['Overlap-Add']),
    (results['Spectral-Sub'], '⑤ Spectral Subtraction',  snr_scores['Spectral-Sub']),
    (results['Wiener'],       '⑥ Wiener Filter',         snr_scores['Wiener']),
]

spec_axes = [
    fig.add_subplot(gs[1, 0]),
    fig.add_subplot(gs[1, 1]),
    fig.add_subplot(gs[1, 2]),
    fig.add_subplot(gs[2, 0]),
    fig.add_subplot(gs[2, 1]),
    fig.add_subplot(gs[2, 2]),
]

for ax, (audio_arr, title, snr) in zip(spec_axes, spec_signals):
    f, t, S = signal.spectrogram(audio_arr, Fs, nperseg=1024)
    im = ax.pcolormesh(t, f,
                       10 * np.log10(S + 1e-12),
                       shading='gouraud',
                       vmin=-100, vmax=-20,
                       cmap='inferno')
    ttl = title if snr is None else f"{title}\nSNR = {snr:.2f} dB"
    ax.set_title(ttl, fontsize=8.5, fontweight='bold')
    ax.set_ylim(0, 5000)
    ax.set_ylabel('Freq (Hz)', fontsize=8)
    ax.set_xlabel('Time (s)',  fontsize=8)

fig.colorbar(im, ax=spec_axes,
             label='Power (dB/Hz)',
             shrink=0.6,
             location='right')


# ── Row 4: SNR & Timing Bar Charts ───────────────────────────────────────────
ax_snr  = fig.add_subplot(gs[3, :2])
ax_time = fig.add_subplot(gs[3, 2])

# SNR bars
snr_labels = ['Corrupted', 'Stage I\nNotch', 'Stage II\nEQ',
               'Overlap\nAdd', 'Spectral\nSub', 'Wiener']
snr_values = [snr_in, snr_s1, snr_s2,
              snr_scores['Overlap-Add'],
              snr_scores['Spectral-Sub'],
              snr_scores['Wiener']]
bar_colors = ['#e74c3c', '#e67e22', '#f1c40f',
              '#2ecc71', '#9b59b6', '#3498db']

bars = ax_snr.bar(snr_labels, snr_values, color=bar_colors,
                  edgecolor='white', linewidth=0.8, width=0.6)
for bar, val in zip(bars, snr_values):
    ax_snr.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f'{val:.1f} dB',
                ha='center', va='bottom',
                fontsize=8.5, fontweight='bold')

ax_snr.set_ylabel('SNR (dB)', fontsize=10)
ax_snr.set_title('SNR at Each Pipeline Stage', fontsize=10, fontweight='bold')
ax_snr.axhline(snr_in, color='red', ls='--', lw=1, alpha=0.5,
               label='Baseline (corrupted)')
ax_snr.legend(fontsize=8)
ax_snr.grid(True, axis='y', alpha=0.3)
ax_snr.set_ylim(min(snr_values) - 2, max(snr_values) + 3)

# Timing bars (refinement methods only)
time_labels = ['Overlap-Add', 'Spectral-Sub', 'Wiener']
time_values = [timings['Overlap-Add'],
               timings['Spectral-Sub'],
               timings['Wiener']]
t_colors    = ['#2ecc71', '#9b59b6', '#3498db']

t_bars = ax_time.barh(time_labels, time_values,
                      color=t_colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(t_bars, time_values):
    ax_time.text(val + 0.005,
                 bar.get_y() + bar.get_height() / 2,
                 f'{val:.3f}s',
                 va='center', fontsize=9, fontweight='bold')

ax_time.set_xlabel('Wall-clock Time (s)', fontsize=10)
ax_time.set_title('Execution Time\n(run in parallel)', fontsize=10, fontweight='bold')
ax_time.grid(True, axis='x', alpha=0.3)
ax_time.set_xlim(0, max(time_values) * 1.3)

plt.savefig('pipeline_comparison.png', dpi=200, bbox_inches='tight')
plt.show()
print("📊 Saved pipeline_comparison.png")
