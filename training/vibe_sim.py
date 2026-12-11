"""
vibe_sim.py -- synthetic vibration generator.

Port of genSample() in T114_vibe_bridge/adxl_live_simulator.html (the
simulator that feeds "Node M1" over USB). Same physics: simulated at 2000 Hz
and decimated by 2 (every 2nd sample, like the HTML does) -> 1000 Hz for the
board. On top of that we randomise rpm, severity, noise, phases and a small
gain per axis so the forest does not memorise one exact signal.

Signatures (classic ISO / vibration-analysis rules of thumb):
  imbalance     -> strong 1x f_r, radial (x, y in quadrature)
  misalignment  -> 1x + dominant 2x, also axial (z)
  looseness     -> many harmonics 1x..5x + 0.5x sub-harmonic
  bearing_fault -> impacts at BPFO, each one rings a ~700 Hz resonance
                   (aliases to ~300 Hz after decimation -> ehigh band)
  healthy       -> only a small residual 1x + noise
"""
import numpy as np
from vibe_features import WIN

SIM_FS = 2000
DECIM = 2
BPFO_RATIO = (8 / 2) * (1 - (7 / 34))   # 8 balls, d/D = 7/34 (as in the HTML)
CLASSES = ["bearing_fault", "healthy", "imbalance", "looseness", "misalignment"]


def simulate_window(fault, rpm, severity, rng, noise=0.0012, n_out=WIN):
    n = n_out * DECIM
    t = np.arange(n) / SIM_FS
    f_r = rpm / 60.0
    phase = 2 * np.pi * f_r * t + rng.uniform(0, 2 * np.pi)
    s = severity

    x = 0.004 * np.sin(phase)
    y = 0.004 * np.cos(phase)
    z = np.zeros(n)

    if fault == "imbalance":
        a = 0.12 * s
        x += a * np.sin(phase); y += a * np.cos(phase); z += 0.03 * a * np.sin(phase)
    elif fault == "misalignment":
        a1, a2, az = 0.03 * s, 0.09 * s, 0.06 * s
        x += a1 * np.sin(phase) + a2 * np.sin(2 * phase)
        y += a1 * np.cos(phase) + a2 * np.cos(2 * phase)
        z += az * np.sin(phase) + 0.7 * az * np.sin(2 * phase)
    elif fault == "looseness":
        base = 0.06 * s
        phi = rng.uniform(0, 2 * np.pi, 6)
        xx = sum((base / k) * np.sin(k * phase + phi[k]) for k in range(1, 6))
        xx = xx + 0.5 * base * np.sin(0.5 * phase + phi[0])
        x += xx; y += 0.35 * xx; z += 0.12 * xx
    elif fault == "bearing_fault":
        f_def = BPFO_RATIO * f_r
        f_res, decay = 0.35 * SIM_FS, 800.0
        acc = np.zeros(n)
        ti = rng.uniform(-0.03, 0)               # start mid-sequence
        while ti < t[-1]:
            amp = 0.18 * s * (1 + rng.normal() * 0.15)
            dt = t - ti
            m = (dt >= 0) & (dt <= 0.03)
            acc[m] += amp * np.exp(-decay * dt[m]) * np.sin(2 * np.pi * f_res * dt[m])
            ti += (1 / f_def) * (1 + rng.normal() * 0.01)
        x += acc; y += 0.8 * acc; z += 0.3 * acc
    elif fault != "healthy":
        raise ValueError(fault)

    x += rng.normal(0, noise, n); y += rng.normal(0, noise, n); z += rng.normal(0, noise, n)
    z += 1.0                                     # gravity (removed by the mean anyway)
    gains = rng.uniform(0.85, 1.15, 3)           # mounting / sensor variability
    return (x[::DECIM] * gains[0], y[::DECIM] * gains[1], z[::DECIM] * gains[2])


def random_window(fault, rng, rpm_range=(600, 3600), sev_range=(0.25, 1.0)):
    rpm = rng.uniform(*rpm_range)
    sev = 0.0 if fault == "healthy" else rng.uniform(*sev_range)
    noise = rng.uniform(0.0008, 0.003)
    return simulate_window(fault, rpm, sev, rng, noise), rpm
