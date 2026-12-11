"""
vibe_features.py -- Python port of ai_extract_features() in vibe_ai.h.

MUST stay identical to the C code that runs on the board:
  FS = 1000 Hz, WIN = 1024 samples.
  Per axis: remove mean; rms; kurtosis (m4/m2^2 - 3); crest = peak/rms;
  FFT (Hann window, symmetric: /(WIN-1)); band energies / total energy:
    e1x [0.7-1.3 f_r), e2x [1.7-2.3 f_r), e3x [2.7-3.3 f_r), ehigh [150-500 Hz)
  Feature order: X(rms,kurt,crest,e1,e2,e3,ehigh), then Y, then Z  -> 21 features
"""
import numpy as np

FS = 1000
WIN = 1024
HALF = WIN // 2
AXIS_FEATS = ["rms", "kurt", "crest", "e1x", "e2x", "e3x", "ehigh"]
FEATURE_NAMES = [f"{a}_{f}" for a in "xyz" for f in AXIS_FEATS]

_HANN = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN) / (WIN - 1))).astype(np.float32)
_FREQS = (np.arange(HALF + 1) * (FS / WIN)).astype(np.float32)


def axis_features(sig, f_r):
    sig = np.asarray(sig, dtype=np.float64)
    assert sig.shape == (WIN,), f"window must be {WIN} samples"
    d = sig - sig.mean()
    m2 = np.mean(d * d)
    m4 = np.mean(d ** 4)
    peak = np.max(np.abs(d))
    rms = np.sqrt(m2)
    kurt = m4 / (m2 * m2) - 3.0 if m2 > 0 else 0.0
    crest = peak / rms if rms > 0 else 0.0

    spec = np.fft.rfft(d.astype(np.float32) * _HANN)
    p = spec.real.astype(np.float64) ** 2 + spec.imag.astype(np.float64) ** 2
    total = p.sum() + 1e-12
    f = _FREQS
    fr = np.float32(f_r)

    def band(lo, hi):
        return p[(f >= lo) & (f < hi)].sum() / total

    return [rms, kurt, crest,
            band(np.float32(0.7) * fr, np.float32(1.3) * fr),
            band(np.float32(1.7) * fr, np.float32(2.3) * fr),
            band(np.float32(2.7) * fr, np.float32(3.3) * fr),
            band(150.0, 500.0)]


def extract_features(x, y, z, rpm):
    """x, y, z: windows of WIN samples in g. rpm: shaft speed. -> 21 floats."""
    f_r = np.float32(rpm) / np.float32(60.0)
    return np.array(axis_features(x, f_r) + axis_features(y, f_r) + axis_features(z, f_r),
                    dtype=np.float32)
