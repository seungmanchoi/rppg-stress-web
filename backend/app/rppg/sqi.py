from __future__ import annotations

import numpy as np


def compute_sqi(bvp: np.ndarray, sr: int = 30, window_s: float = 10.0) -> float:
    """Wraps open-rppg SQI; falls back to autocorrelation peak in [0.5, 3] Hz."""
    if bvp.size < int(sr * 2):
        return 0.0
    try:
        import rppg
        return float(rppg.SQI(bvp, sr=sr, window_size=min(window_s, bvp.size / sr)))
    except Exception:
        x = bvp - np.mean(bvp)
        if np.std(x) < 1e-6:
            return 0.0
        x = x / np.std(x)
        ac = np.correlate(x, x, mode="full")[x.size - 1:]
        ac = ac / ac[0]
        lo, hi = max(1, int(sr / 3.0)), min(ac.size - 1, int(sr / 0.5))
        return float(np.clip(ac[lo:hi].max(), 0.0, 1.0))
