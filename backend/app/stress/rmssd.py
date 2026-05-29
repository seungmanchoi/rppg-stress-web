from __future__ import annotations

import math

import numpy as np

from app.stress.types import RmssdMetric


def compute_rmssd(rr_ms: np.ndarray) -> RmssdMetric:
    if rr_ms is None or len(rr_ms) < 5:
        return RmssdMetric()

    diffs = np.diff(rr_ms)
    rmssd = float(np.sqrt(np.mean(diffs**2)))

    # Higher RMSSD (better HRV) = lower stress score
    score = float(np.clip(100.0 - rmssd * 4.5, 0.0, 100.0))

    if score < 30:
        category = "calm"
    elif score < 50:
        category = "normal"
    elif score < 70:
        category = "moderate"
    else:
        category = "high"

    return RmssdMetric(value=rmssd, score=score, category=category)
