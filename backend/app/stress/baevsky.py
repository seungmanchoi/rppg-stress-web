from __future__ import annotations

import numpy as np

from app.stress.types import BaevskyMetric

_BIN_SIZE_MS = 50


def compute_baevsky(rr_ms: np.ndarray) -> BaevskyMetric:
    if rr_ms is None or len(rr_ms) < 20:
        return BaevskyMetric()

    rr = np.asarray(rr_ms, dtype=float)
    rng_ms = float(rr.max() - rr.min())
    if rng_ms < 1.0:
        return BaevskyMetric()

    edges = np.arange(rr.min(), rr.max() + _BIN_SIZE_MS, _BIN_SIZE_MS)
    if edges.size < 2:
        return BaevskyMetric()

    hist, _ = np.histogram(rr, bins=edges)
    mo_idx = int(np.argmax(hist))
    Mo = float((edges[mo_idx] + edges[mo_idx + 1]) / 2.0 / 1000.0)
    AMo = float(hist[mo_idx] / len(rr) * 100.0)
    MxDMn = rng_ms / 1000.0

    if Mo <= 0 or MxDMn <= 0:
        return BaevskyMetric()

    SI = float(AMo / (2.0 * Mo * MxDMn))

    if SI < 50:
        category = "very_calm"
    elif SI < 150:
        category = "normal"
    elif SI < 500:
        category = "moderate"
    elif SI < 900:
        category = "high"
    else:
        category = "very_high"

    return BaevskyMetric(value=SI, Mo=Mo, AMo=AMo, MxDMn=MxDMn, category=category)
