from __future__ import annotations

import numpy as np

from app.stress.types import LfhfMetric


def compute_lfhf(bvp: np.ndarray, sr: int = 30) -> LfhfMetric:
    try:
        import rppg
    except Exception:
        return LfhfMetric()

    try:
        prv = rppg.get_prv(bvp, sr=sr)
        ratio = float(prv["LF/HF"])
        lf = float(prv["LF"])
        hf = float(prv["HF"])
        vlf = float(prv["VLF"])
    except Exception:
        return LfhfMetric()

    if not np.isfinite(ratio) or ratio <= 0:
        return LfhfMetric()

    if ratio < 0.5:
        category = "parasympathetic"
    elif ratio < 2.0:
        category = "balanced"
    elif ratio < 5.0:
        category = "sympathetic"
    else:
        category = "highly_stressed"

    return LfhfMetric(value=ratio, lf=lf, hf=hf, vlf=vlf, category=category)
