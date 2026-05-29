from __future__ import annotations

import logging

import numpy as np
import scipy.signal

from app.stress.baevsky import compute_baevsky
from app.stress.lfhf import compute_lfhf
from app.stress.reliability import grade
from app.stress.rmssd import compute_rmssd
from app.stress.sns_pns import compute_sns_pns
from app.stress.types import StressBundle

logger = logging.getLogger(__name__)

_MIN_ELAPSED = 5.0
_SQI_FLOOR = 0.3


def _preprocess(bvp: np.ndarray, sr: int) -> np.ndarray:
    try:
        import rppg
        y = rppg.detrend(bvp, min_freq=0.5, sr=sr)
    except Exception:
        y = bvp - np.mean(bvp)

    nyq = sr / 2.0
    low = 0.5 / nyq
    high = min(3.0, nyq - 0.01) / nyq
    if not (0 < low < high < 1):
        return y.astype(np.float32)
    b, a = scipy.signal.butter(4, [low, high], btype="band")
    return scipy.signal.filtfilt(b, a, y).astype(np.float32)


def _extract_rr_ms(bvp: np.ndarray, sr: int) -> np.ndarray | None:
    try:
        import heartpy as hp
        m, _ = hp.process(bvp, sample_rate=sr, high_precision=True, clean_rr=True)
        rr = np.asarray(m["RR_list"])
        mask = np.asarray(m["RR_masklist"], dtype=bool) if "RR_masklist" in m else None
        if mask is not None and mask.size == rr.size:
            rr = rr[~mask]
        return rr if rr.size > 0 else None
    except Exception as exc:
        logger.debug("heartpy.process failed: %s", exc)
        return None


def aggregate(bvp_raw: np.ndarray, sr: int, elapsed_s: float, sqi_mean: float) -> StressBundle:
    if elapsed_s < _MIN_ELAPSED or sqi_mean < _SQI_FLOOR or bvp_raw.size < sr * _MIN_ELAPSED:
        return StressBundle.all_null(elapsed_s=elapsed_s, sqi_mean=sqi_mean)

    bvp = _preprocess(bvp_raw, sr)
    rr_ms = _extract_rr_ms(bvp, sr)
    if rr_ms is None:
        return StressBundle.all_null(elapsed_s=elapsed_s, sqi_mean=sqi_mean)

    rmssd = compute_rmssd(rr_ms)
    baevsky = compute_baevsky(rr_ms)
    lfhf = compute_lfhf(bvp, sr)
    sns_pns = compute_sns_pns(
        rmssd=rmssd.value or 0.0,
        lfhf=lfhf.value or 0.0,
        baevsky=baevsky.value or 0.0,
        hf=lfhf.hf or 0.0,
    )

    rmssd.reliability = grade(elapsed_s, sqi_mean, "rmssd")
    baevsky.reliability = grade(elapsed_s, sqi_mean, "baevsky")
    lfhf.reliability = grade(elapsed_s, sqi_mean, "lfhf")
    sns_pns.reliability = grade(elapsed_s, sqi_mean, "sns_pns")

    hr = None
    try:
        zero_crossings = np.where(np.diff(np.sign(bvp)) > 0)[0]
        if zero_crossings.size > 1:
            hr = float(60.0 * sr / np.mean(np.diff(zero_crossings)))
    except Exception:
        hr = None

    return StressBundle(
        rmssd=rmssd,
        baevsky=baevsky,
        lfhf=lfhf,
        sns_pns=sns_pns,
        elapsed_s=elapsed_s,
        sqi_mean=sqi_mean,
        hr=hr,
    )
