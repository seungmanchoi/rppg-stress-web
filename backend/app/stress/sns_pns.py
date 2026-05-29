from __future__ import annotations

import math

from app.stress.types import SnsPnsMetric

_REF = {
    "rmssd": (42.0, 15.0),
    "lfhf": (1.5, 1.0),
    "baevsky": (100.0, 80.0),
    "hf": (500.0, 300.0),
}


def _z(x: float, mean: float, std: float) -> float:
    return (x - mean) / std


def _sigmoid(x: float) -> float:
    if x > 30:
        return 1.0
    if x < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def compute_sns_pns(rmssd: float, lfhf: float, baevsky: float, hf: float) -> SnsPnsMetric:
    sns_z = 0.6 * _z(baevsky, *_REF["baevsky"]) + 0.4 * _z(lfhf, *_REF["lfhf"])
    pns_z = 0.6 * _z(rmssd, *_REF["rmssd"]) + 0.4 * _z(hf, *_REF["hf"])
    return SnsPnsMetric(sns=_sigmoid(sns_z), pns=_sigmoid(pns_z))
