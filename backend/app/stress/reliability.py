from __future__ import annotations

from typing import Literal

from app.stress.types import Reliability

MetricName = Literal["rmssd", "baevsky", "lfhf", "sns_pns"]

# Each entry: (level, minimum elapsed seconds required to qualify for this level).
# The function finds the highest level whose threshold is met.
_TABLE: dict[str, list[tuple[Reliability, float]]] = {
    "rmssd":   [("insufficient", 0.0), ("low", 5.0),  ("medium", 15.0), ("high", 30.0)],
    "baevsky": [("insufficient", 0.0), ("low", 10.0)],
    "lfhf":    [("insufficient", 0.0), ("low", 30.0), ("medium", 61.0), ("high", 300.0)],
    "sns_pns": [("insufficient", 0.0), ("low", 30.0), ("medium", 61.0), ("high", 300.0)],
}

_SQI_FLOOR = 0.3


def grade(elapsed: float, sqi_mean: float, metric: MetricName) -> Reliability:
    if sqi_mean < _SQI_FLOOR:
        return "insufficient"
    table = _TABLE[metric]
    result: Reliability = table[0][0]
    for level, min_elapsed in table:
        if elapsed >= min_elapsed:
            result = level
    return result
