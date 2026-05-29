from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

Reliability = Literal["insufficient", "low", "medium", "high"]


@dataclass
class RmssdMetric:
    value: Optional[float] = None             # raw RMSSD in ms
    score: Optional[float] = None             # 0..100 stress score
    category: Optional[str] = None            # calm | normal | moderate | high
    reliability: Reliability = "insufficient"


@dataclass
class BaevskyMetric:
    value: Optional[float] = None
    Mo: Optional[float] = None
    AMo: Optional[float] = None
    MxDMn: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


@dataclass
class LfhfMetric:
    value: Optional[float] = None             # LF/HF ratio
    lf: Optional[float] = None
    hf: Optional[float] = None
    vlf: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


@dataclass
class SnsPnsMetric:
    sns: Optional[float] = None               # 0..1
    pns: Optional[float] = None               # 0..1
    reliability: Reliability = "insufficient"


@dataclass
class StressBundle:
    rmssd: RmssdMetric = field(default_factory=RmssdMetric)
    baevsky: BaevskyMetric = field(default_factory=BaevskyMetric)
    lfhf: LfhfMetric = field(default_factory=LfhfMetric)
    sns_pns: SnsPnsMetric = field(default_factory=SnsPnsMetric)
    elapsed_s: float = 0.0
    sqi_mean: float = 0.0
    hr: Optional[float] = None

    @classmethod
    def all_null(cls, elapsed_s: float, sqi_mean: float) -> "StressBundle":
        return cls(elapsed_s=elapsed_s, sqi_mean=sqi_mean)
