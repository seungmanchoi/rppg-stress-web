from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Reliability = Literal["insufficient", "low", "medium", "high"]


def _to_camel(s: str) -> str:
    parts = s.split("_")
    return parts[0] + "".join(p.title() for p in parts[1:])


class _Camel(BaseModel):
    model_config = ConfigDict(populate_by_name=True, alias_generator=_to_camel)


# --- Client → Server ---


class StartMessage(BaseModel):
    type: Literal["start"]
    mode: Literal["realtime", "video"]
    fps: int = Field(ge=1, le=120, default=30)


class StopMessage(BaseModel):
    type: Literal["stop"]


# --- Server → Client ---


class ReadyMessage(_Camel):
    type: Literal["ready"] = "ready"
    fps: int
    duration: float


class RmssdSnapshot(_Camel):
    value: Optional[float] = None
    score: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


class BaevskySnapshot(_Camel):
    value: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


class LfhfSnapshot(_Camel):
    value: Optional[float] = None
    category: Optional[str] = None
    reliability: Reliability = "insufficient"


class SnsPnsSnapshot(_Camel):
    sns: Optional[float] = None
    pns: Optional[float] = None
    reliability: Reliability = "insufficient"


class MetricsPayload(_Camel):
    rmssd: RmssdSnapshot
    baevsky: BaevskySnapshot
    lfhf: LfhfSnapshot
    sns_pns: SnsPnsSnapshot


class TickMessage(_Camel):
    type: Literal["tick"] = "tick"
    t: float
    progress: float
    face_detected: bool
    sqi: float
    hr: Optional[float] = None
    bvp_delta: list[float] = Field(default_factory=list)
    metrics: MetricsPayload


class FinalMessage(_Camel):
    type: Literal["final"] = "final"
    duration: float
    hr: Optional[float] = None
    bvp_full: list[float]
    rr_intervals: list[float]
    sqi_mean: float
    metrics: MetricsPayload


class WarnMessage(_Camel):
    type: Literal["warn"] = "warn"
    code: Literal[
        "FACE_LOST", "LOW_SQI", "BAD_MESSAGE", "ALREADY_STARTED", "LOW_FPS"
    ]
    message: str = ""


class ErrorMessage(_Camel):
    type: Literal["error"] = "error"
    code: Literal["INFER_FAILED", "INTERNAL"]
    message: str = ""
