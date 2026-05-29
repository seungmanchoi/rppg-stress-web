import pytest

from app.schemas.messages import (
    BaevskySnapshot,
    LfhfSnapshot,
    MetricsPayload,
    RmssdSnapshot,
    SnsPnsSnapshot,
    StartMessage,
    TickMessage,
)


def test_start_message_parses():
    m = StartMessage.model_validate({"type": "start", "mode": "realtime", "fps": 30})
    assert m.mode == "realtime"
    assert m.fps == 30


def test_start_rejects_bad_mode():
    with pytest.raises(Exception):
        StartMessage.model_validate({"type": "start", "mode": "bogus", "fps": 30})


def test_tick_message_serializes():
    tick = TickMessage(
        t=5.0,
        progress=0.167,
        face_detected=True,
        sqi=0.87,
        hr=72.3,
        bvp_delta=[0.1, -0.2],
        metrics=MetricsPayload(
            rmssd=RmssdSnapshot(value=42.1, score=65.0, category="normal", reliability="high"),
            baevsky=BaevskySnapshot(value=87.5, category="normal", reliability="low"),
            lfhf=LfhfSnapshot(value=1.34, category="balanced", reliability="low"),
            sns_pns=SnsPnsSnapshot(sns=0.45, pns=0.62, reliability="low"),
        ),
    )
    js = tick.model_dump(by_alias=True)
    assert js["type"] == "tick"
    assert js["faceDetected"] is True
    assert js["bvpDelta"] == [0.1, -0.2]
    assert js["metrics"]["snsPns"]["sns"] == 0.45
