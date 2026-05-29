import time

import numpy as np
import pytest

from app.session.session import MeasurementSession


class FakeEngine:
    """Deterministic in-memory stand-in mirroring InferenceEngine's surface."""

    def __init__(self) -> None:
        self.started = False
        self._buf: list[float] = []
        self._reset_calls = 0
        self._t = 0

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def reset(self) -> None:
        self._buf.clear()
        self._t = 0
        self._reset_calls += 1

    def push_frame(self, rgb: np.ndarray, ts: float | None = None) -> None:  # noqa: ARG002
        if not self.started:
            return
        # Emit a sinusoidal BVP at 72 BPM = 1.2 Hz sampled at 30Hz
        s = float(np.sin(2 * np.pi * 1.2 * (self._t / 30.0)))
        self._buf.append(s)
        self._t += 1

    def snapshot_bvp(self) -> np.ndarray:
        return np.asarray(self._buf, dtype=np.float32)


@pytest.fixture
def fake_engine():
    return FakeEngine()


def test_manager_acquires_then_blocks():
    from app.session.manager import SessionManager

    mgr = SessionManager(engine_factory=lambda: FakeEngine())
    session = mgr.acquire(mode="realtime", sr=30, duration=30.0)
    assert session is not None
    session.start()
    assert mgr.acquire(mode="realtime", sr=30, duration=30.0) is None
    session.finalize()
    mgr.release()
    assert mgr.acquire(mode="realtime", sr=30, duration=30.0) is not None


def test_session_initial_state(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    assert s.status == "idle"
    assert s.elapsed == 0.0
    assert s.progress == 0.0


def test_session_start_changes_status(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    assert s.status == "measuring"
    assert s.started_at is not None
    assert fake_engine.started is True
    assert fake_engine._reset_calls == 1


@pytest.mark.asyncio
async def test_session_push_frame_appends_to_engine(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    rgb = np.zeros((36, 36, 3), dtype=np.uint8)
    await s.push_frame(rgb)
    assert s.snapshot_bvp().size == 1


def test_session_progress_advances(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    # Simulate 15s elapsed
    s._t0 = time.monotonic() - 15.0
    assert 0.4 < s.progress < 0.6


@pytest.mark.asyncio
async def test_session_finalize(fake_engine):
    s = MeasurementSession(mode="realtime", engine=fake_engine, sr=30, duration=30.0)
    s.start()
    rgb = np.zeros((36, 36, 3), dtype=np.uint8)
    for _ in range(900):
        await s.push_frame(rgb)
    bundle = s.finalize()
    assert s.status == "done"
    assert bundle is not None
    assert fake_engine.started is False
