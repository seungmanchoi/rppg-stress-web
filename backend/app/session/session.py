from __future__ import annotations

import asyncio
import time
from typing import Literal, Optional, Protocol

import numpy as np

from app.stress.aggregator import aggregate
from app.stress.types import StressBundle

SessionStatus = Literal["idle", "measuring", "finalizing", "done", "error"]


class _EngineLike(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def push_frame(self, face_rgb: np.ndarray, ts: float | None = ...) -> None: ...
    def snapshot_bvp(self) -> np.ndarray: ...
    def reset(self) -> None: ...


class MeasurementSession:
    def __init__(
        self,
        *,
        mode: Literal["realtime", "video"],
        engine: _EngineLike,
        sr: int = 30,
        duration: float = 30.0,
    ) -> None:
        self.mode = mode
        self.engine = engine
        self.sr = sr
        self.duration = duration
        self.status: SessionStatus = "idle"
        self.started_at: Optional[float] = None
        self._t0: Optional[float] = None

    @property
    def elapsed(self) -> float:
        if self._t0 is None:
            return 0.0
        return max(0.0, time.monotonic() - self._t0)

    @property
    def progress(self) -> float:
        return min(1.0, self.elapsed / self.duration) if self.duration > 0 else 0.0

    def start(self) -> None:
        if self.status != "idle":
            raise RuntimeError(f"Cannot start session in status={self.status}")
        self.engine.reset()
        self.engine.start()
        self.started_at = time.time()
        self._t0 = time.monotonic()
        self.status = "measuring"

    async def push_frame(self, rgb: np.ndarray, ts: float | None = None) -> None:
        if self.status != "measuring":
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.engine.push_frame, rgb, ts)

    def snapshot_bvp(self) -> np.ndarray:
        return self.engine.snapshot_bvp()

    def compute_bundle(self, sqi_mean: float) -> StressBundle:
        return aggregate(
            bvp_raw=self.snapshot_bvp(),
            sr=self.sr,
            elapsed_s=self.elapsed,
            sqi_mean=sqi_mean,
        )

    def finalize(self) -> StressBundle:
        self.status = "finalizing"
        bundle = self.compute_bundle(sqi_mean=1.0)
        self.engine.stop()
        self.status = "done"
        return bundle
