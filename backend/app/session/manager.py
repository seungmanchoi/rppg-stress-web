from __future__ import annotations

import logging
import threading
from typing import Callable, Literal, Optional

from app.session.session import MeasurementSession

logger = logging.getLogger(__name__)


class SessionManager:
    """Demo-grade single-session gate."""

    def __init__(self, engine_factory: Callable[[], object]) -> None:
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._current: Optional[MeasurementSession] = None
        self._engine = engine_factory()

    def acquire(
        self,
        *,
        mode: Literal["realtime", "video"],
        sr: int = 30,
        duration: float = 30.0,
    ) -> Optional[MeasurementSession]:
        with self._lock:
            if self._current is not None and self._current.status not in {"done", "error"}:
                logger.warning("Refusing concurrent session; current=%s", self._current.status)
                return None
            session = MeasurementSession(
                mode=mode, engine=self._engine, sr=sr, duration=duration
            )
            self._current = session
            return session

    def release(self) -> None:
        with self._lock:
            self._current = None

    @property
    def engine(self):
        return self._engine
