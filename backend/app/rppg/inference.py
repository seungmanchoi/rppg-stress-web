"""open-rppg streaming inference wrapper.

open-rppg's `rppg.Model` runs a background inference thread inside a context
manager (`__enter__`/`__exit__`). For per-frame streaming we hold the model
"started" for the duration of a measurement session, push pre-cropped face
images via `update_face_resized`, and snapshot the accumulated BVP signal
via `collect_signals`.
"""
from __future__ import annotations

import logging
import time

import numpy as np

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Streaming wrapper around `rppg.Model`. One session at a time."""

    def __init__(self) -> None:
        import rppg

        self._rppg = rppg
        self._model = rppg.Model()
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._model.__enter__()
        self._started = True
        logger.info("InferenceEngine started; background inference thread running")

    def stop(self) -> None:
        if not self._started:
            return
        try:
            self._model.__exit__(None, None, None)
        except Exception as exc:
            logger.warning("InferenceEngine stop raised: %s", exc)
        finally:
            self._started = False

    def push_frame(self, face_rgb: np.ndarray, ts: float | None = None) -> None:
        """Push a pre-cropped face image (uint8 RGB).

        Uses `update_face` so the model does the final resize to its expected
        input shape and wraps the image in the callable form the worker thread
        expects.

        `ts` should be a monotonically increasing timestamp in seconds. If
        omitted, the model uses `time.time()`. The internal frame-ingestion
        gate rejects frames that arrive faster than `fps`, so callers driving
        the model in a tight loop (warm-up, batch reprocessing) must supply
        synthetic timestamps spaced by `1/fps`.
        """
        if not self._started:
            raise RuntimeError("InferenceEngine not started — call start() first")
        if face_rgb.dtype != np.uint8:
            face_rgb = np.clip(face_rgb, 0, 255).astype(np.uint8)
        self._model.update_face(face_rgb, ts=ts)

    def snapshot_bvp(self) -> np.ndarray:
        """Return the full BVP signal collected so far as a float32 array."""
        signals, _ts = self._model.collect_signals()
        if not signals or "bvp" not in signals:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(signals["bvp"], dtype=np.float32)

    def warmup(self) -> None:
        """Force JAX JIT compilation by running a brief synthetic session."""
        shape = tuple(self._model.meta["input"][1:])  # (H, W, 3)
        batch = max(self._model.meta["input"][0], 48)
        was_started = self._started
        if not was_started:
            self.start()
        dummy = np.zeros(shape, dtype=np.uint8)
        fps = self._model.fps or 30.0
        t0 = time.time()
        for i in range(batch * 2):
            # Synthetic monotonic timestamps spaced by 1/fps so the model's
            # frame-ingestion gate accepts all of them in a tight loop.
            self._model.update_face(dummy, ts=t0 + i / fps)
        time.sleep(0.5)
        if not was_started:
            self.stop()
            self._model = self._rppg.Model()

    def reset(self) -> None:
        if self._started:
            self.stop()
        self._model = self._rppg.Model()
