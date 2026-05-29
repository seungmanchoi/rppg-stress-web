from __future__ import annotations

import numpy as np


class BvpBuffer:
    """Sliding ring buffer for BVP samples capped at max_seconds * sr samples."""

    def __init__(self, max_seconds: float = 30.0, sr: int = 30) -> None:
        self._capacity = int(max_seconds * sr)
        self._buf = np.zeros(self._capacity, dtype=np.float32)
        self._n = 0  # number of writes (saturates conceptually)

    @property
    def size(self) -> int:
        return min(self._n, self._capacity)

    def is_full(self) -> bool:
        return self._n >= self._capacity

    def push(self, sample: float) -> None:
        if self._n < self._capacity:
            self._buf[self._n] = sample
        else:
            self._buf[:-1] = self._buf[1:]
            self._buf[-1] = sample
        self._n += 1

    def snapshot(self) -> np.ndarray:
        return self._buf[: self.size].copy()

    def reset(self) -> None:
        self._n = 0
        self._buf.fill(0.0)
