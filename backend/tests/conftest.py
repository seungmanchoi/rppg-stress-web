import numpy as np
import pytest


@pytest.fixture
def synthetic_rr_steady() -> np.ndarray:
    """Steady RR intervals around 850ms with tiny noise (low HRV / high stress)."""
    rng = np.random.default_rng(42)
    return 850.0 + rng.normal(0, 2.0, size=60)


@pytest.fixture
def synthetic_rr_relaxed() -> np.ndarray:
    """Variable RR intervals around 850ms with breathing modulation (high HRV / relaxed)."""
    rng = np.random.default_rng(43)
    base = 850.0 + 60.0 * np.sin(np.linspace(0, 6 * np.pi, 60))
    return base + rng.normal(0, 22.0, size=60)


@pytest.fixture
def synthetic_bvp_30s() -> np.ndarray:
    """Synthetic BVP-like signal: 30s @ 30Hz, ~72 BPM with mild noise."""
    sr = 30
    t = np.linspace(0, 30, 30 * sr, endpoint=False)
    rng = np.random.default_rng(44)
    hr_hz = 72 / 60
    return (np.sin(2 * np.pi * hr_hz * t) + 0.15 * rng.normal(size=t.size)).astype(np.float32)
