import numpy as np

from app.stress.rmssd import compute_rmssd


def test_rmssd_steady_signal_high_stress(synthetic_rr_steady):
    m = compute_rmssd(synthetic_rr_steady)
    assert m.value is not None
    assert m.value < 10.0
    assert m.score is not None
    assert m.score > 70.0
    assert m.category == "high"


def test_rmssd_relaxed_signal_low_stress(synthetic_rr_relaxed):
    m = compute_rmssd(synthetic_rr_relaxed)
    assert m.value is not None
    assert m.value > 25.0
    assert m.score is not None
    assert m.score < 70.0
    assert m.category in {"calm", "normal", "moderate"}


def test_rmssd_too_few_samples_returns_null():
    m = compute_rmssd(np.array([800.0, 810.0]))
    assert m.value is None and m.score is None


def test_rmssd_known_value_regression():
    # diffs = [10, 10, 10, 10], RMSSD = 10
    rr = np.array([800.0, 810.0, 820.0, 830.0, 840.0])
    m = compute_rmssd(rr)
    assert m.value is not None
    assert abs(m.value - 10.0) < 1e-6
