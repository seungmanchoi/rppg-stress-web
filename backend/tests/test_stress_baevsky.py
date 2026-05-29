import numpy as np

from app.stress.baevsky import compute_baevsky


def test_baevsky_steady_high_si(synthetic_rr_steady):
    m = compute_baevsky(synthetic_rr_steady)
    assert m.value is not None
    # Steady signal has tight histogram and small range -> large SI
    assert m.value > 500
    assert m.category in {"high", "very_high"}


def test_baevsky_relaxed_low_si(synthetic_rr_relaxed):
    m = compute_baevsky(synthetic_rr_relaxed)
    assert m.value is not None
    assert m.value < 200
    assert m.category in {"very_calm", "normal", "moderate"}


def test_baevsky_too_few_samples_returns_null():
    m = compute_baevsky(np.array([800.0] * 10))
    assert m.value is None


def test_baevsky_zero_range_returns_null():
    # All identical -> MxDMn == 0
    m = compute_baevsky(np.array([800.0] * 30))
    assert m.value is None
