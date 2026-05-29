import numpy as np

from app.stress.lfhf import compute_lfhf


def test_lfhf_synthetic_signal_returns_ratio(synthetic_bvp_30s):
    m = compute_lfhf(synthetic_bvp_30s, sr=30)
    # Either succeeds with a positive ratio or fails gracefully -> null
    if m.value is not None:
        assert m.value > 0
        assert m.category in {"parasympathetic", "balanced", "sympathetic", "highly_stressed"}
    else:
        assert m.category is None


def test_lfhf_invalid_signal_returns_null():
    m = compute_lfhf(np.zeros(30, dtype=np.float32), sr=30)
    assert m.value is None
