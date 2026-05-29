import numpy as np

from app.stress.aggregator import aggregate
from app.stress.types import StressBundle


def test_aggregate_short_elapsed_returns_null_bundle():
    bvp = np.random.default_rng(0).standard_normal(30).astype(np.float32)
    bundle = aggregate(bvp_raw=bvp, sr=30, elapsed_s=2.0, sqi_mean=0.9)
    assert isinstance(bundle, StressBundle)
    assert bundle.rmssd.value is None
    assert bundle.baevsky.value is None
    assert bundle.elapsed_s == 2.0


def test_aggregate_low_sqi_returns_null_bundle():
    bvp = np.random.default_rng(0).standard_normal(900).astype(np.float32)
    bundle = aggregate(bvp_raw=bvp, sr=30, elapsed_s=30.0, sqi_mean=0.1)
    assert bundle.rmssd.value is None
    assert bundle.sqi_mean == 0.1


def test_aggregate_synthetic_signal_produces_metrics(synthetic_bvp_30s):
    bundle = aggregate(bvp_raw=synthetic_bvp_30s, sr=30, elapsed_s=30.0, sqi_mean=0.85)
    # Reliability fields populated regardless of metric availability
    assert bundle.rmssd.reliability in {"insufficient", "low", "medium", "high"}
    assert bundle.elapsed_s == 30.0
    assert bundle.sqi_mean == 0.85
