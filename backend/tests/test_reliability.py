from app.stress.reliability import grade


def test_low_sqi_always_insufficient():
    for metric in ("rmssd", "baevsky", "lfhf", "sns_pns"):
        assert grade(elapsed=30.0, sqi_mean=0.1, metric=metric) == "insufficient"


def test_rmssd_30s_high():
    assert grade(elapsed=30.0, sqi_mean=0.8, metric="rmssd") == "high"


def test_rmssd_below_5s_insufficient():
    assert grade(elapsed=4.0, sqi_mean=0.8, metric="rmssd") == "insufficient"


def test_baevsky_30s_low():
    assert grade(elapsed=30.0, sqi_mean=0.8, metric="baevsky") == "low"


def test_lfhf_60s_low():
    assert grade(elapsed=60.0, sqi_mean=0.8, metric="lfhf") == "low"


def test_lfhf_300s_high():
    assert grade(elapsed=300.0, sqi_mean=0.8, metric="lfhf") == "high"


def test_sns_pns_15s_insufficient():
    assert grade(elapsed=15.0, sqi_mean=0.8, metric="sns_pns") == "insufficient"
