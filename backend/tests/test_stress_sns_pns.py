from app.stress.sns_pns import compute_sns_pns


def test_high_sympathetic_inputs_increase_sns():
    m = compute_sns_pns(rmssd=10.0, lfhf=4.0, baevsky=700.0, hf=100.0)
    assert m.sns is not None and m.pns is not None
    assert 0.0 <= m.sns <= 1.0
    assert 0.0 <= m.pns <= 1.0
    assert m.sns > m.pns


def test_high_parasympathetic_inputs_increase_pns():
    m = compute_sns_pns(rmssd=80.0, lfhf=0.5, baevsky=40.0, hf=1500.0)
    assert m.sns is not None and m.pns is not None
    assert m.pns > m.sns


def test_all_zero_inputs_return_clipped_values():
    m = compute_sns_pns(rmssd=0.0, lfhf=0.0, baevsky=0.0, hf=0.0)
    assert m.sns is not None
    assert m.pns is not None
    assert 0.0 <= m.sns <= 1.0
    assert 0.0 <= m.pns <= 1.0
