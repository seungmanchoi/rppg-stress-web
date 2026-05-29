import numpy as np
import pytest

from app.rppg.buffer import BvpBuffer


def test_buffer_starts_empty():
    b = BvpBuffer(max_seconds=30.0, sr=30)
    assert b.size == 0
    assert b.is_full() is False
    assert b.snapshot().size == 0


def test_buffer_accumulates_samples():
    b = BvpBuffer(max_seconds=1.0, sr=30)
    for i in range(15):
        b.push(float(i))
    snap = b.snapshot()
    assert snap.size == 15
    assert snap[0] == 0.0 and snap[-1] == 14.0


def test_buffer_caps_at_capacity():
    b = BvpBuffer(max_seconds=1.0, sr=30)  # capacity = 30
    for i in range(40):
        b.push(float(i))
    snap = b.snapshot()
    # Last 30 samples retained (values 10..39)
    assert snap.size == 30
    assert snap[0] == 10.0 and snap[-1] == 39.0
    assert b.is_full() is True


def test_buffer_reset():
    b = BvpBuffer(max_seconds=1.0, sr=30)
    b.push(1.0)
    b.reset()
    assert b.size == 0
    assert b.snapshot().size == 0
