import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.ws import register_ws
from app.session.manager import SessionManager
from tests.test_session import FakeEngine


@pytest.fixture
def client():
    app = FastAPI()
    mgr = SessionManager(engine_factory=lambda: FakeEngine())
    register_ws(app, mgr)
    return TestClient(app)


def test_ws_start_emits_ready(client):
    with client.websocket_connect("/ws/measure") as ws:
        ws.send_text(json.dumps({"type": "start", "mode": "realtime", "fps": 30}))
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["fps"] == 30


def test_ws_unknown_message_warns(client):
    with client.websocket_connect("/ws/measure") as ws:
        ws.send_text("not-json")
        msg = ws.receive_json()
        assert msg["type"] == "warn"
        assert msg["code"] == "BAD_MESSAGE"


def test_ws_low_fps_warns(client):
    with client.websocket_connect("/ws/measure") as ws:
        ws.send_text(json.dumps({"type": "start", "mode": "realtime", "fps": 10}))
        msg = ws.receive_json()
        assert msg["type"] == "warn"
        assert msg["code"] == "LOW_FPS"
