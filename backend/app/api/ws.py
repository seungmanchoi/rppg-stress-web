from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, status

from app.core.config import settings
from app.rppg.sqi import compute_sqi
from app.schemas.messages import (
    BaevskySnapshot,
    FinalMessage,
    LfhfSnapshot,
    MetricsPayload,
    ReadyMessage,
    RmssdSnapshot,
    SnsPnsSnapshot,
    StartMessage,
    TickMessage,
    WarnMessage,
)
from app.session.manager import SessionManager
from app.stress.types import StressBundle

logger = logging.getLogger(__name__)


def _bundle_to_metrics(bundle: StressBundle) -> MetricsPayload:
    return MetricsPayload(
        rmssd=RmssdSnapshot(
            value=bundle.rmssd.value,
            score=bundle.rmssd.score,
            category=bundle.rmssd.category,
            reliability=bundle.rmssd.reliability,
        ),
        baevsky=BaevskySnapshot(
            value=bundle.baevsky.value,
            category=bundle.baevsky.category,
            reliability=bundle.baevsky.reliability,
        ),
        lfhf=LfhfSnapshot(
            value=bundle.lfhf.value,
            category=bundle.lfhf.category,
            reliability=bundle.lfhf.reliability,
        ),
        sns_pns=SnsPnsSnapshot(
            sns=bundle.sns_pns.sns,
            pns=bundle.sns_pns.pns,
            reliability=bundle.sns_pns.reliability,
        ),
    )


async def _send(ws: WebSocket, model) -> None:
    await ws.send_json(model.model_dump(by_alias=True))


async def _handle_frame(session, jpeg_bytes: bytes, frame_ts: float | None) -> None:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    await session.push_frame(rgb, ts=frame_ts)


async def _tick_loop(ws: WebSocket, session) -> None:
    last_bvp_n = 0
    while session.status == "measuring":
        await asyncio.sleep(1.0)
        if session.status != "measuring":
            break
        bvp = session.snapshot_bvp()
        sqi = compute_sqi(bvp, sr=session.sr)
        bundle = session.compute_bundle(sqi_mean=sqi)
        delta = bvp[last_bvp_n:].tolist()
        last_bvp_n = bvp.size
        try:
            await _send(
                ws,
                TickMessage(
                    t=session.elapsed,
                    progress=session.progress,
                    face_detected=bvp.size > last_bvp_n - delta.__len__(),
                    sqi=sqi,
                    hr=bundle.hr,
                    bvp_delta=delta,
                    metrics=_bundle_to_metrics(bundle),
                ),
            )
        except Exception as exc:
            logger.warning("tick send failed: %s", exc)
            break


def register_ws(app: FastAPI, manager: SessionManager) -> None:
    @app.websocket("/ws/measure")
    async def measure(ws: WebSocket) -> None:
        await ws.accept()

        try:
            raw = await ws.receive_text()
        except WebSocketDisconnect:
            return

        try:
            data: dict[str, Any] = json.loads(raw)
            start_msg = StartMessage.model_validate(data)
        except Exception:
            await _send(ws, WarnMessage(code="BAD_MESSAGE", message="expected start"))
            await ws.close(code=status.WS_1003_UNSUPPORTED_DATA)
            return

        if start_msg.fps < settings.min_acceptable_fps:
            await _send(
                ws,
                WarnMessage(code="LOW_FPS", message=f"need >= {settings.min_acceptable_fps}fps"),
            )
            await ws.close(code=status.WS_1003_UNSUPPORTED_DATA)
            return

        session = manager.acquire(
            mode=start_msg.mode, sr=start_msg.fps, duration=settings.duration_s
        )
        if session is None:
            await ws.close(code=1013, reason="BUSY")
            return

        try:
            session.start()
            await _send(ws, ReadyMessage(fps=start_msg.fps, duration=settings.duration_s))

            tick_task = asyncio.create_task(_tick_loop(ws, session))
            import time as _time

            t_start = _time.time()
            try:
                while session.elapsed < settings.duration_s and session.status == "measuring":
                    try:
                        msg = await asyncio.wait_for(ws.receive(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    except WebSocketDisconnect:
                        break

                    if msg.get("type") == "websocket.disconnect":
                        break

                    if msg.get("bytes") is not None:
                        await _handle_frame(session, msg["bytes"], frame_ts=_time.time())
                    elif msg.get("text") is not None:
                        try:
                            payload = json.loads(msg["text"])
                            if payload.get("type") == "stop":
                                break
                        except Exception:
                            await _send(ws, WarnMessage(code="BAD_MESSAGE"))
            finally:
                tick_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await tick_task

            bundle = session.finalize()
            bvp = session.snapshot_bvp().tolist()
            await _send(
                ws,
                FinalMessage(
                    duration=session.elapsed,
                    hr=bundle.hr,
                    bvp_full=bvp,
                    rr_intervals=[],
                    sqi_mean=bundle.sqi_mean,
                    metrics=_bundle_to_metrics(bundle),
                ),
            )
            with contextlib.suppress(Exception):
                await ws.close()
            _ = t_start  # placate ruff if unused
        finally:
            manager.release()
