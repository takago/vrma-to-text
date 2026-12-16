"""Windowed captions over a file (SSE) or consecutive VRMA clips (WebSocket)."""

import asyncio
import hmac
import json
import logging
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
from anyio import CancelScope
from fastapi import (
    Depends,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import StreamingResponse

from .executor import run_reserved
from .features import features, positions
from .vrma import read_motion

LOG = logging.getLogger("uvicorn.error")
FPS = 20


class Windows:
    """Keep one boundary pose plus at most one window of motion."""

    def __init__(self, window, hop):
        if not 0.2 <= hop <= window <= 9.8 or any(
            abs(v * FPS - round(v * FPS)) > 1e-6 for v in (window, hop)
        ):
            raise ValueError(
                "Expected 0.2 <= hop <= window <= 9.8 in multiples of 0.05 s"
            )
        self.width = round(window * FPS)
        self.step = round(hop * FPS)
        self.end = self.emitted = 0
        self.tail = None

    def snapshot(self):
        self.emitted = self.end
        return self.end, self.tail

    def append(self, poses):
        # Each chunk includes the previous chunk's final sample at t=0.
        if self.tail is None:
            self.tail = poses[:1].copy()
        offset = 1
        while offset < len(poses):
            n = min(self.step - self.end % self.step, len(poses) - offset)
            self.tail = np.concatenate((self.tail, poses[offset : offset + n]))[
                -self.width - 1 :
            ].copy()
            self.end += n
            offset += n
            if self.end % self.step == 0:
                yield self.snapshot()

    def finish(self):
        if self.end > self.emitted:
            yield self.snapshot()


def decode(data, seconds):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.vrma"
        path.write_bytes(data)
        try:
            poses = positions(*read_motion(path, max_seconds=seconds))
            if not np.isfinite(poses).all():
                raise ValueError()
            return poses
        except Exception as e:
            raise ValueError(
                f"Expected a valid VRMA clip of at most {seconds} seconds"
            ) from e


def caption(engine, item):
    end, poses = item
    (row,) = engine.run(features(poses))
    return dict(
        type="caption",
        start=(end - len(poses) + 1) / FPS,
        end=end / FPS,
        text=row["text"],
        truncated=row["truncated"],
    )


class Live:
    def __init__(self, ws, windows, policy, limit):
        self.ws = ws
        self.windows = windows
        self.policy = policy
        self.limit = limit
        self.queue = asyncio.Queue(1)
        self.skipped = 0

    async def enqueue(self, item):
        if self.policy == "latest" and self.queue.full():
            self.queue.get_nowait()
            self.skipped += 1
        await self.queue.put(item)

    async def receive(self):
        while True:
            msg = await asyncio.wait_for(self.ws.receive(), timeout=120)
            if msg["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("text") is not None:
                if json.loads(msg["text"]) != {"type": "end"}:
                    raise ValueError('Expected {"type":"end"}')
                for item in self.windows.finish():
                    await self.enqueue(item)
                await self.queue.put(None)
                return
            data = msg["bytes"]
            if len(data) > self.limit:
                raise ValueError("Chunk too large")
            poses = await asyncio.to_thread(decode, data, 10)
            for item in self.windows.append(poses):
                await self.enqueue(item)

    async def send(self, infer):
        while (item := await self.queue.get()) is not None:
            await self.ws.send_json(await infer(item))
        await self.ws.send_json(
            dict(type="done", duration=self.windows.end / FPS, skipped=self.skipped)
        )

    async def run(self, infer):
        tasks = [
            asyncio.create_task(self.receive()),
            asyncio.create_task(self.send(infer)),
        ]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            with CancelScope(shield=True):
                await asyncio.gather(*tasks, return_exceptions=True)


def register_streams(app, engines, pool, capacity, key, limit):
    async def predict(engine, item):
        return await run_reserved(pool, caption, engine, item)

    async def reserve():
        if capacity.locked():
            raise HTTPException(429, "Busy")
        async with capacity:
            yield

    @app.post(
        "/v1/motions/stream",
        response_class=StreamingResponse,
        dependencies=[Depends(reserve)],
    )
    async def stream(
        file: UploadFile,
        window: float = Form(4),
        hop: float = Form(2),
        detailed: bool = Form(False),
    ):
        engine = engines.get("m2dt" if detailed else "m2t")
        if engine is None:
            raise HTTPException(409, "Requested model not loaded")
        if not (file.filename or "").lower().endswith(".vrma"):
            raise HTTPException(415, "Expected .vrma")
        try:
            windows = Windows(window, hop)
            data = await file.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, "File too large")
            poses = await asyncio.to_thread(decode, data, 600)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

        async def events():
            try:
                for items in (windows.append(poses), windows.finish()):
                    for item in items:
                        row = await predict(engine, item)
                        yield "data: " + json.dumps(row) + "\n\n"
                yield "data: [DONE]\n\n"
            except Exception:
                LOG.exception("SSE inference failed")
                yield 'data: {"type":"error","detail":"Inference failed"}\n\n'

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.websocket("/v1/motions/realtime")
    async def realtime(
        ws: WebSocket,
        window: float = 4,
        hop: float = 2,
        detailed: bool = False,
        policy: Literal["latest", "all"] = "latest",
    ):
        if ws.headers.get("origin") or (
            key
            and not hmac.compare_digest(
                ws.headers.get("authorization", "").encode(), f"Bearer {key}".encode()
            )
        ):
            await ws.close(code=1008)
            return
        await ws.accept()
        engine = engines.get("m2dt" if detailed else "m2t")
        if engine is None or capacity.locked():
            await ws.send_json(
                dict(type="error", detail="Busy" if engine else "Model not loaded")
            )
            await ws.close(code=1013 if engine else 1008)
            return
        async with capacity:
            try:
                live = Live(ws, Windows(window, hop), policy, limit)
                await ws.send_json(
                    dict(type="ready", window=window, hop=hop, policy=policy, fps=FPS)
                )
                await live.run(lambda item: predict(engine, item))
                await ws.close()
            except WebSocketDisconnect:
                return
            except (ValueError, TimeoutError) as e:
                await ws.send_json(dict(type="error", detail=str(e) or "Input timeout"))
                await ws.close(code=1008)
            except Exception:
                LOG.exception("WebSocket inference failed")
                await ws.send_json(dict(type="error", detail="Inference failed"))
                await ws.close(code=1011)
