"""Resident VRMA caption server. One process owns the models."""

import argparse
import asyncio
import hmac
import logging
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.datastructures import Headers

from . import __version__
from .features import convert, features, from_live_positions
import numpy as np
from .model import Captioner
from .weights import DEFAULT
from .streaming import register_streams
from .executor import run_reserved

LIMIT = 16 * 1024**2
MAX_REQUEST = LIMIT + 65536
LOG = logging.getLogger("uvicorn.error")


class Gate:
    """Check credentials and bound request sizes before handling multipart data."""

    def __init__(self, app, key, internal):
        self.internal = internal
        self.app = app
        self.key = f"Bearer {key}".encode() if key else None

    async def __call__(self, scope, receive, send):
        if self.internal and scope["type"] in ("http", "websocket"):
            headers = Headers(scope=scope)
            host = headers.get("host", "").lower().split(":", 1)[0]
            if "origin" in headers or host not in (
                "vrma-to-text",
                "localhost",
                "127.0.0.1",
            ):
                if scope["type"] == "websocket":
                    return await send({"type": "websocket.close", "code": 1008})
                return await JSONResponse({"detail": "Internal clients only"}, 403)(
                    scope, receive, send
                )
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        if self.key and not hmac.compare_digest(
            headers.get("authorization", "").encode(), self.key
        ):
            return await JSONResponse(
                {"detail": "Unauthorized"}, 401, headers={"WWW-Authenticate": "Bearer"}
            )(scope, receive, send)
        length = headers.get("content-length", "0")
        if not length.isdecimal() or len(length) > 12 or int(length) > MAX_REQUEST:
            return await JSONResponse({"detail": "Request too large"}, 413)(
                scope, receive, send
            )
        total = 0

        async def bounded():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > MAX_REQUEST:
                raise HTTPException(413, "Request too large")
            return message

        await self.app(scope, bounded, send)


class Segment(BaseModel):
    start: float
    end: float
    text: str
    truncated: bool


class Description(BaseModel):
    mode: Literal["m2t", "m2dt"]
    text: str
    duration: float
    segments: list[Segment]
    processing_ms: float


def describe(engine, data, detailed):
    start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "motion.vrma"
            path.write_bytes(data)
            x = convert(path)
    except OSError:
        raise
    except Exception as exc:
        raise HTTPException(422, "Invalid or unsupported VRMA animation") from exc
    if len(x) > 1200:
        raise HTTPException(422, "Maximum duration is 60 seconds")
    rows = [Segment(**row) for row in engine.run(x)]
    return Description(
        mode="m2dt" if detailed else "m2t",
        text="\n".join(row.text for row in rows),
        duration=len(x) / 20,
        segments=rows,
        processing_ms=round((time.perf_counter() - start) * 1000, 1),
    )


def create_app(models=DEFAULT, device="auto", mode="m2t", key=None, internal=False):
    if key and internal:
        raise ValueError("Internal mode conflicts with API key")
    engines = {}
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="caption")
    capacity = asyncio.Semaphore(4)

    @asynccontextmanager
    async def lifespan(app):
        try:
            for name in ("m2t", "m2dt") if mode == "both" else (mode,):
                LOG.info("Loading %s", name)
                engines[name] = await asyncio.get_running_loop().run_in_executor(
                    pool, Captioner, models, name == "m2dt", device
                )
            yield
        finally:
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)
            engines.clear()

    app = FastAPI(title="vrma-to-text", version=__version__, lifespan=lifespan)
    app.add_middleware(Gate, key=key, internal=internal)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "version": __version__,
            "device": next(iter(engines.values())).device,
            "models": list(engines),
        }

    @app.post("/v1/motions/describe", operation_id="describe_motion")
    async def describe_motion(
        file: UploadFile, detailed: bool = Form(False)
    ) -> Description:
        """Describe a VRMA clip in English. Detailed mode produces motion instructions."""
        name = "m2dt" if detailed else "m2t"
        if name not in engines:
            raise HTTPException(
                409, f"{name} is not loaded. Start server with --mode both"
            )
        if not (file.filename or "").lower().endswith(".vrma"):
            raise HTTPException(415, "Expected a .vrma file")
        if file.size is not None and file.size > LIMIT:
            raise HTTPException(413, "Maximum file size is 16 MiB")
        if capacity.locked():
            raise HTTPException(
                429, "Inference queue full", headers={"Retry-After": "2"}
            )
        async with capacity:
            data = await file.read(LIMIT + 1)
            if len(data) > LIMIT:
                raise HTTPException(413, "Maximum file size is 16 MiB")
            try:
                return await run_reserved(pool, describe, engines[name], data, detailed)
            except HTTPException:
                raise
            except Exception as exc:
                LOG.exception("Captioning failed")
                raise HTTPException(500, "Captioning failed") from exc

    @app.post("/v1/motions/describe-poses")
    async def describe_poses(body: dict):
        # Fixed model-adapter order: vrma.BONES. Sampled at 20 Hz by the Engine.
        detailed=body.get("detailed",False)
        if type(detailed) is not bool: raise HTTPException(422,"Invalid detailed flag")
        engine=engines.get("m2dt" if detailed else "m2t")
        if engine is None: raise HTTPException(409,"Model not loaded")
        try:
            poses=np.asarray(body["positions"],dtype=np.float64)
            if poses.ndim!=3 or poses.shape[1:]!=(22,3) or not 5<=len(poses)<=197 or not np.isfinite(poses).all() or np.max(np.abs(poses))>10000:
                raise ValueError()
            x=features(from_live_positions(poses))
            if not np.isfinite(x).all(): raise ValueError()
        except (ValueError,KeyError,TypeError): raise HTTPException(422,"Invalid joint position window")
        if capacity.locked(): raise HTTPException(429,"Inference queue full")
        async with capacity:
            rows=await run_reserved(pool,engine.run,x)
        return {"text":"\n".join(row["text"] for row in rows),"segments":[{k:v for k,v in row.items() if k!="tokens"} for row in rows]}

    register_streams(app, engines, pool, capacity, key, LIMIT)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=28002)
    parser.add_argument("--mode", choices=["m2t", "m2dt", "both"], default="m2t")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--models", type=Path, default=DEFAULT)
    args = parser.parse_args()
    key = os.environ.get("VRMA_TO_TEXT_API_KEY", "").strip()
    internal = os.getenv("MOTION_INTERNAL") == "1"
    if internal and key:
        parser.error("Internal mode conflicts with API key")
    if internal:
        LOG.warning("Internal API without authentication. Do not publish this port.")
    if args.host not in ("127.0.0.1", "::1", "localhost") and not key and not internal:
        parser.error("Set VRMA_TO_TEXT_API_KEY for non-loopback hosts")
    uvicorn.run(
        create_app(args.models, args.device, args.mode, key, internal),
        host=args.host,
        port=args.port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
