"""Send ordered, independently decodable VRMA chunks and print live captions."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from websockets.asyncio.client import connect


async def run(args):
    key = os.getenv("VRMA_TO_TEXT_API_KEY", "").strip()
    headers = {"Authorization": "Bearer " + key} if key else {}
    async with connect(args.url, additional_headers=headers) as ws:
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(ready)
        print(ready, flush=True)

        async def send():
            if args.files:
                chunks = (p.read_bytes() for p in args.files)
            else:
                from make_sample import sample

                chunks = (sample(i, i + 40) for i in (0, 40))
            for i, chunk in enumerate(chunks):
                if i:
                    await asyncio.sleep(args.interval)
                await ws.send(chunk)
            await ws.send('{"type":"end"}')

        async def receive():
            async for message in ws:
                print(message, flush=True)
                event = json.loads(message)
                if event["type"] == "error":
                    raise RuntimeError(event)
                if event["type"] == "done":
                    return
            raise RuntimeError("Connection closed without done")

        await asyncio.gather(send(), receive())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Ordered .vrma clips. Default: two halves of wave.vrma",
    )
    p.add_argument("--url", default="ws://127.0.0.1:28002/v1/motions/realtime")
    p.add_argument("--interval", type=float, default=2, help="Seconds between uploads")
    asyncio.run(run(p.parse_args()))
