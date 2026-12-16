"""Keep an inference reservation alive until its native worker is finished."""
import asyncio
from anyio import CancelScope


async def run_reserved(pool, function, *args):
    future = asyncio.get_running_loop().run_in_executor(pool, function, *args)
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        # ThreadPoolExecutor cannot interrupt a running model inference.
        # Do not let a disconnected client release its session reservation
        # while its inference still occupies the worker or queue.
        with CancelScope(shield=True):
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        if not future.cancelled():
            future.exception()  # consume any exception from the orphaned result
        raise
