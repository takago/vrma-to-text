import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from anyio import CancelScope
from vrma_to_text.executor import run_reserved


def test_cancelled_inference_holds_reservation_until_worker_exits():
    async def run(pool):
        started = threading.Event()
        release = threading.Event()
        reservation = asyncio.Semaphore(1)
        def model():
            started.set()
            if not release.wait(3):
                raise TimeoutError()
            return 'done'
        async def infer():
            async with reservation:
                return await run_reserved(pool, model)
        task = asyncio.create_task(infer())
        try:
            assert await asyncio.to_thread(started.wait, 1)
            task.cancel()
            await asyncio.sleep(.02)
            assert reservation.locked() and not task.done()
            task.cancel()
            await asyncio.sleep(.02)
            assert reservation.locked()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        assert not reservation.locked() and task.cancelled()
    with ThreadPoolExecutor(1) as pool:
        asyncio.run(run(pool))


def test_anyio_scope_cancellation_does_not_spin():
    async def run(pool):
        started = threading.Event()
        release = threading.Event()
        scope = CancelScope()
        def model():
            started.set()
            return release.wait(2)
        async def infer():
            with scope:
                await run_reserved(pool, model)
        task = asyncio.create_task(infer())
        try:
            assert await asyncio.to_thread(started.wait, 1)
            scope.cancel()
            await asyncio.sleep(.02)
            assert not task.done()
        finally:
            release.set()
            await asyncio.wait_for(task, 2)
    with ThreadPoolExecutor(1) as pool:
        asyncio.run(run(pool))
