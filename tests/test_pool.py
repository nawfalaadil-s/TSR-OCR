import asyncio
import threading
import time

import numpy as np
import pytest

from ocr_pool import (
    InferenceTimeoutError,
    OCREnginePool,
    PoolSaturatedError,
)
from tests.helpers import ConcurrencyTracker, StubEngine

IMAGE = np.zeros((8, 8, 3), dtype=np.uint8)


async def _wait_for_event(event, timeout=3.0):
    deadline = time.perf_counter() + timeout
    while not event.is_set():
        if time.perf_counter() > deadline:
            raise AssertionError("Timed out waiting for stub engine to start")
        await asyncio.sleep(0.01)


def test_pool_is_not_ready_before_start():
    pool = OCREnginePool(lambda _i: StubEngine())
    assert pool.ready is False
    with pytest.raises(RuntimeError):
        asyncio.run(pool.recognize(IMAGE, 1.0))


def test_pool_rejects_when_queue_is_full():
    async def scenario():
        started = threading.Event()
        release = threading.Event()
        pool = OCREnginePool(
            lambda _i: StubEngine(started_event=started, release_event=release),
            workers=1,
            max_queued=0,
            queue_timeout_seconds=1.0,
        )
        await pool.start()
        try:
            first = asyncio.create_task(pool.recognize(IMAGE, 5.0))
            await _wait_for_event(started)
            with pytest.raises(PoolSaturatedError):
                await pool.recognize(IMAGE, 5.0)
            release.set()
            result = await first
            assert result["text"].startswith("stub")
            assert pool.stats["active"] == 0
        finally:
            await pool.close()

    asyncio.run(scenario())


def test_pool_runs_multiple_workers_concurrently():
    async def scenario():
        tracker = ConcurrencyTracker()
        pool = OCREnginePool(
            lambda _i: StubEngine(delay=0.15, tracker=tracker),
            workers=2,
            max_queued=0,
            queue_timeout_seconds=1.0,
        )
        await pool.start()
        try:
            results = await asyncio.gather(
                pool.recognize(IMAGE, 5.0),
                pool.recognize(IMAGE, 5.0),
            )
            assert all(result["text"].startswith("stub") for result in results)
            assert tracker.max_active == 2
            assert pool.stats["active"] == 0
        finally:
            await pool.close()

    asyncio.run(scenario())


def test_pool_queue_timeout_rejects():
    async def scenario():
        started = threading.Event()
        release = threading.Event()
        pool = OCREnginePool(
            lambda _i: StubEngine(started_event=started, release_event=release),
            workers=1,
            max_queued=1,
            queue_timeout_seconds=0.05,
        )
        await pool.start()
        try:
            first = asyncio.create_task(pool.recognize(IMAGE, 5.0))
            await _wait_for_event(started)
            wait_start = time.perf_counter()
            with pytest.raises(PoolSaturatedError):
                await pool.recognize(IMAGE, 5.0)
            assert time.perf_counter() - wait_start >= 0.04
            release.set()
            await first
            assert pool.stats["waiting"] == 0
        finally:
            await pool.close()

    asyncio.run(scenario())


def test_pool_timeout_releases_engine_after_background_completion():
    async def scenario():
        pool = OCREnginePool(
            lambda _i: StubEngine(delay=0.2),
            workers=1,
            max_queued=0,
            queue_timeout_seconds=1.0,
        )
        await pool.start()
        try:
            with pytest.raises(InferenceTimeoutError):
                await pool.recognize(IMAGE, timeout_seconds=0.03)
            assert pool.stats["active"] == 1
            await asyncio.sleep(0.3)
            assert pool.stats["active"] == 0
            result = await pool.recognize(IMAGE, timeout_seconds=1.0)
            assert result["confidence"] == 91.5
        finally:
            await pool.close()

    asyncio.run(scenario())


def test_pool_loading_failure_is_reported():
    def factory(_index):
        raise RuntimeError("model missing")

    pool = OCREnginePool(factory, workers=1)
    with pytest.raises(RuntimeError, match="Failed to load OCR engine pool"):
        asyncio.run(pool.start())


def test_pool_close_is_idempotent():
    async def scenario():
        pool = OCREnginePool(lambda _i: StubEngine(), workers=1)
        await pool.start()
        assert pool.ready is True
        await pool.close()
        await pool.close()
        assert pool.ready is False
        with pytest.raises(RuntimeError):
            await pool.recognize(IMAGE, 1.0)

    asyncio.run(scenario())
