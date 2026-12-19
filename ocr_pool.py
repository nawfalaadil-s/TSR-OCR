import asyncio
from concurrent.futures import ThreadPoolExecutor

from ocr_engine import OCREngine


class PoolSaturatedError(RuntimeError):
    pass


class InferenceTimeoutError(TimeoutError):
    pass


class OCREnginePool:
    def __init__(
        self,
        engine_factory,
        workers=1,
        max_queued=4,
        queue_timeout_seconds=20.0,
    ):
        if workers < 1:
            raise ValueError("workers must be >= 1")
        if max_queued < 0:
            raise ValueError("max_queued must be >= 0")
        if queue_timeout_seconds <= 0:
            raise ValueError("queue_timeout_seconds must be > 0")
        self._engine_factory = engine_factory
        self._workers = workers
        self._max_queued = max_queued
        self._queue_timeout = float(queue_timeout_seconds)
        self._engines = []
        self._queue = None
        self._executor = None
        self._waiting = 0
        self._active = 0
        self._ready = False
        self._closed = False

    @classmethod
    def from_settings(cls, settings):
        def factory(_index):
            return OCREngine(
                model_root=settings.model_root,
                det_threads=settings.det_threads,
                rec_threads=settings.rec_threads,
            )

        return cls(
            factory,
            workers=settings.engine_workers,
            max_queued=settings.max_queued_requests,
            queue_timeout_seconds=settings.queue_timeout_seconds,
        )

    @property
    def ready(self):
        return self._ready and not self._closed and self._queue is not None

    @property
    def stats(self):
        return {
            "workers": self._workers,
            "active": self._active,
            "waiting": self._waiting,
            "max_queued": self._max_queued,
        }

    def _load_engines(self):
        engines = []
        try:
            for index in range(self._workers):
                engines.append(self._engine_factory(index))
        except Exception as exc:
            raise RuntimeError(f"Failed to load OCR engine pool: {exc}") from exc
        return engines

    async def start(self):
        if self._queue is not None:
            return
        loop = asyncio.get_running_loop()
        engines = await loop.run_in_executor(None, self._load_engines)
        queue = asyncio.Queue()
        for engine in engines:
            queue.put_nowait(engine)
        self._engines = engines
        self._queue = queue
        self._executor = ThreadPoolExecutor(
            max_workers=len(engines), thread_name_prefix="ocr-infer"
        )
        self._ready = True

    async def close(self):
        self._closed = True
        self._ready = False
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        self._engines = []

    def _release(self, engine):
        self._active = max(0, self._active - 1)
        if self._queue is not None:
            self._queue.put_nowait(engine)

    async def recognize(self, image, timeout_seconds):
        if not self.ready or self._executor is None or self._queue is None:
            raise RuntimeError("OCR engine pool is not ready")
        engine = None
        if not self._queue.empty():
            try:
                engine = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                engine = None
        if engine is None:
            if self._waiting >= self._max_queued:
                raise PoolSaturatedError("OCR service is busy")
            self._waiting += 1
            try:
                engine = await asyncio.wait_for(
                    self._queue.get(), timeout=self._queue_timeout
                )
            except asyncio.TimeoutError as exc:
                raise PoolSaturatedError(
                    "Timed out waiting for an OCR worker"
                ) from exc
            finally:
                self._waiting -= 1
        self._active += 1
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self._executor, engine.recognize_page, image)
        try:
            result = await asyncio.wait_for(
                asyncio.shield(future), timeout=float(timeout_seconds)
            )
        except asyncio.TimeoutError as exc:
            future.add_done_callback(lambda _f, e=engine: self._release(e))
            raise InferenceTimeoutError("OCR inference timed out") from exc
        except BaseException:
            if future.done():
                self._release(engine)
            else:
                future.add_done_callback(lambda _f, e=engine: self._release(e))
            raise
        else:
            self._release(engine)
            return result
