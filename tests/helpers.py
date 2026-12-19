import copy
import threading
import time
from pathlib import Path

from ocr_pool import OCREnginePool

ROOT = Path(__file__).resolve().parents[1]
TEST_API_KEY = "test-api-key-not-a-real-secret"

STUB_RESULT = {
    "text": "stub text\nsecond line",
    "confidence": 91.5,
    "lines": [
        {
            "text": "stub text",
            "confidence": 90.0,
            "box": [[1.0, 2.0], [30.0, 2.0], [30.0, 12.0], [1.0, 12.0]],
        },
        {
            "text": "second line",
            "confidence": 93.0,
            "box": [[1.0, 14.0], [40.0, 14.0], [40.0, 24.0], [1.0, 24.0]],
        },
    ],
}


class ConcurrencyTracker:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0


class StubEngine:
    def __init__(
        self,
        delay=0.0,
        result=None,
        error=None,
        started_event=None,
        release_event=None,
        tracker=None,
    ):
        self.delay = delay
        self.result = result or STUB_RESULT
        self.error = error
        self.started_event = started_event
        self.release_event = release_event
        self.tracker = tracker
        self._lock = threading.Lock()
        self.calls = 0
        self.active = 0
        self.max_active = 0

    def recognize_page(self, image):
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        if self.tracker is not None:
            with self.tracker.lock:
                self.tracker.active += 1
                self.tracker.max_active = max(
                    self.tracker.max_active, self.tracker.active
                )
        try:
            if self.started_event is not None:
                self.started_event.set()
            if self.release_event is not None:
                self.release_event.wait(timeout=10)
            if self.delay:
                time.sleep(self.delay)
            if self.error is not None:
                raise self.error
            return copy.deepcopy(self.result)
        finally:
            with self._lock:
                self.active -= 1
            if self.tracker is not None:
                with self.tracker.lock:
                    self.tracker.active -= 1


def stub_pool_factory(engine_factory=None):
    def factory(settings):
        make_engine = engine_factory or (lambda _index: StubEngine())
        return OCREnginePool(
            make_engine,
            workers=settings.engine_workers,
            max_queued=settings.max_queued_requests,
            queue_timeout_seconds=settings.queue_timeout_seconds,
        )

    return factory
