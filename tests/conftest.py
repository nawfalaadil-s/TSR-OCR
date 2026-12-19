import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import create_app
from config import Settings
from tests.helpers import TEST_API_KEY, stub_pool_factory


@pytest.fixture
def api_settings():
    return Settings(
        api_key=TEST_API_KEY,
        engine_workers=1,
        max_queued_requests=2,
        queue_timeout_seconds=1.0,
        inference_timeout_seconds=5.0,
        log_level="INFO",
    )


@pytest.fixture
def stub_client(api_settings):
    app = create_app(api_settings, pool_factory=stub_pool_factory())
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def sample_png_bytes():
    image = np.full((64, 128, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (8, 8), (120, 56), (0, 0, 0), 2)
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()
