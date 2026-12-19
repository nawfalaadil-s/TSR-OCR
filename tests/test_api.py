import io
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from config import Settings
from observability import JsonFormatter
from tests.helpers import (
    TEST_API_KEY,
    StubEngine,
    stub_pool_factory,
)


def _assert_error_envelope(response, status_code, code):
    assert response.status_code == status_code
    data = response.json()
    assert data["success"] is False
    assert data["error"]["code"] == code
    assert isinstance(data["error"]["message"], str) and data["error"]["message"]
    assert "detail" in data
    assert data["request_id"]
    assert response.headers["x-request-id"] == data["request_id"]
    return data


def test_health_returns_ok(stub_client):
    response = stub_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data == {
        "status": "ok",
        "model": "TSR OCR V2",
        "version": "2.0.0",
        "ocr_ready": True,
    }
    assert response.headers["x-request-id"]


def test_valid_api_key_returns_expected_json(stub_client, sample_png_bytes):
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
        files={"file": ("page.png", sample_png_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["text"] == "stub text\nsecond line"
    assert isinstance(data["confidence"], (int, float))
    assert isinstance(data["elapsed_seconds"], (int, float))
    assert data["elapsed_seconds"] >= 0
    assert data["model"] == "TSR OCR V2"
    assert data["model_version"] == "2.0.0"
    assert data["request_id"] == response.headers["x-request-id"]
    assert isinstance(data["lines"], list) and len(data["lines"]) == 2
    for line in data["lines"]:
        assert isinstance(line["text"], str)
        assert isinstance(line["confidence"], (int, float))
        box = line["box"]
        assert len(box) == 4
        assert all(len(point) == 2 for point in box)
        assert all(isinstance(value, (int, float)) for point in box for value in point)
    assert TEST_API_KEY not in response.text


@pytest.mark.parametrize(
    "headers",
    [{}, {"x-api-key": "wrong-api-key"}, {"x-api-key": ""}],
    ids=["missing", "invalid", "empty"],
)
def test_invalid_or_missing_api_key_is_rejected(
    stub_client, sample_png_bytes, headers
):
    response = stub_client.post(
        "/ocr",
        headers=headers,
        files={"file": ("page.png", sample_png_bytes, "image/png")},
    )
    data = _assert_error_envelope(response, 401, "invalid_api_key")
    assert data["detail"] == "Invalid API key"
    assert "text" not in data
    assert TEST_API_KEY not in response.text


def test_missing_server_api_key_fails_closed(sample_png_bytes):
    settings = Settings(api_key=None, log_level="INFO")
    app = create_app(settings, pool_factory=stub_pool_factory())
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "unavailable"
        assert health.json()["ocr_ready"] is True
        response = client.post(
            "/ocr",
            headers={"x-api-key": "any-key"},
            files={"file": ("page.png", sample_png_bytes, "image/png")},
        )
        data = _assert_error_envelope(response, 503, "auth_not_configured")
        assert "text" not in data


def test_invalid_image_returns_400(stub_client):
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
        files={"file": ("bad.png", b"this is not an image", "image/png")},
    )
    data = _assert_error_envelope(response, 400, "invalid_image")
    assert data["detail"] == "Invalid image"


def test_empty_file_returns_400(stub_client):
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
        files={"file": ("empty.png", b"", "image/png")},
    )
    data = _assert_error_envelope(response, 400, "empty_file")
    assert data["detail"] == "Empty file"


def test_unsupported_image_format_returns_415(stub_client):
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color=(255, 255, 255)).save(buffer, format="GIF")
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
        files={"file": ("animation.gif", buffer.getvalue(), "image/gif")},
    )
    _assert_error_envelope(response, 415, "unsupported_image_format")


def test_oversized_upload_returns_413(sample_png_bytes):
    settings = Settings(
        api_key=TEST_API_KEY,
        max_upload_bytes=512,
        log_level="INFO",
    )
    app = create_app(settings, pool_factory=stub_pool_factory())
    with TestClient(app) as client:
        response = client.post(
            "/ocr",
            headers={"x-api-key": TEST_API_KEY},
            files={"file": ("big.png", b"x" * 1024, "image/png")},
        )
        data = _assert_error_envelope(response, 413, "file_too_large")
        assert "512" in data["detail"]


def test_oversized_pixels_returns_413(sample_png_bytes):
    settings = Settings(
        api_key=TEST_API_KEY,
        max_image_pixels=100,
        log_level="INFO",
    )
    app = create_app(settings, pool_factory=stub_pool_factory())
    with TestClient(app) as client:
        response = client.post(
            "/ocr",
            headers={"x-api-key": TEST_API_KEY},
            files={"file": ("page.png", sample_png_bytes, "image/png")},
        )
        data = _assert_error_envelope(response, 413, "image_too_large")
        assert data["detail"] == "Image exceeds pixel limit"


def test_oversized_dimension_returns_413(sample_png_bytes):
    settings = Settings(
        api_key=TEST_API_KEY,
        max_image_dimension=32,
        log_level="INFO",
    )
    app = create_app(settings, pool_factory=stub_pool_factory())
    with TestClient(app) as client:
        response = client.post(
            "/ocr",
            headers={"x-api-key": TEST_API_KEY},
            files={"file": ("page.png", sample_png_bytes, "image/png")},
        )
        _assert_error_envelope(response, 413, "image_too_large")


def test_missing_file_field_returns_422_validation_error(stub_client):
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
    )
    data = _assert_error_envelope(response, 422, "validation_error")
    assert isinstance(data["detail"], list)
    assert data["detail"][0]["loc"][-1] == "file"


def test_request_id_is_echoed_when_valid(stub_client, sample_png_bytes):
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY, "X-Request-ID": "req-abc_123"},
        files={"file": ("page.png", sample_png_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-abc_123"
    assert response.json()["request_id"] == "req-abc_123"


def test_invalid_request_id_is_replaced(stub_client, sample_png_bytes):
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY, "X-Request-ID": "bad id!"},
        files={"file": ("page.png", sample_png_bytes, "image/png")},
    )
    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    assert request_id != "bad id!"
    assert re.fullmatch(r"[0-9a-f]{32}", request_id)
    assert response.json()["request_id"] == request_id


def test_internal_errors_are_generic_and_do_not_leak_details(sample_png_bytes):
    def factory(_index):
        return StubEngine(error=RuntimeError("secret internal stack detail"))

    settings = Settings(
        api_key=TEST_API_KEY,
        engine_workers=1,
        max_queued_requests=1,
        log_level="ERROR",
    )
    app = create_app(settings, pool_factory=stub_pool_factory(factory))
    with TestClient(app) as client:
        response = client.post(
            "/ocr",
            headers={"x-api-key": TEST_API_KEY},
            files={"file": ("page.png", sample_png_bytes, "image/png")},
        )
        data = _assert_error_envelope(response, 500, "internal_error")
        assert data["detail"] == "Internal server error"
        assert "secret internal stack detail" not in response.text


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(self.format(record))


def test_logs_do_not_contain_api_keys_or_recognized_text(stub_client, sample_png_bytes):
    capture = _CaptureHandler()
    capture.setFormatter(JsonFormatter())
    logger = logging.getLogger("tsr_ocr")
    logger.addHandler(capture)
    try:
        response = stub_client.post(
            "/ocr",
            headers={"x-api-key": TEST_API_KEY},
            files={"file": ("page.png", sample_png_bytes, "image/png")},
        )
        assert response.status_code == 200

        failed = stub_client.post(
            "/ocr",
            headers={"x-api-key": "wrong-secret-key"},
            files={"file": ("page.png", sample_png_bytes, "image/png")},
        )
        assert failed.status_code == 401
    finally:
        logger.removeHandler(capture)

    output = "\n".join(capture.messages)
    assert TEST_API_KEY not in output
    assert "wrong-secret-key" not in output
    assert "stub text" not in output
    assert '"message": "http_request"' in output
    assert '"message": "ocr_auth_failed"' in output


def test_concurrent_requests_are_safe_and_queued(sample_png_bytes):
    engines = []

    def factory(_index):
        engine = StubEngine(delay=0.12)
        engines.append(engine)
        return engine

    settings = Settings(
        api_key=TEST_API_KEY,
        engine_workers=1,
        max_queued_requests=4,
        queue_timeout_seconds=2.0,
        inference_timeout_seconds=5.0,
        log_level="WARNING",
    )
    app = create_app(settings, pool_factory=stub_pool_factory(factory))
    with TestClient(app) as client:

        def call(_):
            return client.post(
                "/ocr",
                headers={"x-api-key": TEST_API_KEY},
                files={"file": ("page.png", sample_png_bytes, "image/png")},
            )

        with ThreadPoolExecutor(max_workers=3) as executor:
            responses = list(executor.map(call, range(3)))

    assert [response.status_code for response in responses] == [200, 200, 200]
    request_ids = {response.json()["request_id"] for response in responses}
    assert len(request_ids) == 3
    assert len(engines) == 1
    assert engines[0].calls == 3
    assert engines[0].max_active == 1


def test_service_busy_returns_503(sample_png_bytes):
    started = threading.Event()
    release = threading.Event()
    engines = []

    def factory(_index):
        engine = StubEngine(started_event=started, release_event=release)
        engines.append(engine)
        return engine

    settings = Settings(
        api_key=TEST_API_KEY,
        engine_workers=1,
        max_queued_requests=0,
        queue_timeout_seconds=1.0,
        inference_timeout_seconds=5.0,
        log_level="WARNING",
    )
    app = create_app(settings, pool_factory=stub_pool_factory(factory))
    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first_future = executor.submit(
                client.post,
                "/ocr",
                headers={"x-api-key": TEST_API_KEY},
                files={"file": ("page.png", sample_png_bytes, "image/png")},
            )
            assert started.wait(timeout=5.0)
            second = client.post(
                "/ocr",
                headers={"x-api-key": TEST_API_KEY},
                files={"file": ("page.png", sample_png_bytes, "image/png")},
            )
            _assert_error_envelope(second, 503, "service_busy")
            assert second.headers.get("retry-after") == "1"
            release.set()
            first = first_future.result(timeout=10.0)
        assert first.status_code == 200


def test_inference_timeout_returns_504(sample_png_bytes):
    def factory(_index):
        return StubEngine(delay=0.25)

    settings = Settings(
        api_key=TEST_API_KEY,
        engine_workers=1,
        max_queued_requests=1,
        queue_timeout_seconds=1.0,
        inference_timeout_seconds=0.05,
        log_level="WARNING",
    )
    app = create_app(settings, pool_factory=stub_pool_factory(factory))
    with TestClient(app) as client:
        response = client.post(
            "/ocr",
            headers={"x-api-key": TEST_API_KEY},
            files={"file": ("page.png", sample_png_bytes, "image/png")},
        )
        _assert_error_envelope(response, 504, "inference_timeout")
        time.sleep(0.35)
        assert app.state.pool.stats["active"] == 0


def test_validation_errors_do_not_echo_request_content(stub_client):
    response = stub_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
        data={"unexpected": "sensitive-content"},
    )
    data = _assert_error_envelope(response, 422, "validation_error")
    assert "sensitive-content" not in response.text
    assert all(set(item) == {"loc", "msg", "type"} for item in data["detail"])


def test_unknown_route_returns_consistent_error(stub_client):
    response = stub_client.get("/missing")
    _assert_error_envelope(response, 404, "not_found")
