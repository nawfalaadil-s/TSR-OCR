import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import create_app
from config import Settings
from tests.helpers import ROOT, TEST_API_KEY

pytestmark = pytest.mark.integration
SAMPLE_IMAGE = ROOT / "test.png"


def _assert_ocr_payload(data):
    assert data["success"] is True
    assert isinstance(data["text"], str)
    assert isinstance(data["confidence"], (int, float))
    assert isinstance(data["elapsed_seconds"], (int, float))
    assert data["elapsed_seconds"] >= 0
    assert data["model"] == "TSR OCR V2"
    assert data["model_version"] == "2.0.0"
    assert data["request_id"]
    assert isinstance(data["lines"], list)
    for line in data["lines"]:
        assert isinstance(line["text"], str)
        assert isinstance(line["confidence"], (int, float))
        assert len(line["box"]) == 4
        assert all(len(point) == 2 for point in line["box"])


@pytest.fixture(scope="module")
def real_client():
    if not SAMPLE_IMAGE.is_file():
        pytest.skip("test.png real sample document is not available")
    if not (ROOT / "detection" / "inference.pdiparams").is_file():
        pytest.skip("trained model files are not available")
    settings = Settings(
        api_key=TEST_API_KEY,
        model_root=ROOT,
        engine_workers=1,
        det_threads=2,
        rec_threads=2,
        inference_timeout_seconds=60.0,
        log_level="WARNING",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="module")
def page_result(real_client):
    response = real_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
        files={"file": ("test.png", SAMPLE_IMAGE.read_bytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_tamil_ocr_real_document(page_result):
    _assert_ocr_payload(page_result)
    text = page_result["text"]
    tamil_chars = sum(1 for char in text if "\u0b80" <= char <= "\u0bff")
    assert tamil_chars > 50
    assert len(text) > 100
    assert len(page_result["lines"]) > 3
    assert page_result["confidence"] > 0


def test_english_ocr_real_document_crop(real_client):
    image = cv2.imread(str(SAMPLE_IMAGE), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    crop = image[
        int(height * 0.93) : int(height * 0.995),
        int(width * 0.6) : int(width * 0.99),
    ]
    ok, buffer = cv2.imencode(".png", crop)
    assert ok
    response = real_client.post(
        "/ocr",
        headers={"x-api-key": TEST_API_KEY},
        files={"file": ("english_crop.png", buffer.tobytes(), "image/png")},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    _assert_ocr_payload(data)
    assert data["lines"]
    assert "CamScanner" in data["text"]


def test_mixed_tamil_english_ocr_real_document(page_result):
    _assert_ocr_payload(page_result)
    text = page_result["text"]
    has_tamil = any("\u0b80" <= char <= "\u0bff" for char in text)
    has_english = any(char.isascii() and char.isalpha() for char in text)
    assert has_tamil
    assert has_english
    assert "755" in text
