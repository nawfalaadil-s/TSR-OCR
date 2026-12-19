import os
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import create_app
from config import Settings
from ocr_engine import OCREngine, ModelLoadError
from tests.helpers import ROOT, TEST_API_KEY


def test_engine_rejects_missing_model_directory(tmp_path):
    with pytest.raises(ModelLoadError, match="Missing OCR model file"):
        OCREngine(model_root=tmp_path)


def test_engine_reports_missing_model_root(tmp_path):
    missing = tmp_path / "does-not-exist"
    with pytest.raises(ModelLoadError):
        OCREngine(model_root=missing)


def test_app_startup_fails_when_model_cannot_load(tmp_path):
    settings = Settings(api_key=TEST_API_KEY, model_root=tmp_path, log_level="ERROR")
    app = create_app(settings)
    with pytest.raises(Exception):
        with TestClient(app):
            pass


def test_engine_loads_saved_model_and_accepts_grayscale():
    source_det = ROOT / "detection"
    source_rec = ROOT / "recognition"
    if not (source_det / "inference.json").is_file() or not (
        source_rec / "inference.json"
    ).is_file():
        pytest.skip("Trained model files are not present")

    import cv2

    image = cv2.imread(str(ROOT / "test.png"), cv2.IMREAD_COLOR)
    if image is None:
        pytest.skip("test.png is not present")

    engine = OCREngine(model_root=ROOT, det_threads=2, rec_threads=2)
    color_result = engine.recognize_page(image)
    gray_result = engine.recognize_page(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    assert color_result["lines"]
    assert gray_result["lines"]
    assert gray_result["text"]
    assert any("\u0b80" <= char <= "\u0bff" for char in color_result["text"])
    assert any("\u0b80" <= char <= "\u0bff" for char in gray_result["text"])
