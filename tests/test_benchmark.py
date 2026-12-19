import json
import subprocess

import cv2
import numpy as np
import pytest

from benchmark import (
    _collect_images,
    character_error_rate,
    levenshtein_distance,
    run_benchmark,
    word_error_rate,
)
from tests.helpers import ROOT, StubEngine


@pytest.fixture
def image_file(tmp_path):
    image = np.full((32, 96, 3), 255, dtype=np.uint8)
    cv2.putText(image, "hello", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    path = tmp_path / "sample.png"
    assert cv2.imwrite(str(path), image)
    return path


def test_levenshtein_distance():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance("abc", "") == 3
    assert levenshtein_distance("same", "same") == 0


def test_character_error_rate():
    assert character_error_rate("same", "same") == 0.0
    assert character_error_rate("kitten", "sitting") == 0.5
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("", "abc") == 1.0


def test_word_error_rate():
    assert word_error_rate("the quick brown fox", "the quick brown fox") == 0.0
    assert word_error_rate("the quick brown fox", "the quick blue fox") == 0.25
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "word") == 1.0


def test_run_benchmark_summary_without_ground_truth(image_file):
    engine = StubEngine()
    summary = run_benchmark(engine, [image_file], det_threads=2, rec_threads=2)
    assert summary["images_total"] == 1
    assert summary["images_succeeded"] == 1
    assert summary["images_failed"] == 0
    assert summary["failure_rate"] == 0.0
    assert summary["characters_recognized"]["total"] == len("stub text\nsecond line")
    assert summary["line_count"]["total"] == 2
    assert summary["processing_time_seconds"]["mean"] >= 0
    assert summary["accuracy"]["evaluated_images"] == 0
    assert summary["accuracy"]["cer_mean"] is None
    assert summary["accuracy"]["wer_mean"] is None
    assert "resources" in summary
    assert summary["results"][0]["ok"] is True
    assert "text" not in summary["results"][0]


def test_run_benchmark_computes_metrics_with_ground_truth(image_file):
    engine = StubEngine()
    truth = image_file.with_suffix(".txt")
    truth.write_text("stub txet\nsecond line", encoding="utf-8")
    summary = run_benchmark(engine, [image_file], repeats=2)
    result = summary["results"][0]
    assert result["repeats"] == 2
    assert len(result["elapsed_seconds"]) == 2
    assert summary["accuracy"]["evaluated_images"] == 1
    assert result["cer"] > 0
    assert result["wer"] > 0
    assert summary["accuracy"]["cer_mean"] == result["cer"]


def test_run_benchmark_counts_failures(tmp_path, image_file):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    engine = StubEngine()
    summary = run_benchmark(engine, [image_file, bad])
    assert summary["images_total"] == 2
    assert summary["images_succeeded"] == 1
    assert summary["images_failed"] == 1
    assert summary["failure_rate"] == 0.5
    failed = [item for item in summary["results"] if not item["ok"]][0]
    assert failed["error_type"] == "ValueError"
    assert failed["error"]


def test_run_benchmark_includes_text_only_when_requested(image_file):
    engine = StubEngine()
    summary = run_benchmark(engine, [image_file], include_text=True)
    assert summary["results"][0]["text"] == "stub text\nsecond line"


def test_collect_images_from_directory(tmp_path, image_file):
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    collected = _collect_images([str(tmp_path)])
    assert collected == [image_file]


def test_benchmark_cli_rejects_missing_input():
    with pytest.raises(SystemExit):
        from benchmark import main

        main(["missing-file.png"])
