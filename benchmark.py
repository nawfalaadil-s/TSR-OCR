#!/usr/bin/env python3
import argparse
import csv
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def levenshtein_distance(reference, hypothesis):
    if reference == hypothesis:
        return 0
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (ref_item != hyp_item)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def character_error_rate(reference, hypothesis):
    if not reference and not hypothesis:
        return 0.0
    if not reference:
        return 1.0
    return levenshtein_distance(reference, hypothesis) / len(reference)


def word_error_rate(reference, hypothesis):
    reference_words = reference.split()
    hypothesis_words = hypothesis.split()
    if not reference_words and not hypothesis_words:
        return 0.0
    if not reference_words:
        return 1.0
    return levenshtein_distance(reference_words, hypothesis_words) / len(reference_words)


def _rss_mb():
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)


def _system_memory_percent():
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.virtual_memory().percent, 2)


def _percentile(values, percentile):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile / 100 * len(ordered)) - 1))
    return ordered[index]


def _collect_images(inputs):
    images = []
    for raw in inputs:
        path = Path(raw)
        if path.is_dir():
            images.extend(
                sorted(
                    child
                    for child in path.rglob("*")
                    if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS
                )
            )
        elif path.is_file():
            images.append(path)
        else:
            raise FileNotFoundError(f"Input not found: {path}")
    return images


def _resolve_ground_truth(image_path, ground_truth_dir, ground_truth_file, total_images):
    if ground_truth_file and total_images == 1:
        candidate = Path(ground_truth_file)
        if candidate.is_file():
            return candidate
    if ground_truth_dir:
        candidate = Path(ground_truth_dir) / f"{image_path.stem}.txt"
    else:
        candidate = image_path.with_suffix(".txt")
    return candidate if candidate.is_file() else None


def _decode_image(image_path):
    import cv2
    import numpy as np

    data = np.fromfile(str(image_path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError("Empty image file")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image")
    return image


def run_benchmark(
    engine,
    image_paths,
    ground_truth_dir=None,
    ground_truth_file=None,
    repeats=1,
    include_text=False,
    det_threads=None,
    rec_threads=None,
    model_name="TSR OCR V2",
    model_version="2.0.0",
):
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    image_paths = [Path(p) for p in image_paths]
    results = []
    all_times = []
    total_cpu_seconds = 0.0
    peak_rss_mb = None
    peak_system_memory = None

    for image_path in image_paths:
        result = {
            "image": str(image_path),
            "ok": False,
            "repeats": repeats,
            "elapsed_seconds": [],
            "processing_time_seconds_mean": None,
            "cpu_seconds": None,
            "rss_mb": None,
            "characters": None,
            "lines": None,
            "confidence": None,
            "cer": None,
            "wer": None,
            "error_type": None,
            "error": None,
        }
        truth_path = _resolve_ground_truth(
            image_path, ground_truth_dir, ground_truth_file, len(image_paths)
        )
        reference = None
        if truth_path is not None:
            reference = truth_path.read_text(encoding="utf-8-sig").strip()
        try:
            image = _decode_image(image_path)
            run_times = []
            cpu_total = 0.0
            last_result = None
            for _ in range(repeats):
                cpu_start = time.process_time()
                start = time.perf_counter()
                last_result = engine.recognize_page(image)
                elapsed = time.perf_counter() - start
                cpu_delta = time.process_time() - cpu_start
                run_times.append(round(elapsed, 4))
                cpu_total += cpu_delta
                all_times.append(elapsed)
                rss = _rss_mb()
                if rss is not None:
                    peak_rss_mb = rss if peak_rss_mb is None else max(peak_rss_mb, rss)
                system_memory = _system_memory_percent()
                if system_memory is not None:
                    peak_system_memory = (
                        system_memory
                        if peak_system_memory is None
                        else max(peak_system_memory, system_memory)
                    )
            text = last_result.get("text", "") if last_result else ""
            lines = last_result.get("lines", []) if last_result else []
            total_cpu_seconds += cpu_total
            result.update(
                {
                    "ok": True,
                    "elapsed_seconds": run_times,
                    "processing_time_seconds_mean": round(statistics.mean(run_times), 4),
                    "cpu_seconds": round(cpu_total, 4),
                    "rss_mb": _rss_mb(),
                    "characters": len(text),
                    "lines": len(lines),
                    "confidence": float(last_result.get("confidence", 0.0))
                    if last_result
                    else None,
                }
            )
            if include_text:
                result["text"] = text
            if reference is not None:
                result["cer"] = round(
                    character_error_rate(reference, text.strip()), 6
                )
                result["wer"] = round(word_error_rate(reference, text.strip()), 6)
        except Exception as exc:
            result["error_type"] = type(exc).__name__
            result["error"] = str(exc)
        results.append(result)

    succeeded = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]
    evaluated = [
        r for r in results if r["ok"] and r["cer"] is not None and r["wer"] is not None
    ]
    return {
        "benchmark_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_name,
        "model_version": model_version,
        "engine": {
            "det_threads": det_threads,
            "rec_threads": rec_threads,
        },
        "images_total": len(results),
        "images_succeeded": len(succeeded),
        "images_failed": len(failed),
        "failure_rate": round(len(failed) / len(results), 6) if results else 0.0,
        "processing_time_seconds": {
            "count": len(all_times),
            "total": round(sum(all_times), 4),
            "mean": round(statistics.mean(all_times), 4) if all_times else None,
            "median": round(statistics.median(all_times), 4) if all_times else None,
            "p95": round(_percentile(all_times, 95), 4) if all_times else None,
            "min": round(min(all_times), 4) if all_times else None,
            "max": round(max(all_times), 4) if all_times else None,
        },
        "characters_recognized": {
            "total": sum(r["characters"] for r in succeeded),
            "mean": round(statistics.mean([r["characters"] for r in succeeded]), 2)
            if succeeded
            else None,
        },
        "line_count": {
            "total": sum(r["lines"] for r in succeeded),
            "mean": round(statistics.mean([r["lines"] for r in succeeded]), 2)
            if succeeded
            else None,
        },
        "accuracy": {
            "evaluated_images": len(evaluated),
            "cer_mean": round(
                statistics.mean([r["cer"] for r in evaluated]), 6
            )
            if evaluated
            else None,
            "wer_mean": round(
                statistics.mean([r["wer"] for r in evaluated]), 6
            )
            if evaluated
            else None,
            "note": (
                "CER and WER are only computed for images that have a UTF-8 "
                "ground-truth .txt file. Small sample results are not a "
                "representative held-out accuracy evaluation."
            ),
        },
        "resources": {
            "process_cpu_seconds_total": round(total_cpu_seconds, 4),
            "peak_rss_mb": peak_rss_mb,
            "system_memory_percent_peak": peak_system_memory,
        },
        "results": results,
    }


def _write_csv(summary, path):
    path = Path(path)
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Image",
                "OK",
                "Repeats",
                "Mean_Processing_Seconds",
                "CPU_Seconds",
                "Characters",
                "Lines",
                "Confidence",
                "CER",
                "WER",
                "Error",
            ]
        )
        for item in summary["results"]:
            writer.writerow(
                [
                    item["image"],
                    item["ok"],
                    item["repeats"],
                    item["processing_time_seconds_mean"],
                    item["cpu_seconds"],
                    item["characters"],
                    item["lines"],
                    item["confidence"],
                    item["cer"],
                    item["wer"],
                    item["error"] or "",
                ]
            )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Benchmark the TSR OCR V2 inference pipeline."
    )
    parser.add_argument("images", nargs="+", help="Image files or directories")
    parser.add_argument("--ground-truth-dir", help="Directory containing <stem>.txt files")
    parser.add_argument(
        "--ground-truth-file", help="Ground-truth file when benchmarking one image"
    )
    parser.add_argument("--repeats", type=int, default=1, help="Runs per image")
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Include recognized text in results (may contain sensitive content)",
    )
    parser.add_argument("--model-root", help="Override model directory")
    parser.add_argument("--det-threads", type=int)
    parser.add_argument("--rec-threads", type=int)
    parser.add_argument("--json-out", help="Write JSON results to this path")
    parser.add_argument("--csv-out", help="Write per-image CSV results to this path")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    from config import Settings
    from ocr_engine import OCREngine

    settings = Settings.from_env()
    model_root = args.model_root or settings.model_root
    det_threads = args.det_threads or settings.det_threads
    rec_threads = args.rec_threads or settings.rec_threads
    try:
        image_paths = _collect_images(args.images)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc))
    if not image_paths:
        raise SystemExit("No images found")

    engine = OCREngine(
        model_root=model_root, det_threads=det_threads, rec_threads=rec_threads
    )
    summary = run_benchmark(
        engine,
        image_paths,
        ground_truth_dir=args.ground_truth_dir,
        ground_truth_file=args.ground_truth_file,
        repeats=args.repeats,
        include_text=args.include_text,
        det_threads=det_threads,
        rec_threads=rec_threads,
        model_name=settings.model_name,
        model_version=settings.model_version,
    )
    if args.json_out:
        out_path = Path(args.json_out)
        if out_path.parent != Path(""):
            out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if args.csv_out:
        _write_csv(summary, args.csv_out)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["images_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
