# TSR OCR V2

CPU-based Tamil and English OCR microservice for TSR document verification.

- **Model architecture:** PaddleOCR PP-OCRv5 detection + fine-tuned V2 recognition
- **Languages:** Tamil and English (including digits and punctuation in the recognition dictionary)
- **Runtime:** PaddlePaddle CPU, Python 3.13, FastAPI/Uvicorn
- **Model assets:** approximately 13 MB (`detection/`, `recognition/`, `ppocrv5_ta_dict.txt`)
- **Model version:** `2.0.0`

## What this service provides

- `POST /ocr`: authenticated multipart image upload, returns extracted text, per-line text/confidence/bounding boxes, and page confidence.
- `GET /health`: readiness probe that returns `200` only when the OCR model is loaded and `OCR_API_KEY` is configured.
- Fail-closed API key authentication (`x-api-key`), image format/size/pixel validation, bounded inference queue with queue/inference timeouts.
- Structured JSON application logs with request IDs, no API keys and no recognized document text in logs.
- Non-root Docker image (uid/gid `10001`), `tini` init, built-in `HEALTHCHECK`, and cloud `PORT` binding support.
- Automated unit/API/integration tests, benchmark CLI, CI workflow, and Render Blueprint.

The original `/ocr` response fields (`text`, `confidence`, `lines`, `elapsed_seconds`) are preserved. The service now also returns `success`, `model_version`, and `request_id`, and reports the model name consistently as `TSR OCR V2`.

## Architecture

```text
TSR VERIFY backend (or other trusted server)
        |
        | HTTPS, multipart file, x-api-key header, optional X-Request-ID
        v
FastAPI application (one Uvicorn process per container)
  |- request middleware: request ID, size pre-check, access log
  |- auth: constant-time API key check (503 if server key not configured, 401 if invalid)
  |- validation: multipart field check, byte limit, Pillow header checks, OpenCV decode
  |- OCREnginePool: bounded queue + worker thread(s), queue/inference timeouts
  |     `- OCREngine: PP-OCRv5 detection + V2 recognition (Paddle Inference CPU)
  `- JSON response / structured error envelope
```

- The model is loaded once during application startup. Missing or unreadable model files fail startup with `ModelLoadError` rather than failing per request.
- One Uvicorn process owns one `OCREnginePool`. Defaults: `OCR_ENGINE_WORKERS=1`, `OCR_MAX_QUEUED_REQUESTS=4`.
- The service is stateless (no database, no document storage). Each replica has an independent in-memory queue. Scale horizontally with additional replicas; increase workers only if the instance has enough CPU and RAM.
- The container runs as non-root user `ocr` (uid/gid `10001`).

## OCR pipeline

1. **Request validation**
   - Requires multipart field `file` and header `x-api-key`.
   - Rejects files larger than `OCR_MAX_UPLOAD_BYTES` (20 MiB default) and images above `OCR_MAX_IMAGE_PIXELS` (25,000,000) or `OCR_MAX_IMAGE_DIMENSION` (20,000).
   - Allowed image formats: PNG, JPEG, WEBP, BMP, TIFF. Pillow validates the image header and guards decompression bombs before OpenCV decodes it.
2. **Detection**
   - PP-OCRv5 detection predictor runs on CPU at a long-side target of about 960 px (dimensions rounded to multiples of 32).
   - Probability map thresholding, contour extraction, polygon expansion and filtering produce text region polygons.
   - Boxes are ordered by visual rows, then left to right within a row.
3. **Crop and recognition**
   - Perspective-warp each box, with 90-degree rotation for tall regions.
   - Recognition predictor resizes crops to height 48 px (max width 320 px) and performs greedy CTC decoding using the recognition character dictionary.
   - Line confidence is the mean CTC peak probability (0-100 scale); page confidence is the mean of line confidences (0.0 if no text lines).
4. **Response**
   - `text` joins non-empty recognized lines with `\n`.
   - `lines` contains `{"text", "confidence", "box"}` where `box` is four `[x, y]` points in source-image pixel coordinates.

## Installation

Requires Python 3.13 (tested with 3.13.1).

### Local development

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install runtime dependencies:

```bash
python -m pip install -r requirements.txt
```

Install test/benchmark dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Runtime model files must remain present:

- `detection/inference.json`, `detection/inference.pdiparams`, `detection/inference.yml`
- `recognition/inference.json`, `recognition/inference.pdiparams`, `recognition/inference.yml`
- `ppocrv5_ta_dict.txt`

When running natively on a minimal Debian/Ubuntu system, install `libglib2.0-0` and `libgomp1` (the Docker image already includes them). `requirements.txt` uses `opencv-python-headless` and pinned dependency versions.

## Local execution

### Standalone OCR CLI

```bash
python ocr_engine.py test.png
```

Prints a JSON object with `text`, `confidence`, `lines`, and `elapsed_seconds`.

### Start the API

PowerShell:

```powershell
$env:OCR_API_KEY = "local-test-key"
$env:OCR_DOCS_ENABLED = "true"
python -m uvicorn app:app --host 127.0.0.1 --port 8001
```

Linux/macOS:

```bash
export OCR_API_KEY="local-test-key"
export OCR_DOCS_ENABLED="true"
python -m uvicorn app:app --host 127.0.0.1 --port 8001
```

Alternatively, `python app.py` starts the app using `HOST` (default `127.0.0.1`) and `PORT` (default `8001`).

Check health:

```bash
curl http://127.0.0.1:8001/health
```

Swagger UI is available at `http://127.0.0.1:8001/docs` when `OCR_DOCS_ENABLED=true`.

If `OCR_API_KEY` is unset, the service fails closed: `/health` returns `503` and `/ocr` rejects requests with `503 auth_not_configured`.

### Environment variables

Copy `.env.example` as a reference (the application reads process environment variables; Docker/Render inject them directly).

| Variable | Default | Description |
| --- | --- | --- |
| `OCR_API_KEY` | unset | Required server-side API key for `/ocr`. Use a long random secret. Missing value makes the service report unhealthy and reject OCR requests. |
| `OCR_MODEL_ROOT` | application directory | Directory containing `detection/` and `recognition/`. |
| `OCR_MAX_UPLOAD_BYTES` | `20971520` (20 MiB) | Maximum uploaded image size. |
| `OCR_MAX_IMAGE_PIXELS` | `25000000` | Maximum image pixel count (width x height). |
| `OCR_MAX_IMAGE_DIMENSION` | `20000` | Maximum image width or height in pixels. |
| `OCR_ENGINE_WORKERS` | `1` | Number of OCR engine instances in the pool (1-16). Each adds memory and CPU usage. |
| `OCR_MAX_QUEUED_REQUESTS` | `4` | Maximum requests waiting for a worker (0-100). Excess requests get `503 service_busy`. |
| `OCR_QUEUE_TIMEOUT_SECONDS` | `20` | Maximum wait in queue before returning `503 service_busy`. |
| `OCR_INFERENCE_TIMEOUT_SECONDS` | `60` | Maximum time waiting for inference result before returning `504 inference_timeout`. |
| `OCR_DET_THREADS` | `2` | CPU threads for the detection predictor (1-64). |
| `OCR_REC_THREADS` | `2` | CPU threads for the recognition predictor (1-64). |
| `OCR_DOCS_ENABLED` | `true` | Enables `/docs`, `/redoc`, `/openapi.json`. Set to `false` in production. |
| `OCR_CORS_ORIGINS` | empty | Comma-separated allowed browser origins. Leave empty for server-to-server use. |
| `OCR_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. |
| `HOST` | `127.0.0.1` | Host used by `python app.py`. Containers bind `0.0.0.0`. |
| `PORT` | `8001` | Port used by `python app.py` and the container command. Render injects `PORT` (`10000` by default). |

Docker and Render-specific notes:

- The container entrypoint runs Uvicorn with `--host 0.0.0.0 --port ${PORT:-8001}`.
- `render.yaml` sets `OCR_DOCS_ENABLED=false`, `OCR_API_KEY` as a dashboard prompt (`sync: false`), and sensible defaults for workers/timeouts.

## Docker execution

Build:

```bash
docker build -t tsr-ocr-v2:local .
```

Run with the default container port `8001`:

```bash
docker run --rm -p 8001:8001 \
  -e OCR_API_KEY="replace-with-a-long-random-key" \
  -e OCR_DOCS_ENABLED=false \
  tsr-ocr-v2:local
```

Run with a custom `PORT` (for example, Render-style `PORT=10000`):

```bash
docker run --rm -p 10000:10000 \
  -e PORT=10000 \
  -e OCR_API_KEY="replace-with-a-long-random-key" \
  -e OCR_DOCS_ENABLED=false \
  tsr-ocr-v2:local
```

Health check from the host:

```bash
curl http://127.0.0.1:10000/health
```

The image includes a `HEALTHCHECK` that calls `python healthcheck.py` against `http://127.0.0.1:${PORT:-8001}/health` every 30 seconds. The runtime image excludes tests, benchmarks, sample outputs, evaluation reports, `test.png`, and training configuration.

To run the tests against the codebase (not inside the slim runtime image):

```bash
python -m pytest -q
```

## API documentation

### `GET /health`

No authentication required. Returns `200` when the engine is loaded and `OCR_API_KEY` is configured; otherwise `503` with `status: "unavailable"`.

```json
{
  "status": "ok",
  "model": "TSR OCR V2",
  "version": "2.0.0",
  "ocr_ready": true
}
```

### `POST /ocr`

- **Headers:** `x-api-key: <OCR_API_KEY>` (required); optional `X-Request-ID` (echoed back if it matches `^[A-Za-z0-9._-]{1,64}$`, otherwise a new ID is generated).
- **Body:** `multipart/form-data` with `file` containing the image.
- **Response headers:** `X-Request-ID`, `X-Content-Type-Options: nosniff`.
- **Timeout/busy responses:** `503 service_busy` includes `Retry-After: 1`.

Example request:

```bash
curl -X POST http://127.0.0.1:8001/ocr \
  -H "x-api-key: local-test-key" \
  -F "file=@test.png;type=image/png"
```

Example success response (illustrative shortened values):

```json
{
  "success": true,
  "text": "line one\nline two",
  "confidence": 87.07,
  "lines": [
    {
      "text": "line one",
      "confidence": 91.5,
      "box": [[12, 10], [420, 10], [420, 34], [12, 34]]
    },
    {
      "text": "line two",
      "confidence": 82.64,
      "box": [[12, 40], [398, 40], [398, 62], [12, 62]]
    }
  ],
  "elapsed_seconds": 1.85,
  "model": "TSR OCR V2",
  "model_version": "2.0.0",
  "request_id": "3f2c9d1e8b4a4a7fb3c0d1e2f3a4b5c6"
}
```

Notes:

- `confidence` is the mean of line confidence scores on a 0-100 scale. It is model confidence, **not** measured OCR accuracy.
- `lines` preserves the original line order; empty recognized lines are omitted.
- Coordinates are in the source image coordinate system.

Error responses use one envelope:

```json
{
  "success": false,
  "detail": "Invalid API key",
  "error": {
    "code": "invalid_api_key",
    "message": "Invalid API key"
  },
  "request_id": "3f2c9d1e8b4a4a7fb3c0d1e2f3a4b5c6"
}
```

Error codes and statuses:

| Status | `error.code` | Meaning |
| --- | --- | --- |
| `400` | `empty_file`, `invalid_image` | Empty upload or image cannot be decoded. |
| `401` | `invalid_api_key` | Missing, empty, or incorrect `x-api-key`. |
| `413` | `file_too_large`, `image_too_large` | Upload exceeds byte limit or image exceeds pixel/dimension limits. |
| `415` | `unsupported_image_format` | Image format is not PNG/JPEG/WEBP/BMP/TIFF. |
| `422` | `validation_error` | Multipart request validation failed (for example, missing `file` field). |
| `503` | `auth_not_configured` | Server `OCR_API_KEY` is not set. |
| `503` | `not_ready` | OCR engine is not loaded/available. |
| `503` | `service_busy` | Worker queue is full or queue wait timed out (`Retry-After: 1`). |
| `504` | `inference_timeout` | Inference did not finish within the configured timeout. |
| `500` | `internal_error` | Unexpected error; details are logged server-side and not returned to the client. |

## TSR VERIFY backend integration

Call the OCR service **server-to-server** over HTTPS. Never expose `OCR_API_KEY` in browser or mobile clients.

Configure the TSR VERIFY backend with environment variables:

```text
OCR_API_URL=https://<your-ocr-service-host>
OCR_API_KEY=<same long random key configured on the OCR service>
```

Example Python client for the TSR VERIFY backend (using `httpx`):

```python
import os

import httpx

OCR_API_URL = os.environ["OCR_API_URL"].rstrip("/")
OCR_API_KEY = os.environ["OCR_API_KEY"]


async def extract_document_text(image_bytes: bytes, filename: str = "document.png") -> dict:
    headers = {"x-api-key": OCR_API_KEY}
    files = {"file": (filename, image_bytes, "image/png")}
    timeout = httpx.Timeout(60.0, connect=10.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            f"{OCR_API_URL}/ocr",
            headers=headers,
            files=files,
        )

    if response.status_code >= 400:
        try:
            body = response.json()
        except ValueError:
            body = {}
        code = body.get("error", {}).get("code", "unknown")
        request_id = body.get("request_id")
        raise RuntimeError(
            f"OCR request failed: status={response.status_code} "
            f"code={code} request_id={request_id}"
        )

    data = response.json()
    if not data.get("success"):
        raise RuntimeError(f"OCR response was not successful: {data.get('error')}")

    return {
        "text": data["text"],
        "confidence": data["confidence"],
        "lines": data["lines"],
        "elapsed_seconds": data.get("elapsed_seconds"),
        "model": data.get("model"),
        "model_version": data.get("model_version"),
        "request_id": data.get("request_id"),
    }
```

Integration guidance:

- Send the image as multipart field `file` with an appropriate content type (`image/png`, `image/jpeg`, etc.).
- Use a client timeout at least as large as `OCR_INFERENCE_TIMEOUT_SECONDS` (60 seconds default), with a shorter connect timeout.
- Retry only transient failures: `503 service_busy` (respect `Retry-After`), `504 inference_timeout`, and network errors, using bounded exponential backoff with jitter. Do not retry other `4xx` responses.
- Generate or forward `X-Request-ID` from TSR VERIFY so failures can be correlated in both services' logs.
- Treat `text` as untrusted data for downstream parsing; validate and sanitize before display or verification logic.
- Never log API keys, image bytes, or recognized document text in TSR VERIFY or in the OCR service. Never persist uploaded documents unless required by TSR VERIFY policy.
- Enforce an upload size limit in TSR VERIFY as well as in the OCR service.
- Rotate `OCR_API_KEY` by updating the OCR service and TSR VERIFY together; restart/redeploy both.

## Cloud deployment

A Render Blueprint is provided in `render.yaml` (`runtime: docker`, `healthCheckPath: /health`, `autoDeployTrigger: "off"`). Detailed steps, verification commands, and troubleshooting are in [DEPLOYMENT.md](DEPLOYMENT.md).

If an existing Render service was created with the native Python runtime, change its runtime to **Docker** (`./Dockerfile`) or create a new Blueprint; the native Python 3.11 runtime cannot install the pinned `numpy==2.5.5` requirement (Python ≥3.12 is required). Make sure the latest changes are committed and pushed before deploying, otherwise Render will build the old commit.

Summary of Render deployment:

1. Commit and push this repository to GitHub (not performed automatically).
2. In Render, create a new **Blueprint** and select this repository. Render reads `render.yaml`.
3. Provide `OCR_API_KEY` when prompted (`sync: false`). Use a long random value generated with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
4. Choose an instance with at least 1 GB RAM. Measured container RSS is roughly 330-360 MB for a single worker; 512 MB instances are tight for production concurrency.
5. Render injects `PORT` (default `10000`). The container binds `0.0.0.0:${PORT:-8001}` automatically.
6. Deploy manually (`autoDeployTrigger: "off"`). Verify `/health`, then `/ocr`, then set `OCR_API_URL` and `OCR_API_KEY` in TSR VERIFY.
7. `OCR_DOCS_ENABLED=false` is set in `render.yaml`; keep API docs disabled in production unless required.
8. `sync: false` values are prompted only during initial Blueprint creation; manage/rotate `OCR_API_KEY` manually in the Render service's Environment settings afterward.

Other container platforms (AWS ECS/App Runner, Azure Container Apps/Fly.io, Kubernetes) can run the same image. Requirements: Linux amd64 container, at least 1 GB RAM recommended, `PORT` environment variable respected, HTTPS termination at the platform/proxy, secret injection for `OCR_API_KEY`, and health check path `/health`.

## Testing

The test suite covers authentication (missing/invalid/configured key), fail-closed missing server key, image validation and limits, error envelopes, request IDs, health readiness, log redaction, model-load failure, bounded queue behavior, concurrent requests, busy/timeout handling, and real-model Tamil/English/mixed OCR integration using `test.png`.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Validated results in this workspace (2026-12-19):

- Clean virtual environment install from `requirements-dev.txt`: `pip check` reported no broken requirements.
- **45 passed** in 9.54 seconds on Python 3.13.1 (Windows), including real Tamil, English crop, and mixed-page integration tests.
- Real `test.png` OCR result in the Docker Linux container: HTTP `200`, 39 lines, 831 characters (681 Tamil characters), page confidence `87.07`, `TSR OCR V2` / `2.0.0`, with both `Scanned by CamScanner` and `755` present.
- Docker checks passed: image builds, container becomes healthy, `PORT=10000` and default `8001` work, uid is `10001(ocr)`, invalid/missing API keys return `401`, invalid image returns `400`, docs are disabled when configured, and logs do not contain the API key or recognized text.

No held-out accuracy benchmark was run because the training/evaluation dataset is not present in this repository. The CSV files under `evaluation_reports/` were not independently verified and must not be presented as production accuracy guarantees.

## Benchmarking

```bash
python benchmark.py test.png --repeats 2 --json-out benchmark_result.json
```

Useful options:

- `IMAGES...`: one or more image paths; directories are scanned recursively for supported image files.
- `--repeats N`: repeat inference per image (default `1`).
- `--ground-truth-dir DIR` or `--ground-truth-file FILE`: UTF-8 `.txt` ground truth matched by image stem to compute CER and WER.
- `--include-text`: include recognized text in the output (off by default to avoid writing document content; do not commit sensitive output).
- `--model-root`, `--det-threads`, `--rec-threads`: override model path and CPU thread counts.
- `--json-out PATH`, `--csv-out PATH`: write structured results outside the runtime image.
- Exit code is non-zero if any image fails to process.

Measured on this Windows development host using `test.png` (2 repeats, no ground truth):

| Metric | Result |
| --- | --- |
| Images succeeded / failed | 1 / 0 |
| Processing time mean (min-max) | 1.8465 s (1.8437-1.8494 s) |
| Lines | 39 |
| Characters | 831 |
| Page confidence | 87.07 |
| Peak RSS | 329.4 MB |
| CER / WER | not computed (no ground-truth file) |

The previous project notes recorded ~2.83 s for a single sample page on an Intel Core i3-10110U / 8 GB RAM machine; timings vary with CPU, load, and image complexity. Model confidence is not accuracy. Any CER/WER evaluation requires an appropriately sized, representative, UTF-8 ground-truth dataset.

## Limitations

- Accuracy on diverse real documents has not been independently validated here; expected issues include spacing/spelling errors, handwriting, skew, stamps, low resolution, and unusual fonts.
- Complex table/layout reconstruction is not supported; output is line-level text with bounding boxes.
- Accepts images only; PDF files must be converted to images by the caller.
- OCR is CPU-bound. The default single worker processes one page at a time; queued requests wait or receive `503 service_busy`.
- An inference timeout returns `504` to the caller, but the underlying CPU inference thread continues until it finishes and holds its engine slot until completion. The queue remains bounded by `OCR_MAX_QUEUED_REQUESTS`, and the engine lock prevents concurrent use of the same predictor.
- Authentication uses a single shared API key per deployment; there is no per-client quota, user identity, or built-in rate limiter. Use the platform's rate limiting/proxy controls if needed.
- The runtime container serves HTTP internally; HTTPS must be provided by the hosting platform/reverse proxy. Do not run locally bound to `0.0.0.0` without network controls.
- Application logs are written to stdout as JSON for platform collection; there is no persistent audit database or Prometheus metrics endpoint.
- The Docker image is approximately 1.6 GB because it includes PaddlePaddle; first deploy/build takes longer than subsequent cached builds.
- Repository development artifacts (`test.png`, `sample_output.txt`, `cpu_benchmark/`, `evaluation_reports/`) are excluded from the runtime Docker image, but they remain in the repository and git history; review before making the repository public.

## Deployment status

- Model fine-tuning and export: completed (historical project status)
- Windows CPU inference: tested
- FastAPI API and automated tests: validated locally
- Linux Docker container: built and validated locally with OCR requests
- CI workflow: configured in `.github/workflows/ci.yml`; not yet executed on GitHub (changes not pushed)
- Render deployment: pending (Blueprint ready; no deployment performed)
- TSR VERIFY integration: integration contract and client example provided; live connection pending

Use a strong API key, HTTPS, least-privilege network access, and `OCR_DOCS_ENABLED=false` in production.

## Attribution

Based on PaddleOCR PP-OCRv5 by PaddlePaddle. This project contains a custom fine-tuned recognition model and inference pipeline.

Original project: https://github.com/PaddlePaddle/PaddleOCR

Retain applicable upstream licenses and notices.

## Model Developer

- **Name:** Nithin V S
- **Intern ID:** A2957
- **Role:** AI/ML Intern
- **Organization:** VDart Academy

### Development Contributions

- OCR model research, evaluation and selection.
- Tamil and English dataset preparation.
- Synthetic training data generation.
- V1 and V2 model fine-tuning.
- Model evaluation and CPU performance benchmarking.
- Standalone OCR inference pipeline development.
- FastAPI development and API testing.
- Model export and deployment configuration.
- Technical documentation for TSR integration.

Developed and fine-tuned the TSR OCR V2 model based on the PaddleOCR PP-OCRv5 architecture.
