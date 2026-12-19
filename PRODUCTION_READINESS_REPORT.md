# TSR OCR V2 - Production Readiness Report

Date: 2026-12-19  
Repository: `E:\VDart-project\TSR OCR\tsr-ocr-v2`  
Remote: `https://github.com/nawfalaadil-s/TSR-OCR.git` (branch `main`, base commit `075b8cf`)  
Runtime identity: `TSR OCR V2`, model version `2.0.0`

## 1. Executive summary

The TSR OCR V2 service was audited and hardened in place without changing the trained model assets or OCR inference mathematics. The existing FastAPI/PP-OCRv5 CPU pipeline was preserved and verified for exact output parity on the sample page. Security, concurrency control, input validation, logging, containerization, configuration, testing, benchmarking, CI, and deployment documentation were added or rewritten.

**Current readiness decision: ready for a controlled staging/pilot deployment after the repository owner commits/pushes, CI passes on GitHub, and a cloud instance with at least 1 GB RAM is used.** It is not yet proven for production accuracy or scale: no representative held-out evaluation dataset is present in the repository, no cloud deployment has been performed, no GitHub Actions run has executed, and no live TSR VERIFY integration has been tested.

Validated in this workspace:

- 45 automated tests pass in a clean Python 3.13.1 environment (`pip check` clean).
- Output parity with the pre-hardening baseline is exact on `test.png`: same text, confidence (`87.07`), and 39 lines.
- Real benchmark on `test.png`: mean `1.8465 s` over 2 repeats, 831 characters, 39 lines, page confidence `87.07`, peak RSS `329.4 MB`.
- Docker image builds and runs on Linux containers with Python 3.13: healthy container, authenticated OCR returns 39 lines / 831 characters / confidence `87.07` in about `1.6-1.8 s`; RSS measured about `355.7 MiB`.
- Container hardening verified: non-root uid `10001`, `/health` healthcheck, invalid/missing keys return `401`, invalid image returns `400`, docs disabled return `404`, logs do not contain keys or recognized text, `PORT=10000` and default `8001` both work.
- `render.yaml` was corrected to use valid Blueprint field `autoDeployTrigger: "off"` and verified against Render Blueprint documentation.

Not performed:

- No commit, push, Render deployment, or cloud secret creation.
- No held-out CER/WER accuracy evaluation (requires ground-truth dataset not present here).
- Existing `evaluation_reports/` values were not independently reproduced.

## 2. Audit scope and baseline

Reviewed: `app.py`, `ocr_engine.py`, `Dockerfile`, `requirements.txt`, `README.md`, `.gitignore`, `.dockerignore`, `training_config.yml`, detection/recognition model configs and weights, `ppocrv5_ta_dict.txt`, `test.png`, `sample_output.txt`, `cpu_benchmark/`, and `evaluation_reports/`.

Baseline before changes (saved outside the repository):

- `test.png` (1190x1684 RGB Tamil syllabus page): 39 lines, page confidence `87.07`, 831 characters, 681 Tamil characters, 19 ASCII letters, contains `755` and `Scanned by CamScanner`.
- English crop `[int(h*0.93):int(h*0.995), int(w*0.6):int(w*0.99)]` recognized `Scanned by CamScanner` exactly.
- Model file hashes were recorded and model assets were not modified.
- Post-refactor parity check: text, confidence, and line list compare equal to baseline.

## 3. Original audit findings and disposition

Findings below are based on the repository state at the start of this work.

| Area | Finding | Severity | Disposition |
| --- | --- | --- | --- |
| Concurrency/resource control | Single synchronous inference path with no bounded request queue, worker pool, queue timeout, or inference timeout; concurrent requests could pile up in the default threadpool and starve the service. | High | Fixed: `OCREnginePool` with configurable workers, bounded queue, queue timeout, inference timeout, and explicit `503 service_busy` / `504 inference_timeout` responses. |
| API contract | Model name was reported inconsistently (`Nithorix OCR V2` in the API vs TSR OCR branding); error response shapes were inconsistent; no request IDs. | Medium | Fixed: consistent `TSR OCR V2` / `2.0.0`; unified error envelope with `error.code`/`error.message`/`request_id`; `X-Request-ID` echoed/sanitized. |
| Input validation | No Pillow pre-decode header validation/decompression-bomb guard; no explicit dimension/pixel limits; validation relied on OpenCV decode failures; image format was not allow-listed. | High | Fixed: byte limits before and during read, Pillow header/format/pixel/dimension checks, OpenCV decode validation, supported formats PNG/JPEG/WEBP/BMP/TIFF. |
| Authentication/readiness | Missing server API key configuration and invalid client credentials were not clearly separated; `/health` did not reflect model readiness and server auth configuration; Swagger/OpenAPI always enabled. | High | Fixed: fail-closed auth (`503 auth_not_configured` when server key missing, `401 invalid_api_key` otherwise), constant-time comparison, `/health` returns `200` only when model ready and key configured; docs can be disabled via `OCR_DOCS_ENABLED`. |
| Observability | No structured logging, request correlation, or access logging in the app; secrets/text redaction not explicitly verified. | Medium | Fixed: JSON logs on stdout, request IDs, event names, tested redaction of API keys and OCR text. |
| Model startup/validation | Missing model files could produce unclear runtime failures; no dedicated load error type; thread settings hardcoded; no grayscale/BGRA handling guard. | Medium | Fixed: `ModelLoadError`, required-file validation, configurable detection/recognition threads via env, grayscale/BGRA conversion, startup failure logged. |
| Container security | Dockerfile ran as root; hardcoded port; no `HEALTHCHECK`; no init process for signal handling; used GUI-linked `opencv-python`; dependencies not fully pinned transitively. | High | Fixed: non-root `ocr` uid/gid `10001`, `tini`, built-in healthcheck, `PORT`-aware command, `opencv-python-headless`, pinned transitive dependencies (validated in clean venv and Linux Docker build). |
| Supply/operability | No `.env.example`, tests, benchmark utility, CI workflow, Render blueprint, deployment or readiness documentation. | Medium | Fixed/Added: `.env.example`, 45 tests, `benchmark.py`, `pytest.ini`, `requirements-dev.txt`, `.github/workflows/ci.yml`, `render.yaml`, `README.md`, `DEPLOYMENT.md`, this report. |
| Logging duplication | Uvicorn root logging configuration produced duplicate plain-text log lines alongside JSON app logs in container runs. | Low | Fixed: dedicated `tsr_ocr` logger with `propagate=False`; verified container logs emit single JSON lines per app event. |
| Repository privacy | Real-document artifacts (`test.png`, `sample_output.txt`, `cpu_benchmark/`, `evaluation_reports/`) are committed. `sample_output.txt` has encoding mojibake. | Medium | Mitigated (not removed): excluded from Docker runtime image and flagged for privacy review/scrubbing before public release. Existing files were kept to preserve history/attribution. |
| Accuracy claims | `evaluation_reports/V1_vs_V2_overall.csv` reports 97.73% accuracy, 0.17% CER, 1.16% WER on 485 samples, but the dataset/evaluation code is absent and results are unverified. | High | Open: documentation explicitly avoids repeating unverified numbers as guarantees; run a reproducible held-out evaluation before making accuracy claims. |
| Platform/deployment | No documented cloud deployment path; Windows local-only validation. | Medium | Mitigated: Linux Docker build/runtime validated locally; Render Blueprint and deployment guide added; actual cloud deployment remains for the owner. |

## 4. Changes made

### Core service

- `config.py` (new): frozen `Settings` dataclass and `from_env` parsing for auth, model root, upload/image limits, worker count, queue and inference timeouts, CPU threads, docs toggle, CORS origins, and log level; validation bounds on numeric settings.
- `observability.py` (new): `JsonFormatter`, `resolve_request_id` (accepts `^[A-Za-z0-9._-]{1,64}$` else generates UUID hex), `configure_logging` on dedicated `tsr_ocr` logger.
- `ocr_pool.py` (new): `OCREnginePool` with bounded queue, worker threads, queue timeout, inference timeout, engine slot release handling, `PoolSaturatedError`, `InferenceTimeoutError`; immediate `get_nowait()` fast path fixes `max_queued=0` admission.
- `ocr_engine.py` (rewritten, math preserved): `ROOT`, required model file validation, `ModelLoadError`, configurable `det_threads`/`rec_threads`, grayscale/BGRA conversion, predictable CLI. Inference preprocessing, postprocessing, CTC decoding, and confidence calculation remain unchanged.
- `app.py` (rewritten): `create_app(settings=None, pool_factory=None)`, lifespan model loading, request context middleware (request ID, early `Content-Length` guard, structured access logging), unified error handlers, API key dependency, image validation, bounded upload read, `/health` readiness/auth, `/ocr` success/error contract, optional CORS, docs toggle, module `app`, `__main__` runner reading `HOST`/`PORT`.
- `healthcheck.py` (new): stdlib health probe for `${PORT:-8001}/health` with proxy bypass for loopback.
- `benchmark.py` (new): Levenshtein CER/WER, repeat timings, percentiles, RSS/CPU resource measurement, optional JSON/CSV output, text excluded unless `--include-text`; returns nonzero on processing failures.

### Container and dependencies

- `Dockerfile`: `python:3.13-slim`, non-root `ocr` user/group `10001`, `tini`, `libglib2.0-0`, `libgomp1`, pinned requirements, model and app files copied with `--chown`, `EXPOSE 8001`, `HEALTHCHECK` every 30s (`start-period=45s`), `CMD` binds `0.0.0.0:${PORT:-8001}` with `--no-access-log` (application JSON access logging remains).
- `.dockerignore`: excludes git/CI, env files, virtualenvs, tests, `benchmark.py`, docs, `test.png`, `sample_output.txt`, benchmark/evaluation artifacts, training config; runtime image contains only service, models, dictionary, and healthcheck.
- `.gitignore`: ignores virtualenvs, caches, env secrets, keys/certs, logs, and benchmark outputs (`.env.example` explicitly retained).
- `requirements.txt`: switched to `opencv-python-headless==5.1.0.95` and pinned transitive runtime dependencies (FastAPI/Starlette/Pydantic/AnyIO/paddle/httpx/etc. pins resolved and validated in clean install and Linux Docker build).
- `requirements-dev.txt` (new): runtime requirements plus `pytest==9.2.0`, `httpx==0.29.0`, `psutil==7.2.2`.
- `render.yaml` (new): Render Docker web service `tsr-ocr-v2`, `healthCheckPath: /health`, `autoDeployTrigger: "off"`, `OCR_API_KEY` with `sync: false`, docs disabled, worker/timeout/thread/log defaults.
- `.env.example` (new): documented runtime environment variables and placeholder secret guidance.

### Tests, CI, docs

- `pytest.ini`, `tests/__init__.py`, `tests/helpers.py`, `tests/conftest.py`, `tests/test_api.py`, `tests/test_pool.py`, `tests/test_engine.py`, `tests/test_benchmark.py`, `tests/test_ocr_integration.py` (new): 45 tests covering health/auth, validation/limits, errors, concurrency/queue/timeouts, model load failure, benchmark CER/WER and output behavior, log redaction, and real-model Tamil/English/mixed OCR integration.
- `.github/workflows/ci.yml` (new): Python 3.13 test job plus Docker build/run smoke test using `test.png`, validating health, authenticated OCR content, rejected requests, non-root uid, and log redaction.
- `README.md` (rewritten): overview, architecture, pipeline, install, local/Docker execution, API contract/errors, TSR VERIFY integration example, environment variables, cloud deployment summary, testing, benchmarking, limitations, attribution/model developer details.
- `DEPLOYMENT.md` (new): local Docker checks, exact Render Blueprint steps, verification commands, sizing considerations, troubleshooting, rollback/key rotation, security checklist.
- `PRODUCTION_READINESS_REPORT.md` (this file).

## 5. API compatibility and behavior changes

- Preserved response fields: `text`, `confidence`, `lines` (`text`, `confidence`, `box`), `elapsed_seconds`.
- Added response fields: `success`, `model_version`, `request_id`; corrected `model` to `TSR OCR V2`.
- New error envelope for all non-2xx responses: `success: false`, `detail`, `error: {code, message}`, `request_id`.
- New status behavior:
  - `/ocr` without server `OCR_API_KEY`: `503 auth_not_configured`.
  - `/ocr` with missing/empty/wrong key: `401 invalid_api_key`.
  - `/health`: `200` only when engine ready and auth configured, otherwise `503`.
  - Queue saturation: `503 service_busy` with `Retry-After: 1`.
  - Inference timeout: `504 inference_timeout`.
- `X-Request-ID` returned on responses; `X-Content-Type-Options: nosniff` added.
- Docs endpoints (`/docs`, `/redoc`, `/openapi.json`) still default to enabled for local development but are disabled in `render.yaml`; production must set `OCR_DOCS_ENABLED=false`.
- TSR VERIFY should rely on `success`/`error.code` and preserve `request_id` for support; existing field consumers continue to work.

## 6. Verification evidence

### 6.1 Clean dependency and automated test validation

- Fresh `.venv` created with Python 3.13.1; installed via `python -m pip install --no-cache-dir -r requirements-dev.txt`.
- `pip check`: `No broken requirements found.`
- `python -m pytest -q`: **45 passed in 9.54s**.
- Import verification: `opencv 5.1.0`, `paddle 3.2.2`.
- Integration tests load the real model and assert Tamil output on `test.png`, the English crop `Scanned by CamScanner`, and mixed/digit content (`755`), plus all API and pool behaviors.

### 6.2 OCR parity

- Baseline vs refactored engine on `test.png`: exact equality of text, confidence (`87.07`), and line list. Behavior of PP-OCRv5 detection, row sorting, cropping, CTC greedy decoding, and confidence averaging was preserved.

### 6.3 Real benchmark (`test.png`, 2 repeats, no ground truth)

- `benchmark.py test.png --repeats 2`: exit 0.
- Images succeeded / failed: 1 / 0.
- Processing time: mean `1.8465 s`, min `1.8437 s`, max `1.8494 s`, p95 `1.8494 s`.
- Output: 831 characters, 39 lines, confidence `87.07`.
- Peak RSS: `329.4 MB`.
- CER/WER: `null` (no UTF-8 ground-truth file), correctly reported as not evaluated.

### 6.4 Docker build and container validation

- `docker build -t tsr-ocr-v2:validation .`: successful on Linux container engine; Python 3.13 slim; `paddlepaddle==3.2.2` and `opencv-python-headless==5.1.0.95` installed from Linux wheels; image size about `1.6 GB`.
- Container run with `PORT=10000` mapped to host `18001`, then default port mapped to host `18002`; both became healthy.
- `/health`: `200` with `{"status":"ok","model":"TSR OCR V2","version":"2.0.0","ocr_ready":true}`.
- Authenticated `/ocr` on `test.png`: `200`, 39 lines, 831 characters (681 Tamil), confidence `87.07`, `Scanned by CamScanner` and `755` present; elapsed `1.588-1.623 s` in container.
- `docker stats`: memory about `355.7 MiB` for the single-worker container after OCR.
- Non-root: `id` reports `uid=10001(ocr) gid=10001(ocr)`.
- Healthcheck: `python healthcheck.py` exit code `0`.
- Rejections: invalid key `401`, missing key `401`, non-image upload `400 invalid_image`, disabled docs `/docs` and `/openapi.json` `404`.
- Log check: API key absent, recognized text absent, no duplicate plain-text app lines; JSON events `model_loaded` and `http_request` present.
- Logging fix was rebuilt into the final validated image (`tsr-ocr-v2:validation`).

### 6.5 Environment note encountered during validation

The local Windows C: drive was effectively full (~0.08 GB free before validation). The first Docker build failed during layer export with overlayfs/containerd `input/output error` due to host disk exhaustion, and Docker Desktop became unresponsive. Regenerable pip cache was purged, Docker build cache was pruned, Docker Desktop was restarted, and the build then succeeded (build cache was freed inside the Docker VM, though the host C: drive remains nearly full). This is a workstation resource issue, not an application defect, but it should be addressed before future builds or local container workloads. No project files or user data were deleted; only regenerable caches were cleared.

### 6.6 Not yet verified

- GitHub Actions workflow has not run on GitHub because changes have not been pushed. YAML syntax was parsed successfully locally.
- Render Blueprint has not been applied against the Render API/dashboard; schema fields were checked against Render's Blueprint documentation and corrected (`autoDeployTrigger: "off"`).
- No cloud latency, concurrency, or sustained-load test was run on Render or another cloud host.
- No broad OCR accuracy evaluation was run; existing evaluation CSVs remain unverified.

## 7. Remaining risks and recommended actions

| Risk | Severity | Details | Recommendation |
| --- | --- | --- | --- |
| Unverified accuracy on production documents | High | Evaluation dataset/scripts absent; existing 97.73% claim unverified; only one sample page tested. | Build a representative UTF-8 ground-truth set, run `benchmark.py` for CER/WER, document results and acceptance thresholds before claiming accuracy. |
| Privacy of committed sample artifacts | Medium | `test.png`, `sample_output.txt`, `cpu_benchmark/`, `evaluation_reports/` contain real-document outputs and remain in git history even though excluded from the runtime image. `sample_output.txt` is mojibake. | Review with stakeholders; scrub history or keep repository private if documents are sensitive; never commit new real documents or outputs. |
| Single shared API key; no per-client quotas | Medium | Key rotation temporarily breaks clients unless coordinated; no identity/rate limiting in app. | Use a long random key in secret storage, restrict log access, rotate on schedule/incident, add proxy/platform rate limiting; consider per-client keys or mTLS later. |
| Public endpoint exposure | Medium | Render service URL is internet-reachable unless restricted; OCR endpoint handles uploaded documents. | Enforce HTTPS, API key, upload limits, platform rate limits; use private networking/ip allow lists where available; monitor abuse. |
| Multipart parsing before handler read limit | Low-Medium | The app's early `Content-Length` guard rejects normal oversized requests, but chunked or missing-length multipart uploads are parsed by Starlette (disk-spooled temp files) before the endpoint's capped `file.read()`. | Set a request body-size limit at the hosting platform/reverse proxy; keep TSR VERIFY's upload limit aligned; monitor disk/network abuse. |
| Memory/OOM on small cloud instances | Medium | Container ~356 MiB RSS single worker; image ~1.6 GB; 512 MB default plan leaves little headroom. | Use at least 1 GB RAM, keep `OCR_ENGINE_WORKERS=1`, avoid large queue counts, lower image limits if needed, monitor restarts/memory. |
| Timeout does not cancel inference | Medium | On `504`, CPU inference continues to completion and holds its engine until done; repeated timeouts can slow recovery. Queue remains bounded. | Tune timeouts and image limits; avoid aggressive client retries; scale out replicas for concurrency; monitor `inference_timeout` rates. |
| CPU-bound throughput | Medium | One worker handles one page at a time; OCR page latency ~1.6-1.8 s locally, likely higher on cloud shared CPU. | Scale horizontally with replicas for throughput; provide client queue/backoff; set expectations with load tests on target instance. |
| Supply-chain/base image drift | Medium | Dependencies are pinned, but base image `python:3.13-slim` is tag-based, not digest-pinned; no vulnerability scan/SBOM. | Pin base image digest after validation; run `pip-audit`/image scan; rebuild periodically in CI; monitor PaddlePaddle/OpenCV advisories. |
| Observability gaps | Medium | JSON logs and request IDs exist, but no metrics endpoint, tracing, alerting, or persistent audit log configured. | Use Render log drains/alerts; monitor health, 5xx, `service_busy`, latency, memory/restarts; add metrics if scale demands. |
| In-memory queue per replica | Low | No shared queue; each replica has its own queue and model copy. Statelessness makes horizontal scaling simple. | Scale replicas behind platform load balancer; capacity-plan RAM per replica; no sticky sessions needed. |
| Container HTTP internal | Low | Uvicorn serves plain HTTP inside container; TLS terminates at platform/proxy. | Keep HTTPS externally; do not expose container port directly on untrusted networks. |
| Local disk headroom | Medium (local only) | Host C: drive nearly full, affects Docker builds/VHDX growth and pip temp; validation required redirecting temp/pruning caches. | Free space on C: or relocate Docker Desktop data/PIP temp before further builds. |
| Render blueprint lifecycle details | Low | `sync: false` values are prompted only at initial Blueprint creation and ignored on later updates; auto-deploy is intentionally off. | Manage/rotate `OCR_API_KEY` in Render Dashboard after creation; deploy manually after review; verify health/OCR after each deploy. |
| Uncommitted working tree | Operational | All changes are uncommitted and unpushed; CI and Render cannot use them yet. | Review diff, commit on a branch, push, confirm CI green, then create Render Blueprint. |

## 8. Go/No-Go checklist

| Gate | Status | Notes |
| --- | --- | --- |
| Code review of changes | Pending | Changes are in the working tree; owner should review diff. |
| Automated tests in clean environment | Pass | 45 passed, `pip check` clean. |
| Real sample OCR parity and integration | Pass | Exact parity; Tamil/English/digits verified locally and in container. |
| Docker build and runtime hardening | Pass | Linux image built; auth/validation/uid/health/logs/ports verified. |
| CI pipeline green on GitHub | Pending | Workflow added; not pushed/run. |
| Held-out accuracy evaluation | Pending/Blocked | Dataset not in repository; required before external accuracy claims. |
| Cloud deployment and post-deploy checks | Pending | Render Blueprint ready; not deployed; use ≥1 GB RAM and verify `/health`, `/ocr`, auth, docs. |
| Privacy review of committed artifacts | Pending | Decide retention/scrubbing of `test.png`, sample outputs, benchmark/evaluation artifacts. |
| TSR VERIFY integration test | Pending | Configure `OCR_API_URL` and `OCR_API_KEY`, backend-only calls, retry/timeout/logging rules. |
| Monitoring/alerts and key management | Pending | Configure platform alerts/log access controls and secret storage. |

## 9. Final recommendation

Proceed to a **controlled staging/pilot deployment**:

1. Review and commit the changes, push, and confirm `.github/workflows/ci.yml` passes.
2. Deploy on Render using the Blueprint with an instance of at least 1 GB RAM, `OCR_API_KEY` stored as a secret, and `OCR_DOCS_ENABLED=false`.
3. Run the post-deploy verification in `DEPLOYMENT.md`.
4. Connect TSR VERIFY server-to-server using `OCR_API_URL` and the same `OCR_API_KEY`, with retries only for `503 service_busy`/`504`/network failures.
5. Before promoting to full production, complete a representative held-out OCR accuracy evaluation, privacy review of repository artifacts, and load testing on the selected cloud instance. Do not cite the unverified `evaluation_reports/` accuracy figures as production metrics.
