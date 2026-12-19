# Deploying TSR OCR V2

This guide covers local Docker verification and deploying the service to Render using the included `render.yaml` Blueprint. No deployment, GitHub push, or secret creation has been performed by the hardening work; those steps are intentionally left to the repository owner.

## Files involved

- `Dockerfile`: Python 3.13 slim runtime, non-root `ocr` user (uid/gid `10001`), `tini`, built-in `HEALTHCHECK`, `PORT`-aware Uvicorn command.
- `render.yaml`: Render Blueprint (Docker web service, `/health` health check, manual deploys, environment variables).
- `.env.example`: Reference for all runtime environment variables.
- `.dockerignore`: Keeps tests, benchmarks, sample documents, evaluation reports and local config out of the runtime image.
- `healthcheck.py`: Queries `http://127.0.0.1:${PORT:-8001}/health`; used by the Docker `HEALTHCHECK`.
- `.github/workflows/ci.yml`: Runs pytest and a Docker smoke test (Linux container, `test.png`, auth/validation/logging checks) when pushed to GitHub.

## Prerequisites

- A GitHub repository containing this project with the latest changes committed and pushed to the target branch (`main` by default).
- A Render account with access to that repository.
- For local verification: Docker with Linux containers enabled (validated locally with Docker Desktop on Windows).
- A long random `OCR_API_KEY`. Generate one locally, for example:

  ```bash
  python -c "import secrets; print(secrets.token_urlsafe(32))"
  ```

  Do not reuse personal passwords, do not put the key in `render.yaml`, `.env.example`, source code, or commit history.

## Pre-deployment checklist

- [ ] `.env`, real API keys, and any new document scans are not committed.
- [ ] Model assets are present and unmodified: `detection/inference.{json,pdiparams,yml}`, `recognition/inference.{json,pdiparams,yml}`, `ppocrv5_ta_dict.txt`.
- [ ] `python -m pytest -q` passes locally (45 tests in the validated workspace).
- [ ] `docker build` and container smoke checks pass locally (commands below).
- [ ] `OCR_API_KEY` is generated and stored in a password/secret manager.
- [ ] The Render service is given at least 1 GB RAM (see sizing below).
- [ ] `OCR_DOCS_ENABLED=false` for production (already set in `render.yaml`).
- [ ] TSR VERIFY backend environment variables `OCR_API_URL` and `OCR_API_KEY` are ready to be configured after the service is live.
- [ ] Decide whether the existing repository artifacts (`test.png`, `sample_output.txt`, `cpu_benchmark/`, `evaluation_reports/`) can remain in git history before making the repository public.

## Local Docker verification

Run from the repository root.

### 1. Build

```bash
docker build -t tsr-ocr-v2:local .
```

Validated result in this workspace: build succeeds on Linux containers (`python:3.13-slim`, Python 3.13, `paddlepaddle 3.2.2`, `opencv-python-headless 5.1.0.95`). Image size is approximately 1.6 GB because of PaddlePaddle.

### 2. Run

Default container port (`8001`):

```bash
docker run -d --name tsr-ocr-local \
  -e OCR_API_KEY="replace-with-a-generated-key" \
  -e OCR_DOCS_ENABLED=false \
  -p 8001:8001 \
  tsr-ocr-v2:local
```

Cloud-style port override (`PORT=10000`):

```bash
docker run -d --name tsr-ocr-local \
  -e PORT=10000 \
  -e OCR_API_KEY="replace-with-a-generated-key" \
  -e OCR_DOCS_ENABLED=false \
  -p 10000:10000 \
  tsr-ocr-v2:local
```

Both modes were validated locally. The container becomes healthy after model startup.

### 3. Verify endpoints

```bash
curl -fsS http://127.0.0.1:10000/health
```

Expected:

```json
{"status":"ok","model":"TSR OCR V2","version":"2.0.0","ocr_ready":true}
```

Authenticated OCR request using the sample image:

```bash
curl -fsS -X POST http://127.0.0.1:10000/ocr \
  -H "x-api-key: replace-with-a-generated-key" \
  -F "file=@test.png;type=image/png"
```

Validated locally on `test.png`: HTTP `200`, `success: true`, 39 lines, 831 characters (681 Tamil characters), page confidence `87.07`, with `Scanned by CamScanner` and `755` recognized, in roughly 1.6-1.8 seconds on this host.

Rejected request checks:

```bash
# Invalid API key -> 401
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:10000/ocr \
  -H "x-api-key: wrong-key" -F "file=@test.png;type=image/png"

# Missing API key -> 401
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:10000/ocr \
  -F "file=@test.png;type=image/png"

# API docs disabled -> 404
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:10000/docs
```

Container checks:

```bash
docker exec tsr-ocr-local id
# uid=10001(ocr) gid=10001(ocr) groups=10001(ocr)

docker exec tsr-ocr-local python healthcheck.py
# exit code 0

docker logs tsr-ocr-local
# JSON application logs; API key and recognized text must not appear
```

Clean up:

```bash
docker rm -f tsr-ocr-local
```

## Deploy to Render (Blueprint)

`render.yaml` defines one Docker web service:

- `name: tsr-ocr-v2`
- `runtime: docker`
- `dockerfilePath: ./Dockerfile`, `dockerContext: .`
- `healthCheckPath: /health`
- `autoDeployTrigger: "off"` (manual deploys)
- `OCR_API_KEY` prompted via `sync: false`
- `OCR_DOCS_ENABLED=false`, workers/timeouts/log level defaults set explicitly

### Exact steps

1. **Push the repository to GitHub.**
   Commit the changes on a branch and merge/push to the branch you will deploy (Blueprint default branch or repository default branch). Confirm `render.yaml`, `Dockerfile`, model files, and application files are present in that commit. Pushing is not automatic and should follow your normal review process.

2. **Open the Render Dashboard.**
   Sign in at `https://dashboard.render.com`, choose the workspace/team that owns the service, and start a new Blueprint (`New` / `Blueprints` -> `New Blueprint`).

3. **Connect the Git repository.**
   Select the GitHub repository and branch to deploy (for this project, `https://github.com/nawfalaadil-s/TSR-OCR`, branch `main`, unless you deploy from another branch). Grant Render repository access if prompted.

4. **Review the detected Blueprint configuration.**
   Render reads `render.yaml`. Confirm:
   - Service type is Web Service with the Docker runtime.
   - Dockerfile path is `./Dockerfile` and Docker context is `.`.
   - Health check path is `/health`.
   - Auto-deploy is disabled (`autoDeployTrigger: "off"`). The first deployment still runs as part of Blueprint creation; later updates require a manual deploy.
   - Environment variables match the list below. `OCR_API_KEY` shows as a value prompt because it uses `sync: false`.

5. **Choose the instance type / plan.**
   The Blueprint schema default is a small `0.5 CPU / 512 MB` instance. That is not recommended for production: the container measured roughly 356 MiB RSS with a single worker, leaving little memory headroom during concurrent requests or platform overhead. Select an instance with **at least 1 GB RAM** (prefer more CPU as well, since OCR is CPU-bound). You can change the instance type later in the service's Settings page if needed.

6. **Enter the secret when prompted.**
   For `OCR_API_KEY`, paste the long random key generated earlier. Ensure there are no surrounding quotes, spaces, or newline characters. Do not choose `generateValue` here unless you update TSR VERIFY with Render's generated value, because TSR VERIFY must use the exact same key.

7. **Create the Blueprint and wait for the deploy.**
   Render builds the Docker image on Linux and starts the container. The container command binds `0.0.0.0:${PORT:-8001}`; Render injects `PORT` (default `10000`), so no port mapping or `PORT` setting is required in the Blueprint. The model loads in well under a second on Linux in local Docker testing, while Render's image build/pull dominates first-deploy time.

8. **Check deploy logs and health.**
   Open the service's **Logs** in Render. Look for the JSON event `"event": "model_loaded"` and the Uvicorn startup line showing the Render-assigned port. Confirm no errors and no secret values in logs. If the deploy is marked live, Render's health check on `/health` is passing. `/health` returns `503` until the model is ready and `OCR_API_KEY` is configured, so a misconfigured key prevents a healthy deploy.

9. **Copy the public service URL.**
   Find the service URL in the Render Dashboard (typically `https://<service-name>.onrender.com`, possibly with a suffix if the name was taken). Treat the actual URL from your dashboard as the source of truth; do not hardcode a guessed URL in source files. Save it as `OCR_API_URL` in the TSR VERIFY backend configuration.

10. **Run post-deploy verification.**
    Using the key and URL from your secret manager:

    ```bash
    export OCR_API_URL="https://<actual-service-host>"
    export OCR_API_KEY="<generated-key>"

    curl -fsS "$OCR_API_URL/health"
    curl -fsS -X POST "$OCR_API_URL/ocr" \
      -H "x-api-key: $OCR_API_KEY" \
      -F "file=@test.png;type=image/png"

    # Reject checks
    curl -s -o /dev/null -w 'invalid_key=%{http_code}\n' -X POST "$OCR_API_URL/ocr" \
      -H "x-api-key: wrong-key" -F "file=@test.png;type=image/png"
    curl -s -o /dev/null -w 'missing_key=%{http_code}\n' -X POST "$OCR_API_URL/ocr" \
      -F "file=@test.png;type=image/png"
    curl -s -o /dev/null -w 'docs=%{http_code}\n' "$OCR_API_URL/docs"
    ```

    Expected: health `200`; OCR `200` with `success: true`, non-empty Tamil/English `text`, numeric `confidence`/`elapsed_seconds`, `lines`, `model: "TSR OCR V2"`, `model_version: "2.0.0"`, and a `request_id`; invalid and missing keys `401`; `/docs` `404`.

11. **Connect TSR VERIFY and restart it.**
    Set `OCR_API_URL` to the Render URL (base URL without trailing `/`) and `OCR_API_KEY` to the same secret value, then restart/redeploy the TSR VERIFY backend. Call `/ocr` only from the backend, never from browser/mobile clients. See the integration section in `README.md` for a Python `httpx` client example, retry rules, and logging rules.

12. **Confirm manual deploy behavior.**
    Because `autoDeployTrigger: "off"` is set, Git pushes do not automatically deploy. After future reviewed merges, use **Manual Deploy -> Deploy latest commit** (or equivalent in the dashboard) and repeat verification.

### Render environment variables

Values already provided by `render.yaml`:

| Variable | Value in `render.yaml` | Notes |
| --- | --- | --- |
| `OCR_API_KEY` | `sync: false` | Prompted on first Blueprint creation; enter the long random secret. Later Blueprint updates ignore `sync: false`, so set/rotate manually in Dashboard -> Environment. |
| `OCR_DOCS_ENABLED` | `false` | Disables `/docs`, `/redoc`, `/openapi.json`. |
| `OCR_ENGINE_WORKERS` | `1` | Keep 1 on 512 MB-2 GB instances; increase only with more RAM/CPU. |
| `OCR_MAX_QUEUED_REQUESTS` | `4` | Waiting requests beyond this return `503 service_busy`. |
| `OCR_QUEUE_TIMEOUT_SECONDS` | `20` | Max queue wait. |
| `OCR_INFERENCE_TIMEOUT_SECONDS` | `60` | Max inference wait before `504`. |
| `OCR_DET_THREADS` | `2` | Detection predictor CPU threads. |
| `OCR_REC_THREADS` | `2` | Recognition predictor CPU threads. |
| `OCR_LOG_LEVEL` | `INFO` | Set `DEBUG` only temporarily for troubleshooting. |

Optional variables (not set in `render.yaml`; defaults apply unless added in Dashboard):

| Variable | Default | When to change |
| --- | --- | --- |
| `OCR_MAX_UPLOAD_BYTES` | `20971520` (20 MiB) | Lower for stricter limits, or adjust with TSR VERIFY's limit. |
| `OCR_MAX_IMAGE_PIXELS` | `25000000` | Lower to reduce worst-case memory/CPU per image. |
| `OCR_MAX_IMAGE_DIMENSION` | `20000` | Lower if clients send extreme aspect ratios. |
| `OCR_CORS_ORIGINS` | unset | Only needed if a browser client calls the OCR service directly; prefer server-to-server. |
| `PORT` | injected by Render (`10000`) | Do not override unless your platform requires a different port. |
| `HOST` | not needed in container | Container binds `0.0.0.0` via the Dockerfile command; `HOST` only applies to `python app.py`. |
| `OCR_MODEL_ROOT` | `/app` | Do not set; model files are baked into the image. |

Note: Render injects `PORT` (`10000` by default). The Dockerfile `CMD` uses `${PORT:-8001}` and binds `--host 0.0.0.0`, which satisfies Render's port-binding requirement.

## Sizing, scaling, and performance notes

- Measured runtime in this workspace: Linux container RSS about 356 MiB, Windows benchmark peak RSS 329.4 MB, image size about 1.6 GB, local `test.png` OCR around 1.6-1.8 seconds.
- Render CPU may be slower/shared; expect higher latency than the local measurement. Keep TSR VERIFY's client timeout at or above `OCR_INFERENCE_TIMEOUT_SECONDS` (60 seconds default).
- The service is stateless. For more throughput, scale out with additional replicas (Render `numInstances` or Dashboard scaling) rather than raising `OCR_ENGINE_WORKERS` first; each engine worker adds memory and CPU contention.
- Do not set `OCR_MAX_QUEUED_REQUESTS` high on a single-worker small instance; requests queue as CPU-bound work and will hit timeouts or inflate memory.
- On plans that spin down idle services, expect a cold-start delay before `/health` becomes `200`; use an always-on instance for production dependencies.
- The built-in Docker `HEALTHCHECK` uses the same `/health` endpoint; Render also uses `healthCheckPath: /health`. A `503` response is expected only while starting or when misconfigured.

## Troubleshooting

| Symptom | Likely cause | Resolution |
| --- | --- | --- |
| Build fails on Render or Docker | Network/package issue, missing model file, or base image pull failure | Check build logs. Locally run `docker build -t tsr-ocr-v2:local .` and confirm `detection/` and `recognition/` model files are committed. |
| Render log shows `Using Python version 3.11...`, `Running build command 'pip install -r requirements.txt'`, then `No matching distribution found for numpy==2.5.5` | The Render service is using the native Python runtime, not Docker. Native Python 3.11 cannot install `numpy==2.5.5` (requires Python ≥3.12). This also happens if Render is deploying an older commit that does not contain the hardened Docker configuration. | Commit and push the latest changes first. Then change the existing service to Docker: Settings -> Build -> Source -> Edit -> select the repo/branch -> Runtime `Docker` -> Dockerfile path `./Dockerfile` -> clear any Python build/start commands -> Deploy. Alternatively, create a new Blueprint from `render.yaml`. Remove or ignore the old `PYTHON_VERSION` variable; Docker uses the Python version in the image. |
| Deploy never becomes healthy; `/health` returns `503` with `ocr_ready: false` | Model failed to load or container is still starting | Check logs for `"event": "model_load_failed"` or `ModelLoadError` (missing/corrupt model file). Verify RAM is sufficient; check the process did not OOM. |
| `/health` and `/ocr` return `503` with `auth_not_configured` | `OCR_API_KEY` is unset/empty in the service environment | Set a non-empty `OCR_API_KEY` in Render Environment (or local `docker run -e`), then redeploy/restart. |
| `/ocr` returns `401 invalid_api_key` | Header missing, wrong key, extra whitespace/newline, or OCR and TSR VERIFY keys differ | Re-copy the secret in both systems; ensure header name is `x-api-key`; avoid trailing newlines from password managers. |
| `/ocr` returns `413 file_too_large` or `image_too_large` | Upload exceeds byte limit, pixel limit, or dimension limit | Resize/compress images in TSR VERIFY before sending; adjust `OCR_MAX_*` only after checking memory impact. |
| `/ocr` returns `415 unsupported_image_format` | Unsupported or mislabeled image (for example PDF, GIF, HEIC) | Convert to PNG/JPEG/WEBP/BMP/TIFF before upload; send a matching content type. |
| `/ocr` returns `422 validation_error` | Missing/misnamed multipart field | Send multipart/form-data with field name `file`. |
| `/ocr` returns `503 service_busy` | Queue full or queue wait timed out | Respect `Retry-After: 1` and retry with backoff; reduce concurrency; scale replicas or instance size. |
| `/ocr` returns `504 inference_timeout` | Very large/complex image or overloaded CPU | Retry once; optionally pre-resize large pages; increase `OCR_INFERENCE_TIMEOUT_SECONDS` cautiously; scale CPU/replicas. |
| `/ocr` returns `500 internal_error` | Unexpected server error; details intentionally hidden | Report the `request_id`, correlate in Render logs/JSON logs, and inspect the exception entry. |
| Container restarts/OOM on Render | Instance memory too small, or too many workers/queued large images | Use at least 1 GB RAM, keep `OCR_ENGINE_WORKERS=1`, lower image pixel limits and queue size. |
| `/docs` returns `200` in production | `OCR_DOCS_ENABLED` not `false` | Set `OCR_DOCS_ENABLED=false` in Dashboard Environment and redeploy. |
| API key or document text appears in logs | Unexpected logging change or third-party debug logs | Inspect the code/log configuration; application logging is designed not to log keys, image bytes, or recognized text. Rotate the key if it was exposed. |
| Paddle startup warnings about `ccache` or `oneDNN` | Informational library warnings on stderr | Expected; not fatal and do not contain secrets. Application events are emitted as JSON lines on stdout. |
| CI passes tests but Docker smoke fails | Container startup timing or port/health regression | Inspect failed step logs; verify container listens on `${PORT}` and `/health` becomes `200`; ensure `test.png` exists in the checkout. |

## Rollback and key rotation

- **Rollback:** Because auto-deploy is off, deploy changes are explicitly controlled. To roll back, deploy the previous known-good Git commit from Render (or revert the commit in Git and trigger a manual deploy). Re-run the post-deploy verification afterward.
- **Key rotation:** Generate a new random key, update `OCR_API_KEY` in Render Environment and trigger a redeploy, then update TSR VERIFY's `OCR_API_KEY` and restart TSR VERIFY. During the transition, requests using the old key return `401`; coordinate a short maintenance window or add an application-level dual-key capability only if required.

## Security checklist after deployment

- [ ] Public endpoint is HTTPS-only (Render provides HTTPS by default; also use HSTS at the platform/proxy if available).
- [ ] `OCR_API_KEY` is strong, stored in Render secrets/environment only, and shared only with TSR VERIFY server-side configuration.
- [ ] `OCR_DOCS_ENABLED=false`; `/docs` and `/openapi.json` return `404`.
- [ ] Logs are reviewed for absence of API keys and document text; access to Render logs is restricted to authorized team members.
- [ ] TSR VERIFY enforces upload limits, validates/sanitizes OCR output, and never logs document bytes/text.
- [ ] Rate limits/concurrency controls are configured at Render or the upstream proxy if the service is internet-exposed beyond TSR VERIFY.
- [ ] Monitoring/alerts are configured for health check failures, high `5xx` rates, and repeated restarts.
- [ ] Repository visibility and existing sample document artifacts (`test.png`, `sample_output.txt`, `cpu_benchmark/`, `evaluation_reports/`) are reviewed for privacy before public release.
- [ ] Dependencies and base image are reviewed/updated periodically; rebuild and rerun tests after updates.

## What was validated versus what remains

Validated locally:

- Docker image build with Python 3.13 Linux dependencies.
- Container startup, `/health`, authenticated `/ocr` on `test.png` (Tamil, English, digits), `401` auth failures, `400` invalid image, `404` docs disabled, non-root uid `10001`, log redaction, `PORT=10000` and default `8001`.
- `render.yaml` fields checked against Render Blueprint documentation (Docker runtime, `dockerfilePath`, `dockerContext`, `healthCheckPath`, `autoDeployTrigger: "off"`, `sync: false`).
- Full automated test suite (45 tests) in a clean environment.

Not performed here:

- No commit/push to GitHub, no Render Blueprint creation, no cloud deployment, and no live TSR VERIFY integration. The actual Render URL, account/team selection, instance plan, and production secret values must be set by the repository owner.
