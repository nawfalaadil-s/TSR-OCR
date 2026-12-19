"""
Project: TSR OCR V2
Model Developer: Nithin V S
Intern ID: A2957
Role: AI/ML Intern
Organization: VDart Academy

Fine-tuned Tamil and English OCR model based on PP-OCRv5.
"""

import io
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from PIL import Image, UnidentifiedImageError
from starlette.exceptions import HTTPException as StarletteHTTPException

from config import Settings
from observability import configure_logging, resolve_request_id
from ocr_pool import InferenceTimeoutError, OCREnginePool, PoolSaturatedError

logger = logging.getLogger("tsr_ocr")
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)
MULTIPART_OVERHEAD_BYTES = 64 * 1024

_HTTP_ERROR_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "file_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
    504: "gateway_timeout",
}


class APIError(Exception):
    def __init__(self, status_code, message, code, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code
        self.headers = headers or {}


def _request_id(request):
    return getattr(request.state, "request_id", None) or resolve_request_id(None)


def _error_response(status_code, message, code, request_id, detail=None, headers=None):
    payload = {
        "success": False,
        "detail": detail if detail is not None else message,
        "error": {"code": code, "message": message},
        "request_id": request_id,
    }
    response_headers = dict(headers or {})
    if request_id:
        response_headers["X-Request-ID"] = request_id
    return JSONResponse(
        status_code=status_code, content=payload, headers=response_headers
    )


def _authenticate(provided_key, settings):
    expected_key = settings.api_key
    if not expected_key:
        logger.error(
            "ocr_auth_not_configured",
            extra={"event": "auth_not_configured"},
        )
        raise APIError(
            503,
            "OCR service authentication is not configured",
            "auth_not_configured",
        )
    candidate = provided_key or ""
    if not candidate or not secrets.compare_digest(
        candidate.encode("utf-8"), expected_key.encode("utf-8")
    ):
        logger.warning(
            "ocr_auth_failed",
            extra={"event": "auth_failed"},
        )
        raise APIError(401, "Invalid API key", "invalid_api_key")


def _decode_image(raw, settings):
    if not raw:
        raise APIError(400, "Empty file", "empty_file")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            image_format = probe.format
            width, height = probe.size
    except Image.DecompressionBombError as exc:
        raise APIError(413, "Image exceeds pixel limit", "image_too_large") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise APIError(400, "Invalid image", "invalid_image") from exc
    if image_format not in settings.allowed_formats:
        raise APIError(
            415, "Unsupported image format", "unsupported_image_format"
        )
    if width <= 0 or height <= 0:
        raise APIError(400, "Invalid image", "invalid_image")
    if (
        width * height > settings.max_image_pixels
        or max(width, height) > settings.max_image_dimension
    ):
        raise APIError(413, "Image exceeds pixel limit", "image_too_large")
    try:
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise APIError(400, "Invalid image", "invalid_image") from exc
    if image is None:
        raise APIError(400, "Invalid image", "invalid_image")
    if image.shape[0] * image.shape[1] > settings.max_image_pixels:
        raise APIError(413, "Image exceeds pixel limit", "image_too_large")
    return image


def create_app(settings=None, pool_factory=None):
    settings = settings or Settings.from_env()
    pool_factory = pool_factory or OCREnginePool.from_settings

    @asynccontextmanager
    async def lifespan(app):
        configure_logging(settings.log_level)
        if not settings.auth_configured:
            logger.error(
                "ocr_api_key_not_configured",
                extra={"event": "auth_not_configured"},
            )
        pooled = None
        started = time.perf_counter()
        try:
            pooled = pool_factory(settings)
            app.state.pool = pooled
            await pooled.start()
        except Exception:
            logger.exception(
                "ocr_model_load_failed",
                extra={"event": "model_load_failed"},
            )
            if pooled is not None:
                try:
                    await pooled.close()
                except Exception:
                    pass
            app.state.pool = None
            raise
        logger.info(
            "ocr_engine_loaded",
            extra={
                "event": "model_loaded",
                "workers": settings.engine_workers,
                "det_threads": settings.det_threads,
                "rec_threads": settings.rec_threads,
                "load_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        try:
            yield
        finally:
            current = getattr(app.state, "pool", None)
            app.state.pool = None
            if current is not None:
                await current.close()
            logger.info("ocr_engine_stopped", extra={"event": "model_unloaded"})

    show_docs = settings.docs_enabled
    app = FastAPI(
        title=settings.model_name,
        version=settings.model_version,
        description=(
            "Fine-tuned Tamil and English OCR API based on PaddleOCR PP-OCRv5.\n\n"
            "**Model Developer:** Nithin V S\n\n"
            "**Role:** AI/ML Intern\n\n"
            "**Organization:** VDart Academy"
        ),
        docs_url="/docs" if show_docs else None,
        redoc_url="/redoc" if show_docs else None,
        openapi_url="/openapi.json" if show_docs else None,
        lifespan=lifespan,
    )
    app.state.settings = settings

    @app.exception_handler(APIError)
    async def api_error_handler(request, exc):
        rid = _request_id(request)
        return _error_response(
            exc.status_code,
            exc.message,
            exc.code,
            rid,
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request, exc):
        rid = _request_id(request)
        detail = exc.detail
        message = detail if isinstance(detail, str) else "Request failed"
        code = _HTTP_ERROR_CODES.get(exc.status_code, "http_error")
        response = _error_response(
            exc.status_code,
            message,
            code,
            rid,
            detail=detail,
            headers=dict(exc.headers or {}),
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request, exc):
        rid = _request_id(request)
        safe_errors = [
            {
                "loc": list(error.get("loc", ())),
                "msg": error.get("msg", ""),
                "type": error.get("type", ""),
            }
            for error in exc.errors()
        ]
        return _error_response(
            422,
            "Request validation failed",
            "validation_error",
            rid,
            detail=safe_errors,
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = resolve_request_id(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        response = None
        try:
            content_length = request.headers.get("content-length")
            if (
                request.method == "POST"
                and request.url.path == "/ocr"
                and content_length
            ):
                try:
                    declared_length = int(content_length)
                except ValueError:
                    declared_length = 0
                if declared_length > settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES:
                    raise APIError(
                        413,
                        f"Image exceeds {settings.max_upload_bytes} bytes",
                        "file_too_large",
                    )
            response = await call_next(request)
            status_code = response.status_code
        except APIError as exc:
            response = _error_response(
                exc.status_code,
                exc.message,
                exc.code,
                request_id,
                headers=exc.headers,
            )
            status_code = exc.status_code
        except Exception:
            logger.exception(
                "unhandled_exception",
                extra={"event": "unhandled_exception", "request_id": request_id},
            )
            response = _error_response(
                500, "Internal server error", "internal_error", request_id
            )
            status_code = 500
        response.headers["X-Request-ID"] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        log_level = logging.DEBUG if request.url.path == "/health" else logging.INFO
        logger.log(
            log_level,
            "http_request",
            extra={
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @app.get("/health", tags=["system"], summary="Service health check")
    async def health(request: Request):
        current_settings = request.app.state.settings
        pool = getattr(request.app.state, "pool", None)
        engine_ready = bool(pool is not None and getattr(pool, "ready", False))
        healthy = engine_ready and current_settings.auth_configured
        body = {
            "status": "ok" if healthy else "unavailable",
            "model": current_settings.model_name,
            "version": current_settings.model_version,
            "ocr_ready": engine_ready,
        }
        return JSONResponse(status_code=200 if healthy else 503, content=body)

    @app.post("/ocr", tags=["ocr"], summary="Extract text from an image")
    async def ocr(
        request: Request,
        file: UploadFile = File(...),
        x_api_key: str | None = Depends(api_key_header),
    ):
        current_settings = request.app.state.settings
        request_id = _request_id(request)
        _authenticate(x_api_key, current_settings)
        try:
            raw = await file.read(current_settings.max_upload_bytes + 1)
        finally:
            await file.close()
        if len(raw) > current_settings.max_upload_bytes:
            raise APIError(
                413,
                f"Image exceeds {current_settings.max_upload_bytes} bytes",
                "file_too_large",
            )
        image = _decode_image(raw, current_settings)
        pool = getattr(request.app.state, "pool", None)
        if pool is None or not getattr(pool, "ready", False):
            raise APIError(503, "OCR engine is not ready", "not_ready")
        started = time.perf_counter()
        try:
            result = await pool.recognize(
                image,
                timeout_seconds=current_settings.inference_timeout_seconds,
            )
        except PoolSaturatedError as exc:
            raise APIError(
                503,
                "OCR service is busy, retry later",
                "service_busy",
                headers={"Retry-After": "1"},
            ) from exc
        except InferenceTimeoutError as exc:
            raise APIError(
                504, "OCR processing timed out", "inference_timeout"
            ) from exc
        elapsed = time.perf_counter() - started
        payload = dict(result)
        payload["success"] = True
        payload["elapsed_seconds"] = round(elapsed, 3)
        payload["model"] = current_settings.model_name
        payload["model_version"] = current_settings.model_version
        payload["request_id"] = request_id
        return payload

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8001"))
    uvicorn.run(app, host=host, port=port)
