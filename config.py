import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL_NAME = "TSR OCR V2"
DEFAULT_MODEL_VERSION = "2.0.0"
DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_IMAGE_PIXELS = 25_000_000
DEFAULT_MAX_IMAGE_DIMENSION = 20_000
DEFAULT_ALLOWED_FORMATS = ("PNG", "JPEG", "WEBP", "BMP", "TIFF")


def _parse_int(name, default, minimum=None, maximum=None):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Environment variable {name} must be <= {maximum}")
    return value


def _parse_float(name, default, minimum=None, maximum=None):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Environment variable {name} must be <= {maximum}")
    return value


def _parse_bool(name, default):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Environment variable {name} must be a boolean")


def _parse_list(name, default=()):
    raw = os.environ.get(name)
    if raw is None:
        return tuple(default)
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_log_level(name, default="INFO"):
    raw = os.environ.get(name, default)
    level = raw.strip().upper()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError(
            f"Environment variable {name} must be one of DEBUG, INFO, WARNING, ERROR, CRITICAL"
        )
    return level


@dataclass(frozen=True)
class Settings:
    api_key: str | None = None
    model_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    max_image_pixels: int = DEFAULT_MAX_IMAGE_PIXELS
    max_image_dimension: int = DEFAULT_MAX_IMAGE_DIMENSION
    engine_workers: int = 1
    max_queued_requests: int = 4
    queue_timeout_seconds: float = 20.0
    inference_timeout_seconds: float = 60.0
    det_threads: int = 2
    rec_threads: int = 2
    docs_enabled: bool = True
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = ()
    model_name: str = DEFAULT_MODEL_NAME
    model_version: str = DEFAULT_MODEL_VERSION
    allowed_formats: tuple[str, ...] = DEFAULT_ALLOWED_FORMATS

    @property
    def auth_configured(self):
        return bool(self.api_key)

    @classmethod
    def from_env(cls):
        raw_api_key = os.environ.get("OCR_API_KEY")
        api_key = raw_api_key.strip() if raw_api_key is not None else None
        if not api_key:
            api_key = None

        raw_model_root = os.environ.get("OCR_MODEL_ROOT")
        model_root = (
            Path(raw_model_root).expanduser()
            if raw_model_root and raw_model_root.strip()
            else Path(__file__).resolve().parent
        )

        return cls(
            api_key=api_key,
            model_root=model_root,
            max_upload_bytes=_parse_int(
                "OCR_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES, minimum=1
            ),
            max_image_pixels=_parse_int(
                "OCR_MAX_IMAGE_PIXELS", DEFAULT_MAX_IMAGE_PIXELS, minimum=1
            ),
            max_image_dimension=_parse_int(
                "OCR_MAX_IMAGE_DIMENSION", DEFAULT_MAX_IMAGE_DIMENSION, minimum=1
            ),
            engine_workers=_parse_int(
                "OCR_ENGINE_WORKERS", 1, minimum=1, maximum=16
            ),
            max_queued_requests=_parse_int(
                "OCR_MAX_QUEUED_REQUESTS", 4, minimum=0, maximum=100
            ),
            queue_timeout_seconds=_parse_float(
                "OCR_QUEUE_TIMEOUT_SECONDS", 20.0, minimum=0.1, maximum=600.0
            ),
            inference_timeout_seconds=_parse_float(
                "OCR_INFERENCE_TIMEOUT_SECONDS", 60.0, minimum=0.1, maximum=600.0
            ),
            det_threads=_parse_int("OCR_DET_THREADS", 2, minimum=1, maximum=64),
            rec_threads=_parse_int("OCR_REC_THREADS", 2, minimum=1, maximum=64),
            docs_enabled=_parse_bool("OCR_DOCS_ENABLED", True),
            log_level=_parse_log_level("OCR_LOG_LEVEL", "INFO"),
            cors_origins=_parse_list("OCR_CORS_ORIGINS"),
        )
