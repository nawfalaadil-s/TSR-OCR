import json
import logging
import re
import sys
import uuid
from datetime import datetime, timezone

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_EXTRA_FIELDS = (
    "event",
    "request_id",
    "method",
    "path",
    "status_code",
    "duration_ms",
    "workers",
    "det_threads",
    "rec_threads",
    "load_ms",
)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level="INFO"):
    numeric_level = getattr(logging, str(level).upper(), logging.INFO)
    logger = logging.getLogger("tsr_ocr")
    logger.setLevel(numeric_level)
    logger.propagate = False
    for handler in list(logger.handlers):
        if getattr(handler, "_tsr_ocr_json", False):
            logger.removeHandler(handler)
            handler.close()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    handler._tsr_ocr_json = True
    logger.addHandler(handler)


def resolve_request_id(value):
    if value and REQUEST_ID_PATTERN.fullmatch(value):
        return value
    return uuid.uuid4().hex
