import json
import logging

from datetime import datetime, timezone
from threading import Lock

from src.config import LOG_PATH


lock = Lock()


def log_request(
    request_id,
    endpoint,
    method,
    status_code,
    latency_ms,
    model_version,
    cluster=None,
    strength=None,
    cold_start=False
):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "endpoint": endpoint,
        "method": method,
        "status_code": status_code,
        "latency_ms": round(latency_ms, 2),
        "model_version": model_version,
        "cluster": cluster,
        "strength": strength,
        "cold_start": cold_start
    }

    try:
        with lock:
            LOG_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(LOG_PATH, "a", encoding="utf-8") as file:
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

    except OSError:
        logging.exception("Ошибка записи лога")