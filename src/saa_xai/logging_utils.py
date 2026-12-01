from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys


class StageFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now().strftime("%H:%M:%S")
        stage = getattr(record, "stage", "INFO")
        text = f"[{timestamp}] [{stage}] {record.getMessage()}"
        if record.exc_info:
            text += "\n" + self.formatException(record.exc_info)
        return text


class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "stage": getattr(record, "stage", "INFO"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def build_logger(log_dir: Path, name: str = "saa_xai") -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    close_logger(logger)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    human = StageFormatter()
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(human)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_dir / "execution.log", encoding="utf-8")
    file_handler.setFormatter(human)
    logger.addHandler(file_handler)

    event_handler = logging.FileHandler(log_dir / "events.jsonl", encoding="utf-8")
    event_handler.setFormatter(JsonLineFormatter())
    logger.addHandler(event_handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    """Flush and close every handler (Windows keeps open log files locked)."""
    for handler in list(logger.handlers):
        try:
            handler.flush(); handler.close()
        except Exception:
            pass
        logger.removeHandler(handler)


def log(logger: logging.Logger, stage: str, message: str) -> None:
    logger.info(message, extra={"stage": stage})
