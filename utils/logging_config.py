"""
utils/logging_config.py — Structured JSON logging for all nodes.
"""

import json
import logging
import os
from datetime import datetime, timezone


class _JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON for easy parsing / grep."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "node": getattr(record, "node", record.name),
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def _configure_root() -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    root.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(_JSONFormatter())
    root.addHandler(handler)


_configure_root()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def node_logger(node_name: str) -> logging.Logger:
    """Return a logger pre-tagged with the node name."""
    logger = logging.getLogger(f"image_eval.{node_name}")
    # Inject 'node' into every record emitted by this logger
    old_factory = logging.getLogRecordFactory()

    def _factory(*args, **kwargs):
        record = old_factory(*args, **kwargs)
        record.node = node_name
        return record

    # Only patch once
    if not getattr(logger, "_node_patched", False):
        logging.setLogRecordFactory(_factory)
        logger._node_patched = True  # type: ignore[attr-defined]
    return logger
