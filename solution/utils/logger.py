"""Logging that cannot leak developer-only text.

Logs get ticket IDs, counts, scores and error categories. Never log prediction bodies,
`technical_solution`, prompts or LLM responses: they may contain developer-only content.
`safe_exc` reduces an exception to its class name and a short, scrubbed message.
"""
from __future__ import annotations

import logging
import os
import re

_SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|Bearer\s+[A-Za-z0-9._\-]+|api[_-]?key\s*[=:]\s*\S+)", re.I)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=os.environ.get("LOG_LEVEL", "WARNING").upper(),
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logger


def scrub(text: str, limit: int = 160) -> str:
    return _SECRET_RE.sub("[redacted]", str(text))[:limit]


def safe_exc(exc: BaseException) -> str:
    """Exception summary that is safe to store in a prediction's debug block or a log line."""
    return f"{type(exc).__name__}: {scrub(exc)}"
