"""
Logging setup for the LLM Information Cascade experiment.

Creates a logger that writes to both the console and a timestamped file
under logs/. Call setup_logging() once at the start of a run.
"""

import logging
import os
from datetime import datetime


def setup_logging(prefix: str = "run") -> logging.Logger:
    """
    Configure and return the root 'cascade' logger.

    Handlers:
      - StreamHandler  → stdout (INFO and above)
      - FileHandler    → logs/<prefix>_YYYYMMDD_HHMMSS.log (DEBUG and above)

    Safe to call multiple times; handlers are only added once.
    """
    logger = logging.getLogger("cascade")
    if logger.handlers:
        return logger  # Already configured

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-8s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console: INFO and above
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File: DEBUG and above (captures everything)
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join("logs", f"{prefix}_{timestamp}.log")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info("Logging initialised → %s", log_path)
    return logger


def get_logger() -> logging.Logger:
    """Return the cascade logger (must call setup_logging first)."""
    return logging.getLogger("cascade")
