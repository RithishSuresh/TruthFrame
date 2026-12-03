"""Structured logging setup for TruthFrame AI."""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application logging without exposing sensitive internals to clients."""
    logger = logging.getLogger("truthframe")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


logger = setup_logging()
