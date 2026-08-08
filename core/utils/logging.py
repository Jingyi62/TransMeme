"""Unified logging."""

import logging
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "meme_transcreation",
    level: str = "INFO",
    log_dir: Optional[str] = None,
) -> logging.Logger:
    """Setup module logger."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    logging.getLogger().setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(h)
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(Path(log_dir) / "transcreation.log", encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
            logger.addHandler(fh)
            root = logging.getLogger()
            if not any(isinstance(handler, logging.FileHandler) and getattr(handler, "baseFilename", "").endswith("transcreation.log") for handler in root.handlers):
                root.addHandler(fh)
    return logger
