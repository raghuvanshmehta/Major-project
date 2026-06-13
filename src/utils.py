"""Shared utilities for logging, paths, and persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"


def ensure_project_dirs() -> None:
    """Create project runtime directories if they do not already exist."""
    for directory in (DATA_DIR, MODEL_DIR, LOG_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(name: str = "stock_price_ann") -> logging.Logger:
    """Configure and return an application logger."""
    ensure_project_dirs()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(LOG_DIR / "training.log", encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def save_json(data: dict[str, Any], path: Path) -> None:
    """Save a dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON data from disk."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_pickle(obj: Any, path: Path) -> None:
    """Persist a Python object with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_pickle(path: Path) -> Any:
    """Load a Python object saved with joblib."""
    return joblib.load(path)


def safe_ticker_name(ticker: str) -> str:
    """Return a filesystem-safe representation of a stock ticker."""
    return ticker.upper().replace(".", "_").replace("-", "_")

