"""Runtime configuration, read from environment variables with safe defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    model_path: Path
    metadata_path: Path
    max_body_bytes: int
    log_level: str


def get_settings() -> Settings:
    return Settings(
        model_path=Path(os.environ.get("MODEL_PATH", ROOT / "model" / "churn_pipeline.joblib")),
        metadata_path=Path(os.environ.get("METADATA_PATH", ROOT / "model" / "model_metadata.json")),
        max_body_bytes=int(os.environ.get("MAX_BODY_BYTES", "1024")),
        log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    )
