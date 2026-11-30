"""Model loading + inference. The API layer never touches scikit-learn directly."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn

logger = logging.getLogger(__name__)

HIGH_MIN = 0.5


def risk_level(probability: float, threshold: float) -> str:
    """low: below the model's decision threshold; medium: flagged but < 50%; high: >= 50%."""
    if probability < threshold:
        return "low"
    if probability < HIGH_MIN:
        return "medium"
    return "high"


class ModelIntegrityError(RuntimeError):
    """Raised when the model file does not match the checksum recorded at training time."""


class ChurnModel:
    """Wraps the saved sklearn Pipeline (StandardScaler + LogisticRegression) and its metadata."""

    def __init__(self, pipeline: Any, metadata: dict[str, Any]) -> None:
        self.pipeline = pipeline
        self.metadata = metadata
        self.features: list[str] = metadata["features"]
        self.threshold: float = float(metadata["threshold"])
        self.version: str = metadata["model_version"]
        self.limits: dict[str, list[float]] = metadata["input_limits"]

    @classmethod
    def load(cls, model_path: Path, metadata_path: Path) -> "ChurnModel":
        metadata = json.loads(Path(metadata_path).read_text())
        raw = Path(model_path).read_bytes()

        # joblib uses pickle, which can execute code on load. We only ever load our own artifact,
        # and we verify its SHA-256 against the metadata before deserialising it.
        digest = hashlib.sha256(raw).hexdigest()
        expected = metadata["artifact"]["sha256"]
        if digest != expected:
            raise ModelIntegrityError("Model file checksum does not match model_metadata.json")

        trained_with = metadata.get("framework", {}).get("scikit_learn")
        if trained_with and trained_with != sklearn.__version__:
            logger.warning(
                "scikit-learn version mismatch: trained with %s, running %s. "
                "Retrain with `python scripts/train_model.py` if results look wrong.",
                trained_with, sklearn.__version__,
            )

        pipeline = joblib.load(io.BytesIO(raw))
        logger.info("Loaded model %s (%d features)", metadata["model_version"], len(metadata["features"]))
        return cls(pipeline, metadata)

    def predict(self, tenure_months: int | float, monthly_charges_usd: int | float) -> dict[str, Any]:
        values = {"tenure_months": tenure_months, "monthly_charges_usd": monthly_charges_usd}
        # Defence in depth: the API already validated, but this class must be safe on its own.
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            low, high = self.limits[name]
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low:g} and {high:g}")

        # Column order must match training exactly.
        row = np.array([[values[name] for name in self.features]], dtype=float)
        probability = float(self.pipeline.predict_proba(row)[0, 1])
        return {
            "churn_probability": round(probability, 4),
            "prediction": int(probability >= self.threshold),
            "risk_level": risk_level(probability, self.threshold),
            "model_version": self.version,
        }

    def info(self) -> dict[str, Any]:
        m = self.metadata
        return {
            "model_name": m["model_name"],
            "model_version": m["model_version"],
            "trained_at_utc": m["trained_at_utc"],
            "features": m["features"],
            "threshold": m["threshold"],
            "input_limits": m["input_limits"],
            "training_data": m["training_data"],
            "metrics": m["metrics"],
            "artifact_sha256": m["artifact"]["sha256"],
            "disclaimer": m["disclaimer"],
        }
