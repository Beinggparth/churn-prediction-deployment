"""Request / response contracts. Pydantic enforces types and ranges before any model code runs."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    # Reject unknown keys instead of silently ignoring them.
    model_config = ConfigDict(extra="forbid")

    tenure_months: int = Field(
        strict=True, ge=0, le=120,
        description="Months the customer has been subscribed (whole number, 0-120).",
        examples=[12],
    )
    monthly_charges_usd: float = Field(
        strict=True, ge=0, le=500, allow_inf_nan=False,
        description="Monthly bill in USD (0-500).",
        examples=[70.0],
    )


class PredictionResponse(BaseModel):
    churn_probability: float = Field(description="Model probability that the customer churns (0-1).")
    prediction: Literal[0, 1] = Field(description="1 = predicted to churn, 0 = predicted to stay.")
    risk_level: Literal["low", "medium", "high"]
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    status: Literal["ready"]
    model_version: str
