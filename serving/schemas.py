"""Pydantic v2 request/response schemas for the online API."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChurnPredictionRequest(BaseModel):
    """One subscriber snapshot. Unknown fields are rejected; telemetry may be null;
    category strings are free text so unseen levels reach the encoder (handled as 'unknown')."""
    model_config = ConfigDict(extra="forbid")

    subscriber_id: str = Field(min_length=1, max_length=64)
    tenure_months: float = Field(ge=0, le=600)
    monthly_charges: float = Field(ge=0, le=1_000_000)
    total_charges: Optional[float] = Field(default=None, ge=0, le=1e9)
    avg_weekly_sessions: Optional[float] = Field(default=None, ge=0, le=100_000)
    support_tickets_30d: int = Field(ge=0, le=10_000)
    payment_failures_90d: int = Field(ge=0, le=10_000)
    days_since_last_login: Optional[float] = Field(default=None, ge=0, le=100_000)
    auto_pay_enabled: Literal[0, 1]
    discount_active: Literal[0, 1]
    contract_type: str = Field(min_length=1, max_length=50)
    plan_tier: str = Field(min_length=1, max_length=50)
    billing_channel: str = Field(min_length=1, max_length=50)
    region: str = Field(min_length=1, max_length=50)


class ChurnPredictionResponse(BaseModel):
    subscriber_id: str
    churn_probability: float
    predicted_churn: bool
    risk_tier: Literal["low", "medium", "high"]
    model_used: str
    used_fallback: bool
    fallback_reason: Optional[str] = None
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    model: str
    threshold: float
    fallback_active: bool
    detail: Optional[str] = None
