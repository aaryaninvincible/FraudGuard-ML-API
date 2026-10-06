"""
Pydantic v2 schemas and validation contracts for FraudGuard ML API.
"""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    transaction_id: Optional[str] = Field(
        default="tx_sample_001",
        description="Unique identifier for the transaction event."
    )
    transaction_amount: float = Field(
        ...,
        gt=0.0,
        le=1_000_000.0,
        description="Monetary transaction amount in USD.",
        examples=[149.50]
    )
    transaction_hour: int = Field(
        ...,
        ge=0,
        le=23,
        description="Hour of the day in UTC (0 to 23).",
        examples=[14]
    )
    distance_from_home_km: float = Field(
        ...,
        ge=0.0,
        le=40_000.0,
        description="Geodesic distance between transaction location and cardholder billing home.",
        examples=[8.5]
    )
    distance_from_last_tx_km: float = Field(
        ...,
        ge=0.0,
        le=40_000.0,
        description="Geodesic distance between this transaction and the cardholder's previous transaction.",
        examples=[3.2]
    )
    time_since_last_tx_min: float = Field(
        ...,
        ge=0.0,
        le=525_600.0,
        description="Elapsed time since last recorded transaction in minutes.",
        examples=[180.0]
    )
    device_trust_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Client device fingerprint trust score (0.0=untrusted/emulator, 1.0=verified secure hardware).",
        examples=[0.92]
    )
    foreign_transaction: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 if transaction is cross-border/international, 0 if domestic.",
        examples=[0]
    )
    high_risk_merchant: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 if merchant category code belongs to high-risk sectors (crypto, wire, unregulated gaming).",
        examples=[0]
    )
    is_online_order: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 for Card-Not-Present e-commerce transaction, 0 for physical POS.",
        examples=[1]
    )
    prev_chargeback_count: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Historical number of chargebacks or fraud disputes associated with this cardholder.",
        examples=[0]
    )
    spending_velocity_zscore: float = Field(
        default=0.0,
        ge=-10.0,
        le=25.0,
        description="Standardized Z-score of transaction amount relative to cardholder 30-day historical moving average.",
        examples=[0.25]
    )
    card_present: int = Field(
        default=0,
        ge=0,
        le=1,
        description="1 if physical card chip/NFC was read, 0 otherwise.",
        examples=[0]
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "transaction_id": "tx_demo_safe_984",
                "transaction_amount": 42.80,
                "transaction_hour": 15,
                "distance_from_home_km": 4.2,
                "distance_from_last_tx_km": 1.5,
                "time_since_last_tx_min": 240.0,
                "device_trust_score": 0.95,
                "foreign_transaction": 0,
                "high_risk_merchant": 0,
                "is_online_order": 0,
                "prev_chargeback_count": 0,
                "spending_velocity_zscore": -0.15,
                "card_present": 1
            }
        }
    }


class BatchTransactionInput(BaseModel):
    transactions: List[TransactionInput] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of transactions for high-throughput batch evaluation."
    )


class RiskFactor(BaseModel):
    feature: str
    observed_value: Any
    baseline_value: Any
    impact_direction: str
    risk_contribution: float
    description: str


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., description="Calibrated probability of fraud in [0.0, 1.0].")
    risk_score: int = Field(..., description="Integer risk score scaled from 0 to 1000.")
    risk_tier: str = Field(..., description="Risk tier: LOW, MEDIUM, HIGH, or CRITICAL.")
    decision: str = Field(..., description="Automated business policy decision: APPROVE, MANUAL_REVIEW, or DECLINE.")
    confidence: float = Field(..., description="Decision confidence certainty.")
    top_risk_factors: List[RiskFactor] = Field(default_factory=list, description="Top influential risk signals.")
    latency_ms: float = Field(..., description="Inference latency in milliseconds.")
    timestamp: str


class BatchPredictionResponse(BaseModel):
    total_transactions: int
    approved_count: int
    review_count: int
    declined_count: int
    average_fraud_probability: float
    total_latency_ms: float
    average_latency_per_tx_ms: float
    predictions: List[PredictionResponse]


class ExplainResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    decision: str
    risk_tier: str
    risk_score: int
    top_attributions: List[RiskFactor]
    summary_verdict: str
    raw_feature_values: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    version: str
    model_loaded: bool
    uptime_seconds: float
    total_predictions_served: int
    avg_latency_ms: float


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    framework: str
    training_timestamp: str
    metrics: Dict[str, float]
    features: List[str]
    decision_thresholds: Dict[str, float]
