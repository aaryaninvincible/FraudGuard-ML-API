"""
FastAPI route definitions for API v1: /predict, /predict/batch, /explain, /health, /model-info, /metrics.
"""

from fastapi import APIRouter, HTTPException, status
from app.api.v1.schemas import (
    TransactionInput,
    BatchTransactionInput,
    PredictionResponse,
    BatchPredictionResponse,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse
)
from app.services.predictor import predictor_service
from app.core.config import settings

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service Health & Diagnostic Status",
    description="Returns real-time health, loaded model status, and operational latency statistics."
)
def get_health():
    stats = predictor_service.get_operational_stats()
    return HealthResponse(
        status="healthy" if predictor_service.is_loaded else "degraded",
        version=settings.VERSION,
        model_loaded=predictor_service.is_loaded,
        uptime_seconds=stats["uptime_seconds"],
        total_predictions_served=stats["total_predictions"],
        avg_latency_ms=stats["avg_latency_ms"]
    )


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Model Architecture & Validation Metrics",
    description="Returns model metadata, performance metrics (AUC-ROC, F1, PR-AUC), and threshold configs."
)
def get_model_info():
    if not predictor_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded."
        )
    meta = predictor_service.metadata
    return ModelInfoResponse(
        model_name=meta.get("model_name", "FraudGuard Model"),
        model_version=meta.get("model_version", "1.0.0"),
        framework=meta.get("framework", "scikit-learn"),
        training_timestamp=meta.get("training_timestamp", ""),
        metrics=meta.get("metrics", {}),
        features=meta.get("input_features", []),
        decision_thresholds=meta.get("decision_thresholds", {})
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Real-Time Single Transaction Fraud Assessment",
    description="Evaluates a single financial transaction in real-time, returning probability, decision, and risk signals."
)
def predict_transaction(transaction: TransactionInput):
    try:
        return predictor_service.predict_single(transaction)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(e)}"
        )


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="High-Throughput Batch Transaction Scoring",
    description="Vectorized batch inference supporting up to 1,000 transactions with summary statistics."
)
def predict_batch_transactions(batch_input: BatchTransactionInput):
    if len(batch_input.transactions) > settings.MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch size exceeds maximum limit of {settings.MAX_BATCH_SIZE} transactions."
        )
    try:
        return predictor_service.predict_batch(batch_input.transactions)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch inference failed: {str(e)}"
        )


@router.post(
    "/explain",
    response_model=ExplainResponse,
    summary="Transaction Risk Explainability & Attribution",
    description="Provides localized feature attribution and audit narrative explaining why a transaction was flagged."
)
def explain_transaction_risk(transaction: TransactionInput):
    try:
        return predictor_service.explain_transaction(transaction)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Explainability computation failed: {str(e)}"
        )


@router.get(
    "/metrics",
    summary="Prometheus / Operational Metrics",
    description="Lightweight metrics endpoint for observability and uptime monitoring."
)
def get_metrics():
    stats = predictor_service.get_operational_stats()
    return {
        "status": "UP",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "environment": settings.ENVIRONMENT,
        "total_requests": stats["total_predictions"],
        "avg_latency_ms": stats["avg_latency_ms"],
        "uptime_seconds": stats["uptime_seconds"]
    }
