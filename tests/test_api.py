"""
Integration and functional API tests for FastAPI endpoints, validation contracts, and error handling.
"""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    """GET /api/v1/health should return 200 with online status."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert "version" in data
    assert "uptime_seconds" in data


def test_model_info_endpoint():
    """GET /api/v1/model-info should return model metadata and validation metrics."""
    response = client.get("/api/v1/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "metrics" in data
    assert data["metrics"]["roc_auc"] >= 0.95
    assert len(data["features"]) > 0
    assert "decision_thresholds" in data


def test_predict_single_valid():
    """POST /api/v1/predict with valid payload should return prediction response."""
    payload = {
        "transaction_id": "tx_api_test_01",
        "transaction_amount": 75.0,
        "transaction_hour": 16,
        "distance_from_home_km": 5.2,
        "distance_from_last_tx_km": 2.1,
        "time_since_last_tx_min": 120.0,
        "device_trust_score": 0.92,
        "foreign_transaction": 0,
        "high_risk_merchant": 0,
        "is_online_order": 0,
        "prev_chargeback_count": 0,
        "spending_velocity_zscore": 0.1,
        "card_present": 1
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_id"] == "tx_api_test_01"
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["decision"] in ["APPROVE", "MANUAL_REVIEW", "DECLINE"]
    assert "latency_ms" in data
    assert isinstance(data["top_risk_factors"], list)


def test_predict_validation_errors():
    """POST /api/v1/predict should reject invalid data types and out-of-bound values."""
    # Negative amount
    bad_payload = {
        "transaction_amount": -50.0,
        "transaction_hour": 14,
        "distance_from_home_km": 5.0,
        "distance_from_last_tx_km": 2.0,
        "time_since_last_tx_min": 60.0,
        "device_trust_score": 0.8,
        "foreign_transaction": 0,
        "high_risk_merchant": 0,
        "is_online_order": 1
    }
    response = client.post("/api/v1/predict", json=bad_payload)
    assert response.status_code == 422

    # Hour > 23
    bad_hour_payload = bad_payload.copy()
    bad_hour_payload["transaction_amount"] = 50.0
    bad_hour_payload["transaction_hour"] = 29
    response = client.post("/api/v1/predict", json=bad_hour_payload)
    assert response.status_code == 422

    # Trust score > 1.0
    bad_trust_payload = bad_payload.copy()
    bad_trust_payload["transaction_amount"] = 50.0
    bad_trust_payload["device_trust_score"] = 1.5
    response = client.post("/api/v1/predict", json=bad_trust_payload)
    assert response.status_code == 422


def test_predict_batch_endpoint():
    """POST /api/v1/predict/batch should score multiple items with summary stats."""
    tx = {
        "transaction_amount": 120.0,
        "transaction_hour": 12,
        "distance_from_home_km": 3.0,
        "distance_from_last_tx_km": 1.5,
        "time_since_last_tx_min": 90.0,
        "device_trust_score": 0.88,
        "foreign_transaction": 0,
        "high_risk_merchant": 0,
        "is_online_order": 1,
        "prev_chargeback_count": 0,
        "spending_velocity_zscore": 0.0,
        "card_present": 0
    }
    payload = {"transactions": [tx, tx, tx]}
    response = client.post("/api/v1/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_transactions"] == 3
    assert len(data["predictions"]) == 3
    assert data["average_latency_per_tx_ms"] >= 0.0


def test_explain_endpoint():
    """POST /api/v1/explain returns local feature attributions and audit narrative."""
    payload = {
        "transaction_id": "tx_audit_881",
        "transaction_amount": 3400.0,
        "transaction_hour": 2,
        "distance_from_home_km": 1500.0,
        "distance_from_last_tx_km": 800.0,
        "time_since_last_tx_min": 15.0,
        "device_trust_score": 0.15,
        "foreign_transaction": 1,
        "high_risk_merchant": 1,
        "is_online_order": 1,
        "prev_chargeback_count": 2,
        "spending_velocity_zscore": 4.1,
        "card_present": 0
    }
    response = client.post("/api/v1/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["transaction_id"] == "tx_audit_881"
    assert "summary_verdict" in data
    assert len(data["top_attributions"]) > 0
    assert "raw_feature_values" in data


def test_dashboard_and_docs_available():
    """GET / and GET /docs must be accessible."""
    res_dash = client.get("/")
    assert res_dash.status_code == 200
    assert "FraudGuard" in res_dash.text

    res_docs = client.get("/docs")
    assert res_docs.status_code == 200
