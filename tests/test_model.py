"""
Unit tests for FraudGuard model predictor, feature transformations, and inference consistency.
"""

import pytest
import pandas as pd
import numpy as np
from app.services.predictor import predictor_service
from app.api.v1.schemas import TransactionInput


def test_predictor_loaded():
    """Verify model, scaler, and metadata are correctly loaded in memory."""
    assert predictor_service.is_loaded is True
    assert predictor_service.model is not None
    assert predictor_service.preprocessor is not None
    assert len(predictor_service.feature_names) > 0
    assert "metrics" in predictor_service.metadata


def test_feature_engineering_integrity():
    """Ensure custom spatial and velocity feature engineering works consistently."""
    df_raw = pd.DataFrame([{
        "transaction_amount": 100.0,
        "transaction_hour": 3,
        "distance_from_home_km": 10.0,
        "distance_from_last_tx_km": 50.0,
        "time_since_last_tx_min": 30.0,
        "device_trust_score": 0.5,
        "foreign_transaction": 1,
        "high_risk_merchant": 0,
        "is_online_order": 1,
        "prev_chargeback_count": 0,
        "spending_velocity_zscore": 0.5,
        "card_present": 0
    }])
    
    df_feat = predictor_service.engineer_features(df_raw)
    
    # Check that engineered columns exist
    assert "travel_speed_kmh" in df_feat.columns
    assert "amount_velocity_ratio" in df_feat.columns
    assert "device_risk_penalty" in df_feat.columns
    assert "is_night_transaction" in df_feat.columns
    
    # Check computed values
    # speed = 50 / 0.5 hr = 100 km/h
    assert np.isclose(df_feat["travel_speed_kmh"].iloc[0], 100.0, atol=1.0)
    # night transaction hour = 3 -> 1.0
    assert df_feat["is_night_transaction"].iloc[0] == 1.0


def test_safe_transaction_low_risk():
    """Legitimate local purchase should yield low fraud probability and APPROVE decision."""
    safe_tx = TransactionInput(
        transaction_id="tx_test_safe",
        transaction_amount=25.50,
        transaction_hour=14,
        distance_from_home_km=2.0,
        distance_from_last_tx_km=1.0,
        time_since_last_tx_min=240.0,
        device_trust_score=0.98,
        foreign_transaction=0,
        high_risk_merchant=0,
        is_online_order=0,
        prev_chargeback_count=0,
        spending_velocity_zscore=-0.2,
        card_present=1
    )
    
    result = predictor_service.predict_single(safe_tx)
    assert 0.0 <= result.fraud_probability <= 1.0
    assert result.decision == "APPROVE"
    assert result.risk_tier == "LOW"
    assert result.risk_score < 300


def test_extreme_fraud_high_risk():
    """Impossible travel with high amount and low trust must trigger elevated risk and DECLINE."""
    fraud_tx = TransactionInput(
        transaction_id="tx_test_fraud",
        transaction_amount=7500.0,
        transaction_hour=3,
        distance_from_home_km=3500.0,
        distance_from_last_tx_km=2800.0,
        time_since_last_tx_min=10.0,
        device_trust_score=0.05,
        foreign_transaction=1,
        high_risk_merchant=1,
        is_online_order=1,
        prev_chargeback_count=3,
        spending_velocity_zscore=5.5,
        card_present=0
    )
    
    result = predictor_service.predict_single(fraud_tx)
    assert result.fraud_probability > 0.70
    assert result.decision == "DECLINE"
    assert result.risk_tier in ["HIGH", "CRITICAL"]
    assert result.risk_score > 700
    assert len(result.top_risk_factors) > 0


def test_batch_vectorization():
    """Verify batch inference handles multiple records efficiently with matched length."""
    txs = [
        TransactionInput(
            transaction_id=f"tx_batch_{i}",
            transaction_amount=50.0 + i * 10,
            transaction_hour=12,
            distance_from_home_km=5.0,
            distance_from_last_tx_km=2.0,
            time_since_last_tx_min=60.0,
            device_trust_score=0.9,
            foreign_transaction=0,
            high_risk_merchant=0,
            is_online_order=1,
            prev_chargeback_count=0,
            spending_velocity_zscore=0.0,
            card_present=0
        )
        for i in range(15)
    ]
    
    batch_res = predictor_service.predict_batch(txs)
    assert batch_res.total_transactions == 15
    assert len(batch_res.predictions) == 15
    assert batch_res.approved_count + batch_res.review_count + batch_res.declined_count == 15
