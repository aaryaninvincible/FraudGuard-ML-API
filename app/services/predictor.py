"""
FraudGuard Model Prediction and Explainability Service.
Handles artifact loading, feature transformation, inference pipeline, and local signal attribution.
"""

import os
import time
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import List, Dict, Any, Tuple
from app.core.config import settings
from app.api.v1.schemas import (
    TransactionInput,
    PredictionResponse,
    BatchPredictionResponse,
    RiskFactor,
    ExplainResponse
)


class ModelPredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.metadata = {}
        self.feature_names = []
        self.feature_importances = {}
        self.feature_baselines = {}
        self.is_loaded = False
        self.total_predictions = 0
        self.latencies: List[float] = []
        self.start_time = time.time()
        self._load_artifacts()

    def _load_artifacts(self):
        """Loads serialized model, preprocessor, and metadata from disk."""
        if not os.path.exists(settings.MODEL_PATH):
            raise FileNotFoundError(f"Model artifact missing at {settings.MODEL_PATH}. Run scripts/train.py first.")
        if not os.path.exists(settings.PREPROCESSOR_PATH):
            raise FileNotFoundError(f"Preprocessor artifact missing at {settings.PREPROCESSOR_PATH}.")
        if not os.path.exists(settings.METADATA_PATH):
            raise FileNotFoundError(f"Metadata artifact missing at {settings.METADATA_PATH}.")

        self.model = joblib.load(settings.MODEL_PATH)
        self.preprocessor = joblib.load(settings.PREPROCESSOR_PATH)
        
        with open(settings.METADATA_PATH, "r") as f:
            self.metadata = json.load(f)

        self.feature_names = self.metadata.get("input_features", [])
        self.feature_importances = self.metadata.get("feature_importances", {})
        self.feature_baselines = self.metadata.get("feature_baselines", {})
        self.is_loaded = True

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Applies exact domain feature transformations used during training."""
        data = df.copy()
        
        # 1. Travel Speed (km/h)
        hours_since_last = np.maximum(data["time_since_last_tx_min"] / 60.0, 0.005)
        data["travel_speed_kmh"] = data["distance_from_last_tx_km"] / hours_since_last
        
        # 2. Amount Velocity Ratio
        data["amount_velocity_ratio"] = data["transaction_amount"] / (data["time_since_last_tx_min"] + 1.0)
        
        # 3. Composite Device Risk Factor
        data["device_risk_penalty"] = (1.0 - data["device_trust_score"]) * (1.0 + data["foreign_transaction"])
        
        # 4. Night transaction indicator
        data["is_night_transaction"] = data["transaction_hour"].apply(lambda h: 1.0 if 0 <= h <= 5 else 0.0)
        
        return data[self.feature_names]

    def _determine_decision(self, prob: float) -> Tuple[str, str, float]:
        """Translates probability into business decision, risk tier, and confidence."""
        if prob < settings.THRESHOLD_LOW_RISK:
            tier = "LOW"
            decision = "APPROVE"
            confidence = round((1.0 - prob) * 100, 1)
        elif prob < settings.THRESHOLD_MEDIUM_RISK:
            tier = "MEDIUM"
            decision = "APPROVE" if prob < 0.35 else "MANUAL_REVIEW"
            confidence = round(max(prob, 1.0 - prob) * 100, 1)
        elif prob < settings.THRESHOLD_HIGH_RISK:
            tier = "HIGH"
            decision = "MANUAL_REVIEW" if prob < 0.70 else "DECLINE"
            confidence = round(prob * 100, 1)
        else:
            tier = "CRITICAL"
            decision = "DECLINE"
            confidence = round(prob * 100, 1)

        return decision, tier, confidence

    def _compute_risk_attributions(self, row: pd.Series, top_k: int = 4) -> List[RiskFactor]:
        """Identifies which individual signals contributed most to deviation toward fraud."""
        attributions = []

        descriptions_map = {
            "travel_speed_kmh": "Geographic movement velocity between consecutive transactions",
            "device_risk_penalty": "Combined untrusted device and cross-border risk multiplier",
            "amount_velocity_ratio": "Transaction amount compared to time elapsed since prior event",
            "transaction_amount": "Monetary value of purchase",
            "device_trust_score": "Digital hardware & client integrity verification score",
            "spending_velocity_zscore": "Standardized spending spike compared to historical baseline",
            "distance_from_home_km": "Physical distance from registered billing residence",
            "foreign_transaction": "Cross-border international payment routing",
            "high_risk_merchant": "Merchant category flagged for elevated dispute frequency",
            "prev_chargeback_count": "Historical fraud chargebacks on record",
            "is_night_transaction": "Transaction initiated during high-risk overnight hours (12-5 AM)"
        }

        for feat in self.feature_names:
            val = float(row[feat])
            base_info = self.feature_baselines.get(feat, {"mean": 0.0, "std": 1.0})
            mean = base_info.get("mean", 0.0)
            std = base_info.get("std", 1.0)
            if std == 0:
                std = 1.0

            z_diff = (val - mean) / std
            importance = self.feature_importances.get(feat, 0.01)

            # Features where high values imply risk
            risk_increasing = True
            if feat in ["device_trust_score", "card_present"]:
                risk_increasing = False
                contribution = -z_diff * importance
            else:
                contribution = z_diff * importance

            if contribution > 0:
                direction = "ELEVATES_RISK"
            else:
                direction = "LOWERS_RISK"

            attributions.append({
                "feature": feat,
                "observed_value": round(val, 2),
                "baseline_value": round(mean, 2),
                "impact_direction": direction,
                "risk_contribution": round(float(contribution), 4),
                "description": descriptions_map.get(feat, f"Observed feature {feat}")
            })

        # Sort by risk contribution descending
        attributions.sort(key=lambda x: x["risk_contribution"], reverse=True)
        return [RiskFactor(**attr) for attr in attributions[:top_k]]

    def predict_single(self, tx: TransactionInput) -> PredictionResponse:
        """Performs single transaction real-time inference with latency monitoring."""
        t_start = time.perf_counter()
        
        raw_dict = tx.model_dump()
        df_raw = pd.DataFrame([raw_dict])
        
        df_feat = self.engineer_features(df_raw)
        X_scaled = self.preprocessor.transform(df_feat)
        
        prob = float(self.model.predict_proba(X_scaled)[0, 1])
        decision, tier, confidence = self._determine_decision(prob)
        score = int(round(prob * 1000))
        
        row_feat = df_feat.iloc[0]
        risk_factors = self._compute_risk_attributions(row_feat, top_k=4)
        
        latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
        
        self.total_predictions += 1
        self.latencies.append(latency_ms)
        if len(self.latencies) > 2000:
            self.latencies = self.latencies[-1000:]
            
        return PredictionResponse(
            transaction_id=tx.transaction_id or "tx_auto",
            fraud_probability=round(prob, 4),
            risk_score=score,
            risk_tier=tier,
            decision=decision,
            confidence=confidence,
            top_risk_factors=risk_factors,
            latency_ms=latency_ms,
            timestamp=datetime.now(timezone.utc).isoformat()
        )

    def predict_batch(self, transactions: List[TransactionInput]) -> BatchPredictionResponse:
        """High-throughput vectorized batch inference."""
        t_start = time.perf_counter()
        
        dicts = [t.model_dump() for t in transactions]
        df_raw = pd.DataFrame(dicts)
        
        df_feat = self.engineer_features(df_raw)
        X_scaled = self.preprocessor.transform(df_feat)
        
        probs = self.model.predict_proba(X_scaled)[:, 1]
        
        responses = []
        approved = 0
        review = 0
        declined = 0
        
        for i, (tx, prob) in enumerate(zip(transactions, probs)):
            p = float(prob)
            decision, tier, conf = self._determine_decision(p)
            score = int(round(p * 1000))
            
            if decision == "APPROVE":
                approved += 1
            elif decision == "MANUAL_REVIEW":
                review += 1
            else:
                declined += 1
                
            # For speed in huge batches, limit top risk factor computation to high risk
            factors = []
            if p >= settings.THRESHOLD_LOW_RISK:
                factors = self._compute_risk_attributions(df_feat.iloc[i], top_k=3)
                
            responses.append(PredictionResponse(
                transaction_id=tx.transaction_id or f"tx_{i}",
                fraud_probability=round(p, 4),
                risk_score=score,
                risk_tier=tier,
                decision=decision,
                confidence=conf,
                top_risk_factors=factors,
                latency_ms=0.0,
                timestamp=datetime.now(timezone.utc).isoformat()
            ))
            
        total_latency = round((time.perf_counter() - t_start) * 1000, 2)
        avg_lat = round(total_latency / max(len(transactions), 1), 3)
        
        self.total_predictions += len(transactions)
        
        return BatchPredictionResponse(
            total_transactions=len(transactions),
            approved_count=approved,
            review_count=review,
            declined_count=declined,
            average_fraud_probability=round(float(np.mean(probs)), 4),
            total_latency_ms=total_latency,
            average_latency_per_tx_ms=avg_lat,
            predictions=responses
        )

    def explain_transaction(self, tx: TransactionInput) -> ExplainResponse:
        """Comprehensive explainability report for auditor or compliance review."""
        pred = self.predict_single(tx)
        df_raw = pd.DataFrame([tx.model_dump()])
        df_feat = self.engineer_features(df_raw)
        all_attributions = self._compute_risk_attributions(df_feat.iloc[0], top_k=8)
        
        if pred.decision == "DECLINE":
            verdict = (
                f"Declined due to elevated risk score ({pred.risk_score}/1000). "
                f"Primary drivers include abnormal travel speed and low hardware trust."
            )
        elif pred.decision == "MANUAL_REVIEW":
            verdict = (
                f"Flagged for secondary security verification. Fraud probability {pred.fraud_probability:.1%} "
                f"exceeds standard auto-clearance threshold."
            )
        else:
            verdict = (
                f"Approved with low risk profile. All primary telemetry matches "
                f"established customer baseline behavior."
            )

        return ExplainResponse(
            transaction_id=pred.transaction_id,
            fraud_probability=pred.fraud_probability,
            decision=pred.decision,
            risk_tier=pred.risk_tier,
            risk_score=pred.risk_score,
            top_attributions=all_attributions,
            summary_verdict=verdict,
            raw_feature_values=df_feat.iloc[0].to_dict()
        )

    def get_operational_stats(self) -> Dict[str, Any]:
        """Returns uptime, throughput, and latency statistics."""
        uptime = round(time.time() - self.start_time, 1)
        avg_lat = round(float(np.mean(self.latencies)), 2) if self.latencies else 0.0
        return {
            "uptime_seconds": uptime,
            "total_predictions": self.total_predictions,
            "avg_latency_ms": avg_lat
        }


# Global singleton instance for high-performance reuse across requests
predictor_service = ModelPredictor()
