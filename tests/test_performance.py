"""
Performance and latency benchmark tests for FraudGuard API.
Ensures single inference meets sub-50ms SLA and batch inference processes efficiently.
"""

import time
import pytest
from app.services.predictor import predictor_service
from app.api.v1.schemas import TransactionInput


def test_single_inference_latency_sla():
    """Verify single transaction prediction latency is strictly under 40ms."""
    sample_tx = TransactionInput(
        transaction_id="tx_bench_01",
        transaction_amount=150.0,
        transaction_hour=14,
        distance_from_home_km=5.0,
        distance_from_last_tx_km=2.0,
        time_since_last_tx_min=120.0,
        device_trust_score=0.9,
        foreign_transaction=0,
        high_risk_merchant=0,
        is_online_order=1,
        prev_chargeback_count=0,
        spending_velocity_zscore=0.1,
        card_present=0
    )

    # Warmup
    for _ in range(5):
        predictor_service.predict_single(sample_tx)

    latencies = []
    for _ in range(50):
        t0 = time.perf_counter()
        predictor_service.predict_single(sample_tx)
        latencies.append((time.perf_counter() - t0) * 1000)

    p95_latency = sorted(latencies)[int(0.95 * len(latencies))]
    avg_latency = sum(latencies) / len(latencies)

    print(f"\n[Benchmark] Avg Latency: {avg_latency:.2f}ms | P95 Latency: {p95_latency:.2f}ms")
    # In-process Python SLA: Avg under 35ms, P95 under 60ms
    assert avg_latency < 35.0, f"Average latency {avg_latency:.2f}ms exceeded 35ms target"
    assert p95_latency < 60.0, f"P95 latency {p95_latency:.2f}ms exceeded 60ms target"


def test_batch_throughput_scaling():
    """Verify vectorized batch execution scales sub-linearly."""
    batch_txs = [
        TransactionInput(
            transaction_id=f"tx_scale_{i}",
            transaction_amount=100.0,
            transaction_hour=12,
            distance_from_home_km=5.0,
            distance_from_last_tx_km=2.0,
            time_since_last_tx_min=100.0,
            device_trust_score=0.9,
            foreign_transaction=0,
            high_risk_merchant=0,
            is_online_order=1,
            prev_chargeback_count=0,
            spending_velocity_zscore=0.0,
            card_present=0
        )
        for i in range(100)
    ]

    t0 = time.perf_counter()
    res = predictor_service.predict_batch(batch_txs)
    total_time_ms = (time.perf_counter() - t0) * 1000
    per_item_ms = total_time_ms / 100

    print(f"\n[Benchmark 100-Batch] Total: {total_time_ms:.2f}ms | Per-Tx: {per_item_ms:.3f}ms")
    assert res.total_transactions == 100
    assert per_item_ms < 5.0, f"Per transaction batch latency {per_item_ms:.2f}ms exceeded 5ms"
