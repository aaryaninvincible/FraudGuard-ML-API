"""
FraudGuard API Benchmark & Load Simulation Script.
Simulates concurrent production transaction streams and measures latency percentiles.
"""

import time
import httpx
import statistics

BASE_URL = "http://127.0.0.1:8000"


def run_benchmark(num_requests: int = 100):
    print(f"[*] Running load benchmark against {BASE_URL} ({num_requests} requests)...")
    
    sample_payload = {
        "transaction_id": "tx_bench_stream",
        "transaction_amount": 185.00,
        "transaction_hour": 15,
        "distance_from_home_km": 12.0,
        "distance_from_last_tx_km": 4.5,
        "time_since_last_tx_min": 180.0,
        "device_trust_score": 0.94,
        "foreign_transaction": 0,
        "high_risk_merchant": 0,
        "is_online_order": 1,
        "prev_chargeback_count": 0,
        "spending_velocity_zscore": 0.2,
        "card_present": 0
    }
    
    latencies = []
    with httpx.Client(base_url=BASE_URL, timeout=10.0) as client:
        # Warmup
        for _ in range(5):
            client.post("/api/v1/predict", json=sample_payload)
            
        for i in range(num_requests):
            t0 = time.perf_counter()
            res = client.post("/api/v1/predict", json=sample_payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert res.status_code == 200, f"Request failed: {res.text}"
            latencies.append(elapsed_ms)
            
    latencies.sort()
    avg_lat = statistics.mean(latencies)
    median_lat = statistics.median(latencies)
    p90_lat = latencies[int(0.90 * len(latencies))]
    p95_lat = latencies[int(0.95 * len(latencies))]
    p99_lat = latencies[int(0.99 * len(latencies))]
    min_lat = min(latencies)
    max_lat = max(latencies)
    
    print("\n" + "=" * 50)
    print("=== FRAUDGUARD API BENCHMARK RESULTS ===")
    print("=" * 50)
    print(f"Total Requests:     {num_requests}")
    print(f"Min Latency:        {min_lat:.2f} ms")
    print(f"Average Latency:    {avg_lat:.2f} ms")
    print(f"Median (P50):       {median_lat:.2f} ms")
    print(f"P90 Latency:        {p90_lat:.2f} ms")
    print(f"P95 Latency:        {p95_lat:.2f} ms")
    print(f"P99 Latency:        {p99_lat:.2f} ms")
    print(f"Max Latency:        {max_lat:.2f} ms")
    print(f"Throughput Est:     {1000.0 / avg_lat:.1f} req/sec (single thread)")
    print("=" * 50)


if __name__ == "__main__":
    run_benchmark(100)
