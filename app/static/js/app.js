/**
 * FraudGuard AI Frontend Controller
 * Manages live inference, real-time risk gauges, batch stress-testing, and telemetry presets.
 */

const PRESETS = {
  safe: {
    id: "tx_legit_pos_001",
    amount: 32.50,
    hour: 14,
    device: 0.98,
    distHome: 2.1,
    distLast: 1.2,
    timeSince: 340,
    velocity: -0.1,
    foreign: 0,
    highRisk: 0,
    online: 0,
    cardPresent: 1
  },
  travel: {
    id: "tx_crossborder_jump_992",
    amount: 4850.00,
    hour: 3,
    device: 0.22,
    distHome: 3200,
    distLast: 2950,
    timeSince: 12,
    velocity: 4.8,
    foreign: 1,
    highRisk: 1,
    online: 1,
    cardPresent: 0
  },
  overnight: {
    id: "tx_night_crypto_441",
    amount: 740.00,
    hour: 3,
    device: 0.55,
    distHome: 85,
    distLast: 45,
    timeSince: 40,
    velocity: 2.2,
    foreign: 0,
    highRisk: 1,
    online: 1,
    cardPresent: 0
  },
  botnet: {
    id: "tx_micro_testing_108",
    amount: 1.20,
    hour: 2,
    device: 0.08,
    distHome: 450,
    distLast: 12,
    timeSince: 0.5,
    velocity: 3.5,
    foreign: 1,
    highRisk: 0,
    online: 1,
    cardPresent: 0
  }
};

document.addEventListener("DOMContentLoaded", () => {
  updateCurlPreview();
  fetchHealthAndModelInfo();
  // Automatically evaluate initial default preset
  executeInference(getCurrentFormData());
});

function switchTab(tab) {
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  document.querySelectorAll(".view-content").forEach(v => {
    v.classList.remove("active");
    v.style.display = "none";
  });

  const btn = document.getElementById(`tab-${tab}-btn`);
  const view = document.getElementById(`${tab}-view`);
  if (btn) btn.classList.add("active");
  if (view) {
    view.classList.add("active");
    view.style.display = "block";
  }
}

function updateDisp(type, text) {
  const el = document.getElementById(`disp-${type}`);
  if (el) el.innerText = text;
  updateCurlPreview();
}

function loadPreset(key) {
  const p = PRESETS[key];
  if (!p) return;

  document.getElementById("inp-tx-id").value = p.id;
  
  document.getElementById("inp-amount").value = p.amount;
  updateDisp("amount", `$${p.amount.toFixed(2)}`);

  document.getElementById("inp-hour").value = p.hour;
  updateDisp("hour", `${p.hour.toString().padStart(2, '0')}:00`);

  document.getElementById("inp-device").value = p.device;
  updateDisp("device", p.device.toFixed(2));

  document.getElementById("inp-dist-home").value = p.distHome;
  updateDisp("dist-home", `${p.distHome} km`);

  document.getElementById("inp-dist-last").value = p.distLast;
  updateDisp("dist-last", `${p.distLast} km`);

  document.getElementById("inp-time-since").value = p.timeSince;
  updateDisp("time-since", `${p.timeSince} min`);

  document.getElementById("inp-velocity").value = p.velocity;
  updateDisp("velocity", `${p.velocity >= 0 ? '+' : ''}${p.velocity.toFixed(1)}σ`);

  document.getElementById("chk-foreign").checked = p.foreign === 1;
  document.getElementById("chk-high-risk").checked = p.highRisk === 1;
  document.getElementById("chk-online").checked = p.online === 1;
  document.getElementById("chk-card-present").checked = p.cardPresent === 1;

  updateCurlPreview();
  executeInference(getCurrentFormData());
}

function resetForm() {
  loadPreset("safe");
}

function getCurrentFormData() {
  return {
    transaction_id: document.getElementById("inp-tx-id").value || "tx_custom",
    transaction_amount: parseFloat(document.getElementById("inp-amount").value),
    transaction_hour: parseInt(document.getElementById("inp-hour").value, 10),
    distance_from_home_km: parseFloat(document.getElementById("inp-dist-home").value),
    distance_from_last_tx_km: parseFloat(document.getElementById("inp-dist-last").value),
    time_since_last_tx_min: parseFloat(document.getElementById("inp-time-since").value),
    device_trust_score: parseFloat(document.getElementById("inp-device").value),
    foreign_transaction: document.getElementById("chk-foreign").checked ? 1 : 0,
    high_risk_merchant: document.getElementById("chk-high-risk").checked ? 1 : 0,
    is_online_order: document.getElementById("chk-online").checked ? 1 : 0,
    prev_chargeback_count: 0,
    spending_velocity_zscore: parseFloat(document.getElementById("inp-velocity").value),
    card_present: document.getElementById("chk-card-present").checked ? 1 : 0
  };
}

function updateCurlPreview() {
  const data = getCurrentFormData();
  const curl = `curl -X POST "http://localhost:8000/api/v1/predict" \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify(data)}'`;
  const el = document.getElementById("curl-code");
  if (el) el.innerText = curl;
}

function copyCurl() {
  const code = document.getElementById("curl-code").innerText;
  navigator.clipboard.writeText(code).then(() => {
    alert("cURL command copied to clipboard!");
  });
}

function handleSingleSubmit(e) {
  e.preventDefault();
  executeInference(getCurrentFormData());
}

async function executeInference(payload) {
  const btnNorm = document.getElementById("btn-text-normal");
  const btnLoad = document.getElementById("btn-text-loading");
  if (btnNorm && btnLoad) {
    btnNorm.style.display = "none";
    btnLoad.style.display = "inline";
  }

  try {
    const res = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      throw new Error(`API returned status ${res.status}`);
    }

    const data = await res.json();
    renderPredictionResult(data);
  } catch (err) {
    console.error("Inference Error:", err);
    alert(`Inference failed: ${err.message}`);
  } finally {
    if (btnNorm && btnLoad) {
      btnNorm.style.display = "inline";
      btnLoad.style.display = "none";
    }
  }
}

function renderPredictionResult(data) {
  // 1. Latency badge
  const latEl = document.getElementById("latency-display");
  if (latEl) latEl.innerText = `⚡ ${data.latency_ms.toFixed(1)} ms`;

  // 2. Score Value
  const scoreEl = document.getElementById("score-val");
  if (scoreEl) scoreEl.innerText = data.risk_score;

  // 3. Decision Card styling & Badge
  const decCard = document.getElementById("decision-card");
  const decBadge = document.getElementById("decision-badge");
  
  decCard.className = "decision-card";
  decBadge.className = "decision-badge";

  if (data.decision === "APPROVE") {
    decCard.classList.add("approve");
    decBadge.classList.add("badge-approve");
    decBadge.innerText = "APPROVE (LOW RISK)";
  } else if (data.decision === "MANUAL_REVIEW") {
    decCard.classList.add("review");
    decBadge.classList.add("badge-review");
    decBadge.innerText = "FLAGGED FOR MANUAL REVIEW";
  } else {
    decCard.classList.add("decline");
    decBadge.classList.add("badge-decline");
    decBadge.innerText = "BLOCKED / DECLINED";
  }

  // 4. Probability progress bar
  const probPercent = (data.fraud_probability * 100).toFixed(1);
  const barFill = document.getElementById("prob-bar-fill");
  if (barFill) barFill.style.width = `${Math.min(Math.max(probPercent, 1), 100)}%`;

  const probText = document.getElementById("prob-val-text");
  if (probText) probText.innerText = `${probPercent}% Fraud Risk`;

  const confText = document.getElementById("confidence-text");
  if (confText) confText.innerText = `${data.confidence.toFixed(1)}% Confidence`;

  // 5. Risk Factors list
  const factorsContainer = document.getElementById("risk-factors-list");
  if (factorsContainer) {
    if (data.top_risk_factors && data.top_risk_factors.length > 0) {
      factorsContainer.innerHTML = data.top_risk_factors.map(rf => {
        const isElevated = rf.impact_direction === "ELEVATES_RISK";
        const impactClass = isElevated ? "impact-high" : "impact-low";
        const impactLabel = isElevated ? "+ RISK IMPACT" : "✓ NORMAL SIGNAL";
        return `
          <div class="factor-card">
            <div class="factor-top">
              <span><strong>${rf.feature}</strong>: observed ${rf.observed_value} (baseline: ${rf.baseline_value})</span>
              <span class="factor-impact ${impactClass}">${impactLabel}</span>
            </div>
            <div class="factor-desc">${rf.description}</div>
          </div>
        `;
      }).join("");
    } else {
      factorsContainer.innerHTML = `
        <div class="factor-card">
          <div class="factor-top"><span>No significant risk triggers detected</span><span class="factor-impact impact-low">CLEAN</span></div>
          <div class="factor-desc">All telemetry conforms to typical baseline distributions.</div>
        </div>
      `;
    }
  }

  // 6. Raw JSON
  const jsonEl = document.getElementById("json-raw-output");
  if (jsonEl) jsonEl.innerText = JSON.stringify(data, null, 2);
}

async function runBatchSimulation() {
  const btn = document.getElementById("btn-batch-run");
  if (btn) {
    btn.disabled = true;
    btn.innerText = "Generating & Scoring Batch Stream...";
  }

  // Generate 100 transactions simulating real traffic
  const batchList = [];
  for (let i = 1; i <= 100; i++) {
    const isAnomaly = Math.random() < 0.12; // 12% fraud rate
    if (isAnomaly) {
      batchList.push({
        transaction_id: `tx_stream_${i.toString().padStart(4, '0')}`,
        transaction_amount: Math.round((Math.random() * 3500 + 400) * 100) / 100,
        transaction_hour: Math.floor(Math.random() * 24),
        distance_from_home_km: Math.round(Math.random() * 1200),
        distance_from_last_tx_km: Math.round(Math.random() * 900),
        time_since_last_tx_min: Math.round(Math.random() * 25 + 1),
        device_trust_score: Math.round((Math.random() * 0.4 + 0.05) * 100) / 100,
        foreign_transaction: Math.random() < 0.7 ? 1 : 0,
        high_risk_merchant: Math.random() < 0.5 ? 1 : 0,
        is_online_order: 1,
        prev_chargeback_count: Math.floor(Math.random() * 3),
        spending_velocity_zscore: Math.round((Math.random() * 4 + 1.5) * 10) / 10,
        card_present: 0
      });
    } else {
      batchList.push({
        transaction_id: `tx_stream_${i.toString().padStart(4, '0')}`,
        transaction_amount: Math.round((Math.random() * 95 + 5) * 100) / 100,
        transaction_hour: Math.floor(Math.random() * 14 + 8),
        distance_from_home_km: Math.round(Math.random() * 15),
        distance_from_last_tx_km: Math.round(Math.random() * 8),
        time_since_last_tx_min: Math.round(Math.random() * 600 + 30),
        device_trust_score: Math.round((Math.random() * 0.2 + 0.8) * 100) / 100,
        foreign_transaction: 0,
        high_risk_merchant: 0,
        is_online_order: Math.random() < 0.4 ? 1 : 0,
        prev_chargeback_count: 0,
        spending_velocity_zscore: Math.round((Math.random() * 0.8 - 0.2) * 10) / 10,
        card_present: 1
      });
    }
  }

  try {
    const res = await fetch("/api/v1/predict/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transactions: batchList })
    });

    const data = await res.json();
    
    // Update summary metrics
    document.getElementById("bm-total").innerText = data.total_transactions;
    document.getElementById("bm-approved").innerText = `${data.approved_count} (${Math.round(data.approved_count/data.total_transactions*100)}%)`;
    document.getElementById("bm-review").innerText = `${data.review_count} (${Math.round(data.review_count/data.total_transactions*100)}%)`;
    document.getElementById("bm-declined").innerText = `${data.declined_count} (${Math.round(data.declined_count/data.total_transactions*100)}%)`;
    document.getElementById("bm-lat").innerText = `${data.average_latency_per_tx_ms.toFixed(2)} ms`;

    // Render Table
    const tbody = document.getElementById("batch-table-body");
    tbody.innerHTML = data.predictions.map((p, idx) => {
      const orig = batchList[idx];
      const decColor = p.decision === "APPROVE" ? "text-green" : (p.decision === "MANUAL_REVIEW" ? "text-amber" : "text-rose");
      return `
        <tr>
          <td><strong>${p.transaction_id}</strong></td>
          <td>$${orig.transaction_amount.toFixed(2)}</td>
          <td>${orig.transaction_hour}:00</td>
          <td>${orig.spending_velocity_zscore >= 0 ? '+' : ''}${orig.spending_velocity_zscore}σ</td>
          <td>${orig.device_trust_score}</td>
          <td>${(p.fraud_probability * 100).toFixed(1)}%</td>
          <td class="${decColor}"><strong>${p.decision}</strong></td>
          <td>${p.risk_tier}</td>
        </tr>
      `;
    }).join("");

  } catch (err) {
    console.error("Batch Error:", err);
    alert(`Batch execution failed: ${err.message}`);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerText = "⚡ Run 100-Transaction Batch Test";
    }
  }
}

async function fetchHealthAndModelInfo() {
  try {
    const [hRes, mRes] = await Promise.all([
      fetch("/api/v1/health"),
      fetch("/api/v1/model-info")
    ]);

    if (hRes.ok) {
      const hData = await hRes.json();
      const stEl = document.getElementById("model-status-text");
      if (stEl) stEl.innerText = hData.model_loaded ? "Model Pipeline Online" : "Degraded";
      const latEl = document.getElementById("avg-lat-text");
      if (latEl && hData.avg_latency_ms > 0) latEl.innerText = `~${hData.avg_latency_ms} ms`;
    }

    if (mRes.ok) {
      const mData = await mRes.json();
      const m = mData.metrics || {};
      if (document.getElementById("metric-auc") && m.roc_auc) document.getElementById("metric-auc").innerText = m.roc_auc.toFixed(3);
      if (document.getElementById("metric-prauc") && m.pr_auc) document.getElementById("metric-prauc").innerText = m.pr_auc.toFixed(3);
      if (document.getElementById("metric-f1") && m.f1_score) document.getElementById("metric-f1").innerText = m.f1_score.toFixed(3);
      if (document.getElementById("metric-rec") && m.recall) document.getElementById("metric-rec").innerText = m.recall.toFixed(3);
    }
  } catch (e) {
    console.warn("Could not fetch health metadata:", e);
  }
}
