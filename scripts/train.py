"""
FraudGuard Model Training Pipeline
Generates realistic financial transaction data, trains a calibrated gradient boosting model,
evaluates performance metrics, extracts explainability weights, and exports production artifacts.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.inspection import permutation_importance

# Set random seed for full reproducibility
SEED = 42
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ASSETS_DIR = os.path.join(BASE_DIR, "docs", "assets")

for d in [DATA_RAW_DIR, DATA_PROC_DIR, MODELS_DIR, ASSETS_DIR]:
    os.makedirs(d, exist_ok=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derives domain-specific fraud risk features from raw transaction inputs."""
    data = df.copy()
    
    # 1. Travel Speed (km/h) - detects impossible physical movement
    hours_since_last = np.maximum(data["time_since_last_tx_min"] / 60.0, 0.005)
    data["travel_speed_kmh"] = data["distance_from_last_tx_km"] / hours_since_last
    
    # 2. Amount Velocity Ratio
    data["amount_velocity_ratio"] = data["transaction_amount"] / (data["time_since_last_tx_min"] + 1.0)
    
    # 3. Composite Device Risk Factor
    data["device_risk_penalty"] = (1.0 - data["device_trust_score"]) * (1.0 + data["foreign_transaction"])
    
    # 4. Night transaction indicator (12 AM - 5 AM)
    data["is_night_transaction"] = data["transaction_hour"].apply(lambda h: 1.0 if 0 <= h <= 5 else 0.0)
    
    return data


def generate_synthetic_transactions(n_samples: int = 50000, fraud_ratio: float = 0.05) -> pd.DataFrame:
    """
    Generates realistic credit card / fintech transactions with authentic fraud topologies:
    - High-value sudden wires with low trust
    - Card testing micro-charges with high velocity
    - Impossible geographical travel speed
    - Off-hours foreign merchant anomalies
    """
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud
    
    # --- Legitimate Transactions Distribution ---
    legit_amounts = np.random.exponential(scale=65.0, size=n_legit) + 1.5
    legit_amounts = np.clip(legit_amounts, 0.5, 3000.0)
    
    hour_weights = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.04, 0.06, 0.08, 0.09, 0.09, 0.08,
                             0.08, 0.07, 0.07, 0.07, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.01])
    hour_probs = hour_weights / hour_weights.sum()
    legit_hours = np.random.choice(
        np.arange(24),
        size=n_legit,
        p=hour_probs
    )
    
    legit_dist_home = np.random.exponential(scale=12.0, size=n_legit)
    legit_dist_last = np.random.exponential(scale=8.0, size=n_legit)
    legit_time_since = np.random.exponential(scale=720.0, size=n_legit) + 5.0  # ~12 hours avg
    legit_device_trust = np.random.beta(a=9.0, b=1.5, size=n_legit)  # clustered near 0.85-0.98
    legit_foreign = np.random.binomial(n=1, p=0.03, size=n_legit)
    legit_high_risk_m = np.random.binomial(n=1, p=0.02, size=n_legit)
    legit_online = np.random.binomial(n=1, p=0.45, size=n_legit)
    legit_chargebacks = np.random.choice([0, 1], size=n_legit, p=[0.98, 0.02])
    legit_velocity_z = np.random.normal(loc=0.0, scale=0.8, size=n_legit)
    legit_card_present = 1 - legit_online
    
    df_legit = pd.DataFrame({
        "transaction_amount": legit_amounts,
        "transaction_hour": legit_hours,
        "distance_from_home_km": legit_dist_home,
        "distance_from_last_tx_km": legit_dist_last,
        "time_since_last_tx_min": legit_time_since,
        "device_trust_score": legit_device_trust,
        "foreign_transaction": legit_foreign,
        "high_risk_merchant": legit_high_risk_m,
        "is_online_order": legit_online,
        "prev_chargeback_count": legit_chargebacks,
        "spending_velocity_zscore": legit_velocity_z,
        "card_present": legit_card_present,
        "is_fraud": 0
    })
    
    # --- Fraudulent Transactions Distribution ---
    # Scenario A: High-value account takeover (40%)
    # Scenario B: Impossible velocity travel (30%)
    # Scenario C: Card testing micro-spam (30%)
    sub_n = [int(n_fraud * 0.40), int(n_fraud * 0.30), n_fraud - int(n_fraud * 0.40) - int(n_fraud * 0.30)]
    
    # A: Account takeover / large wire
    f_a_amt = np.random.uniform(1200.0, 9500.0, size=sub_n[0])
    f_a_hr = np.random.choice(np.arange(24), size=sub_n[0])
    f_a_dist_h = np.random.exponential(scale=600.0, size=sub_n[0])
    f_a_dist_l = np.random.exponential(scale=450.0, size=sub_n[0])
    f_a_time = np.random.uniform(5.0, 180.0, size=sub_n[0])
    f_a_dev = np.random.beta(a=1.5, b=6.0, size=sub_n[0])  # low trust
    f_a_for = np.random.binomial(1, p=0.65, size=sub_n[0])
    f_a_hrm = np.random.binomial(1, p=0.55, size=sub_n[0])
    f_a_onl = np.random.binomial(1, p=0.85, size=sub_n[0])
    f_a_cb = np.random.choice([0, 1, 2, 3], size=sub_n[0], p=[0.5, 0.3, 0.15, 0.05])
    f_a_z = np.random.normal(loc=3.2, scale=1.1, size=sub_n[0])
    f_a_cp = 1 - f_a_onl

    # B: Impossible travel (e.g., 800+ km in 15 minutes)
    f_b_amt = np.random.uniform(150.0, 2200.0, size=sub_n[1])
    f_b_hr = np.random.choice(np.arange(24), size=sub_n[1])
    f_b_dist_h = np.random.uniform(400.0, 4500.0, size=sub_n[1])
    f_b_dist_l = np.random.uniform(500.0, 3000.0, size=sub_n[1])
    f_b_time = np.random.uniform(2.0, 30.0, size=sub_n[1])  # very fast
    f_b_dev = np.random.uniform(0.1, 0.6, size=sub_n[1])
    f_b_for = np.random.binomial(1, p=0.80, size=sub_n[1])
    f_b_hrm = np.random.binomial(1, p=0.35, size=sub_n[1])
    f_b_onl = np.random.binomial(1, p=0.70, size=sub_n[1])
    f_b_cb = np.random.choice([0, 1, 2], size=sub_n[1], p=[0.7, 0.2, 0.1])
    f_b_z = np.random.normal(loc=2.1, scale=0.9, size=sub_n[1])
    f_b_cp = 1 - f_b_onl

    # C: Card testing micro-transactions
    f_c_amt = np.random.uniform(0.5, 9.99, size=sub_n[2])
    f_c_hr = np.random.choice([0, 1, 2, 3, 4, 23], size=sub_n[2])
    f_c_dist_h = np.random.exponential(scale=350.0, size=sub_n[2])
    f_c_dist_l = np.random.exponential(scale=20.0, size=sub_n[2])
    f_c_time = np.random.uniform(0.1, 4.0, size=sub_n[2])  # seconds/minutes
    f_c_dev = np.random.beta(a=1.0, b=7.0, size=sub_n[2])  # untrusted bots
    f_c_for = np.random.binomial(1, p=0.50, size=sub_n[2])
    f_c_hrm = np.random.binomial(1, p=0.40, size=sub_n[2])
    f_c_onl = np.ones(sub_n[2], dtype=int)
    f_c_cb = np.random.choice([0, 1, 2, 4], size=sub_n[2], p=[0.4, 0.3, 0.2, 0.1])
    f_c_z = np.random.normal(loc=2.8, scale=1.4, size=sub_n[2])
    f_c_cp = np.zeros(sub_n[2], dtype=int)

    df_fraud = pd.DataFrame({
        "transaction_amount": np.concatenate([f_a_amt, f_b_amt, f_c_amt]),
        "transaction_hour": np.concatenate([f_a_hr, f_b_hr, f_c_hr]),
        "distance_from_home_km": np.concatenate([f_a_dist_h, f_b_dist_h, f_c_dist_h]),
        "distance_from_last_tx_km": np.concatenate([f_a_dist_l, f_b_dist_l, f_c_dist_l]),
        "time_since_last_tx_min": np.concatenate([f_a_time, f_b_time, f_c_time]),
        "device_trust_score": np.concatenate([f_a_dev, f_b_dev, f_c_dev]),
        "foreign_transaction": np.concatenate([f_a_for, f_b_for, f_c_for]),
        "high_risk_merchant": np.concatenate([f_a_hrm, f_b_hrm, f_c_hrm]),
        "is_online_order": np.concatenate([f_a_onl, f_b_onl, f_c_onl]),
        "prev_chargeback_count": np.concatenate([f_a_cb, f_b_cb, f_c_cb]),
        "spending_velocity_zscore": np.concatenate([f_a_z, f_b_z, f_c_z]),
        "card_present": np.concatenate([f_a_cp, f_b_cp, f_c_cp]),
        "is_fraud": 1
    })

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return df


def plot_and_save_visualizations(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    feature_names: list,
    importances: np.ndarray
):
    """Generates publication-quality charts for the model cards and repository showcase."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    
    # 1. Combined ROC & PR Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    ax1.plot(fpr, tpr, color="#2563EB", lw=2.5, label=f"Calibrated Ensemble (AUC = {roc_auc:.4f})")
    ax1.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", lw=1.5, label="Random Baseline")
    ax1.set_xlim([-0.01, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Recall)", fontsize=11, fontweight="bold")
    ax1.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=13, fontweight="bold", pad=12)
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, linestyle=":", alpha=0.6)

    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
    ax2.plot(recall, precision, color="#10B981", lw=2.5, label=f"Precision-Recall (AP = {pr_auc:.4f})")
    ax2.axhline(y=y_test.mean(), color="#94A3B8", linestyle="--", lw=1.5, label=f"Baseline Prevalence ({y_test.mean():.1%})")
    ax2.set_xlim([0.0, 1.05])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel("Recall", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Precision", fontsize=11, fontweight="bold")
    ax2.set_title("Precision-Recall Curve (Imbalanced Data)", fontsize=13, fontweight="bold", pad=12)
    ax2.legend(loc="lower left", frameon=True)
    ax2.grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "roc_pr_curve.png"), bbox_inches="tight")
    plt.close(fig)

    # 2. Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    cax = ax.matshow(cm, cmap="Blues", alpha=0.85)
    fig.colorbar(cax)
    
    classes = ["Legitimate", "Fraud"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(classes, fontsize=11, fontweight="bold")
    ax.set_yticklabels(classes, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Ground Truth", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_title("Production Decision Matrix (Threshold = 0.50)", fontsize=13, fontweight="bold", pad=20)
    
    for i in range(2):
        for j in range(2):
            count_str = f"{cm[i, j]:,}\n({cm_norm[i, j]:.2%})"
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, count_str, ha="center", va="center", color=color, fontsize=12, fontweight="bold")
            
    plt.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "confusion_matrix.png"), bbox_inches="tight")
    plt.close(fig)

    # 3. Feature Importance Horizontal Bar
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    sorted_idx = np.argsort(importances)
    pos = np.arange(len(sorted_idx))
    
    ax.barh(pos, importances[sorted_idx], align="center", color="#3B82F6", edgecolor="#1D4ED8", height=0.65)
    ax.set_yticks(pos)
    ax.set_yticklabels([feature_names[i] for i in sorted_idx], fontsize=10, fontweight="bold")
    ax.set_xlabel("Mean Permutation Importance (Drop in ROC-AUC)", fontsize=11, fontweight="bold")
    ax.set_title("Fraud Risk Factor Global Attributions", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    
    for p, val in zip(pos, importances[sorted_idx]):
        ax.text(val + 0.001, p, f"{val:.4f}", va="center", fontsize=9, color="#1E293B", fontweight="bold")
        
    plt.tight_layout()
    fig.savefig(os.path.join(ASSETS_DIR, "feature_importance.png"), bbox_inches="tight")
    plt.close(fig)
    print("Visual assets successfully generated and saved to docs/assets/")


def train_pipeline():
    print("=" * 65)
    print("FraudGuard AI: Starting Production Model Training & Evaluation")
    print("=" * 65)
    
    # 1. Dataset Generation
    print("[1/5] Synthesizing 60,000 realistic transactions with authentic fraud topologies...")
    df_raw = generate_synthetic_transactions(n_samples=60000, fraud_ratio=0.065)
    
    raw_path = os.path.join(DATA_RAW_DIR, "transactions_sample.csv")
    df_raw.head(5000).to_csv(raw_path, index=False)
    print(f"      Saved raw sample dataset to {raw_path}")
    
    # 2. Feature Engineering
    print("[2/5] Engineering domain-specific risk signals (travel speed, velocity ratio, composite risk)...")
    df_features = engineer_features(df_raw)
    
    target_col = "is_fraud"
    feature_cols = [c for c in df_features.columns if c != target_col]
    
    X = df_features[feature_cols]
    y = df_features[target_col].values
    
    # Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    print(f"      Train Samples: {len(X_train):,} | Test Samples: {len(X_test):,}")
    print(f"      Fraud Prevalence: Train={y_train.mean():.2%}, Test={y_test.mean():.2%}")
    
    # 3. Model Pipeline Construction
    print("[3/5] Fitting Calibrated HistGradientBoosting Classifier...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Base Estimator: Fast, robust gradient booster with class weighting
    base_estimator = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=SEED
    )
    
    # Probability Calibration via Sigmoid
    calibrated_model = CalibratedClassifierCV(
        estimator=base_estimator,
        method="sigmoid",
        cv=5
    )
    calibrated_model.fit(X_train_scaled, y_train)
    
    # 4. Evaluation
    print("[4/5] Evaluating test set predictions...")
    y_prob = calibrated_model.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)
    
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))
    f1 = float(f1_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred))
    recall = float(recall_score(y_test, y_pred))
    
    print(f"\n--- EVALUATION METRICS ---")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print("--------------------------\n")
    
    # Feature Importances via Permutation Importance
    print("Computing feature importance attributions...")
    perm_importance = permutation_importance(
        calibrated_model, X_test_scaled[:3000], y_test[:3000],
        n_repeats=5, random_state=SEED, scoring="roc_auc"
    )
    mean_importances = perm_importance.importances_mean
    
    feature_importance_dict = {
        name: float(imp) for name, imp in zip(feature_cols, mean_importances)
    }
    
    # Visualizations
    plot_and_save_visualizations(
        y_test=y_test,
        y_prob=y_prob,
        y_pred=y_pred,
        feature_names=feature_cols,
        importances=mean_importances
    )
    
    # 5. Serialization and Export
    print("[5/5] Exporting production artifacts...")
    model_artifact_path = os.path.join(MODELS_DIR, "fraud_model.joblib")
    scaler_artifact_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
    
    joblib.dump(calibrated_model, model_artifact_path)
    joblib.dump(scaler, scaler_artifact_path)
    
    # Feature baseline stats (for local explainability reference)
    feature_baselines = {}
    for col in feature_cols:
        feature_baselines[col] = {
            "mean": float(X_train[col].mean()),
            "std": float(X_train[col].std()),
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "median": float(X_train[col].median())
        }
        
    metadata = {
        "model_name": "FraudGuard Calibrated Gradient Booster",
        "model_version": "1.0.0",
        "framework": "scikit-learn",
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "input_features": feature_cols,
        "n_train_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "metrics": {
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "f1_score": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4)
        },
        "decision_thresholds": {
            "low_risk_max": 0.20,
            "medium_risk_max": 0.50,
            "high_risk_max": 0.80,
            "critical_risk_min": 0.80
        },
        "feature_importances": feature_importance_dict,
        "feature_baselines": feature_baselines
    }
    
    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"Model saved: {model_artifact_path}")
    print(f"Scaler saved: {scaler_artifact_path}")
    print(f"Metadata saved: {metadata_path}")
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    train_pipeline()
