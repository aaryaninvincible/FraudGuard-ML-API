"""
Application configuration and global settings for FraudGuard ML API.
"""

import os
from pydantic import BaseModel, Field


class Settings(BaseModel):
    # API Metadata
    PROJECT_NAME: str = "FraudGuard AI"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    DESCRIPTION: str = (
        "Enterprise-grade Real-Time Fraud Detection & Risk Scoring API powered by "
        "Calibrated Gradient Boosted Trees and Feature Explainability."
    )
    
    # Environment
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "production")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    
    # Model Artifact Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    MODEL_PATH: str = os.getenv(
        "MODEL_PATH",
        os.path.join(BASE_DIR, "models", "fraud_model.joblib")
    )
    PREPROCESSOR_PATH: str = os.getenv(
        "PREPROCESSOR_PATH",
        os.path.join(BASE_DIR, "models", "preprocessor.joblib")
    )
    METADATA_PATH: str = os.getenv(
        "METADATA_PATH",
        os.path.join(BASE_DIR, "models", "model_metadata.json")
    )

    # Risk Thresholds
    THRESHOLD_LOW_RISK: float = 0.20
    THRESHOLD_MEDIUM_RISK: float = 0.50
    THRESHOLD_HIGH_RISK: float = 0.80

    # Rate Limiting & Concurrency
    MAX_BATCH_SIZE: int = 1000


settings = Settings()
