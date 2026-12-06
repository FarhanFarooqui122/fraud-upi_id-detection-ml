"""CLI and inference helpers for UPI VPA fraud detection."""

import logging
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from features import extract_features


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "upi_fraud_model.pkl"
FEATURE_COLUMNS_PATH = BASE_DIR / "feature_columns.pkl"

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_artifacts():
    """Load the model and training columns once per process."""
    model = joblib.load(MODEL_PATH)
    columns = joblib.load(FEATURE_COLUMNS_PATH)
    return model, columns


def _result(upi_id, risk_score, risk_level, action, top_signal):
    return {
        "upi_id": upi_id,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "action": action,
        "top_signal": top_signal,
    }


def predict_upi_fraud(upi_id):
    """Score a UPI VPA and return a risk level plus recommended action."""
    if not isinstance(upi_id, str):
        return _result(str(upi_id), 100, "HIGH 🚨", "Block - Invalid format", "invalid_type")

    normalized = upi_id.strip()

    if not normalized:
        return _result(normalized, 100, "HIGH 🚨", "Block - Invalid format", "empty_input")

    if len(normalized) > 255:
        return _result(normalized, 100, "HIGH 🚨", "Block - Invalid format", "input_too_long")

    if any(ch.isspace() for ch in normalized):
        return _result(normalized, 100, "HIGH 🚨", "Block - Invalid format", "whitespace_in_vpa")

    if normalized.count('@') != 1:
        return _result(normalized, 100, "HIGH 🚨", "Block - Invalid format", "missing_or_multiple_@")

    local, handle = normalized.split('@', 1)

    if not local or not handle:
        return _result(normalized, 100, "HIGH 🚨", "Block - Invalid format", "empty_local_or_handle")

    if len(local) < 3:
        return _result(normalized, 85, "HIGH 🚨", "Block - Too short", "local_very_short")

    features = extract_features(normalized)
    if not features:
        return _result(normalized, 100, "HIGH 🚨", "Block - Feature extraction failed", "invalid_format")

    try:
        model, columns = _load_artifacts()
        X_input = pd.DataFrame([features])[columns]
        fraud_prob = float(model.predict_proba(X_input)[0][1])
        risk_score = round(fraud_prob * 100, 2)

        if risk_score < 30:
            risk_level = "LOW ✅"
            action = "Allow"
        elif risk_score < 65:
            risk_level = "MEDIUM ⚠️"
            action = "Request additional verification"
        else:
            risk_level = "HIGH 🚨"
            action = "Block transaction"

        importances = getattr(model, "feature_importances_", None)
        if importances is not None and len(importances) == len(columns):
            top_feature = max(zip(columns, importances), key=lambda pair: pair[1])[0]
        else:
            top_feature = "model"

        return _result(normalized, risk_score, risk_level, action, top_feature)

    except Exception:
        logger.exception("UPI fraud model prediction failed")
        return _result(normalized, 100, "HIGH 🚨", "Block - Model error", "model_error")


def main():
    print("\n" + "=" * 50)
    print("   UPI FRAUD DETECTION SYSTEM")
    print("=" * 50)

    while True:
        print("\nEnter a UPI ID to check (or type 'exit' to quit):")
        try:
            upi_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting... Goodbye!")
            break

        if upi_input.lower() == 'exit':
            print("Exiting... Goodbye!")
            break

        if upi_input == "":
            print("Please enter a valid UPI ID.")
            continue

        result = predict_upi_fraud(upi_input)

        print("\n" + "-" * 40)
        print(f"  UPI ID     : {result['upi_id']}")
        print(f"  Risk Score : {result['risk_score']}")
        print(f"  Risk Level : {result['risk_level']}")
        print(f"  Action     : {result['action']}")
        print(f"  Top Signal : {result['top_signal']}")
        print("-" * 40)


if __name__ == "__main__":
    main()
