### 🛡️ Real-Time Fraud UPI ID Detection using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.12+-blue?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML%20Model-red?style=for-the-badge)](https://xgboost.readthedocs.io)
[![AUC](https://img.shields.io/badge/AUC%20Score-0.98+-brightgreen?style=for-the-badge)](/)
[![Dataset](https://img.shields.io/badge/Dataset-140K%20Samples-orange?style=for-the-badge)](/)
[![Hackathon](https://img.shields.io/badge/Built%20For-Hackathon-purple?style=for-the-badge)](/)

<br/>
a high-performance Machine Learning solution designed to identify fraudulent Virtual Payment Addresses (VPAs). By analyzing structural patterns, typosquatting techniques, and linguistic features, this model helps detect and reduce "Man-in-the-middle" and "Impersonation" scams in the UPI ecosystem.


---



## 🚀 Getting Started



**1️⃣ Clone the repo**
```bash
git clone https://github.com/FarhanFarooqui122/fraud-upi_id-detection-ml.git
cd fraud-upi_id-detection-ml
```

**2️⃣ Install dependencies**
```bash
pip install -r requirements.txt
```

**3️⃣ Train the model** *(run once — takes ~15 mins)*
```bash
python train.py
```

**4️⃣ Launch the app**
```bash
python app.py
```

---

## 🧪 Testing

The test suite uses only the standard library's `unittest`, so no extra test
dependency is required:

```bash
python -m unittest discover -s tests -v
```

The tests cover shared feature extraction, malformed-input rejection, and
scoring with the bundled model artifact.

---
## 🌟 Key Features

* 🏗️ Synthetic Data Engine: Generates 140k+ realistic samples using curated Indian name lists and fraud patterns.

* 🎯 Typosquatting Guard: Uses SequenceMatcher to catch "look-alike" handles (e.g., oksb1 vs oksbi).

* 🔬 Multi-Factor Analysis: Extracts structural, character, and linguistic features including Shannon Entropy and digit ratios.

* 🔍 Keyword Scanner: Identifies 150+ high-risk triggers like KYC, Urgency, Refund, and Govt Schemes.

* 🛡️ Input Hardening: Rejects malformed, oversized, whitespace-containing, and multi-`@` VPAs before scoring.

* 🧪 Tested Pipeline: Shared feature extraction plus unit tests for features, validation, and model scoring.

* 🏆 Optimized XGBoost: Tuned for maximum AUC (0.99+) to minimize false positives in real-time.
---
# 🎯 Risk Levels

| Score | Level | Action |
|---|---|---|
| 0 – 29 | ✅ LOW | Transaction allowed |
| 30 – 64 | ⚠️ MEDIUM | Request additional verification |
| 65 – 100 | 🚨 HIGH | Block transaction immediately |

---


## 📁 Project Structure
```bash
fraud-upi_id-detection-ml/
├── 🧠 train.py                →  Data generation + model training
├── 🖥️ app.py                  →  CLI prediction app
├── 🧩 features.py             →  Shared feature extraction + fraud constants
├── 🧪 tests/                  →  Feature, validation, and model tests
├── 📦 upi_fraud_model.pkl     →  Pre-trained XGBoost model
├── 📋 feature_columns.pkl     →  Saved feature names
├── 📄 requirements.txt        →  Pinned dependencies
└── 🙈 .gitignore              →  Python/venv ignores
```

> **Model note:** `upi_fraud_model.pkl` was trained with an older XGBoost
> release. Current XGBoost loads it with a version-mismatch warning; predictions
> still work. Run `python train.py` to regenerate a clean artifact for
> production use.


## 🛠️ Tech Stack





| Layer | Technology |
|---|---|
| Language | Python 3.12+ |
| ML Model | XGBoost |
| Balancing | SMOTE |
| Data Gen | Curated Indian names + fraud patterns |
| Processing | Pandas, NumPy |
| Serialization | Joblib |
| Testing | unittest |



---




## 👨‍💻 Built By

**Farhan Farooqui**
*Hackathon Project — Fraud UPI & Digital Payments Detection*

<br/>


