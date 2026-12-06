"""Generate synthetic UPI VPAs and train the fraud classifier."""

import random
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from features import (
    FRAUD_HANDLES,
    LEGIT_HANDLES,
    SUSPICIOUS_KEYWORDS,
    extract_features,
)

warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent

INDIAN_FIRST_NAMES = [
    'rahul', 'priya', 'amit', 'sneha', 'rohit', 'pooja', 'vijay',
    'anita', 'suresh', 'meena', 'deepak', 'kavita', 'rajesh', 'sunita',
    'arun', 'geeta', 'manoj', 'rekha', 'sanjay', 'usha', 'farhan',
    'imran', 'arjun', 'divya', 'kiran', 'nisha', 'ajay', 'ritu',
    'vikram', 'seema', 'nikhil', 'swati', 'gaurav', 'shruti', 'harsh',
    'ankita', 'vishal', 'pallavi', 'sachin', 'neha', 'ravi', 'asha',
    'pranav', 'komal', 'tushar', 'mansi', 'kunal', 'bhavna', 'yash',
]

INDIAN_LAST_NAMES = [
    'sharma', 'verma', 'patel', 'singh', 'kumar', 'gupta', 'joshi',
    'mehta', 'shah', 'khan', 'iyer', 'nair', 'reddy', 'rao', 'pillai',
    'mishra', 'tiwari', 'pandey', 'dubey', 'shukla', 'farooqui', 'ansari',
    'siddiqui', 'shaikh', 'malhotra', 'kapoor', 'bhatia', 'chopra',
    'agarwal', 'bansal', 'jain', 'mittal', 'goyal', 'garg', 'jindal',
    'desai', 'patil', 'kulkarni', 'naik', 'hegde', 'shetty', 'kamath',
]


def generate_legit_vpa():
    handle = random.choice(LEGIT_HANDLES)
    local_type = random.choice([
        'name', 'name_num', 'phone', 'name_dot',
        'fullname', 'repeat_char', 'name_underscore',
        'initials', 'firstname_lastname_num', 'nickname',
        'qr_code',
    ])

    first = random.choice(INDIAN_FIRST_NAMES)
    last = random.choice(INDIAN_LAST_NAMES)

    if local_type == 'name':
        local = first
    elif local_type == 'name_num':
        local = first + str(random.randint(1, 9999))
    elif local_type == 'phone':
        local = str(random.randint(6000000000, 9999999999))
    elif local_type == 'name_dot':
        local = first + '.' + last
    elif local_type == 'fullname':
        local = first + last
    elif local_type == 'repeat_char':
        local = last + random.choice(['i', 'ii', 'a', 'u', ''])
    elif local_type == 'name_underscore':
        local = first + '_' + last
    elif local_type == 'initials':
        local = first[0] + last + str(random.randint(1, 99))
    elif local_type == 'firstname_lastname_num':
        local = first + last + str(random.randint(1, 999))
    elif local_type == 'nickname':
        nicknames = ['lucky', 'bunny', 'rocky', 'pinky', 'rinku',
                     'bablu', 'pappu', 'guddu', 'chintu', 'munna']
        local = random.choice(nicknames) + str(random.randint(1, 999))
    else:  # qr_code
        prefix = random.choice(['paytmqr', 'gpay', 'phonepe', 'bhimupi'])
        suffix = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=random.randint(6, 10)))
        local = prefix + suffix

    return f"{local}@{handle}"


def generate_fraud_vpa():
    fraud_type = random.choice([
        'typosquat', 'random', 'impersonate',
        'keyword', 'hyphen_official', 'number_substitute',
        'extra_chars', 'gov_scheme', 'bank_support',
    ])

    if fraud_type == 'typosquat':
        handle = random.choice(FRAUD_HANDLES)
        local = random.choice(['sbi', 'hdfc', 'paytm', 'npci', 'icici', 'axis'])
        return f"{local}@{handle}"

    if fraud_type == 'random':
        length = random.randint(8, 18)
        local = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=length))
        handle = random.choice(LEGIT_HANDLES)
        return f"{local}@{handle}"

    if fraud_type == 'impersonate':
        local = random.choice([
            'sbiofficial', 'hdfcbank', 'icicisupport', 'paytmhelp',
            'npcigov', 'sbibankofficial', 'npci-care', 'rbi-alert',
            'income-tax', 'gov-scheme', 'pm-relief', 'npci-kyc',
            'rbi-notice', 'bank-care', 'upi-support', 'paytm-care',
            'axisbanksupport', 'kotakhelp', 'hdfcsupport', 'sbicustomer',
        ])
        handle = random.choice(LEGIT_HANDLES)
        return f"{local}@{handle}"

    if fraud_type == 'keyword':
        kw = random.choice(SUSPICIOUS_KEYWORDS)
        suffix = str(random.randint(1, 999))
        handle = random.choice(LEGIT_HANDLES)
        return f"{kw}{suffix}@{handle}"

    if fraud_type == 'hyphen_official':
        parts = random.choice([
            'npci-care', 'rbi-help', 'sbi-support', 'upi-verify',
            'kyc-update', 'bank-alert', 'gov-reward', 'pm-scheme',
            'tax-refund', 'account-verify', 'otp-secure', 'pin-update',
        ])
        handle = random.choice(LEGIT_HANDLES)
        return f"{parts}@{handle}"

    if fraud_type == 'number_substitute':
        originals = ['sbibank', 'hdfcbank', 'iciciban', 'paytmapp', 'npcipay']
        word = random.choice(originals)
        word = word.replace('i', '1').replace('o', '0').replace('a', '4').replace('e', '3')
        handle = random.choice(LEGIT_HANDLES)
        return f"{word}@{handle}"

    if fraud_type == 'extra_chars':
        base = random.choice(['sbi', 'hdfc', 'icici', 'paytm', 'npci', 'axis'])
        extra = ''.join(random.choices('abcdefghijklmnopqrstuvwxyz', k=random.randint(2, 5)))
        handle = random.choice(LEGIT_HANDLES)
        return f"{base}{extra}@{handle}"

    if fraud_type == 'gov_scheme':
        scheme = random.choice([
            'pmkisan', 'pmawas', 'pmjandhan', 'ujjwala',
            'ayushman', 'mudra-loan', 'startup-india', 'digitalgov',
        ])
        handle = random.choice(LEGIT_HANDLES)
        return f"{scheme}@{handle}"

    bank = random.choice(['sbi', 'hdfc', 'icici', 'axis', 'kotak', 'pnb'])
    suffix = random.choice(['helpline', 'tollfree', 'grievance',
                            'customercare', 'service', 'helpdesk'])
    handle = random.choice(LEGIT_HANDLES)
    return f"{bank}{suffix}@{handle}"


def build_dataset(n_legit=100000, n_fraud=40000):
    records = []

    print("Generating legit VPAs...")
    for i in range(n_legit):
        records.append({'vpa': generate_legit_vpa(), 'label': 0})
        if i % 10000 == 0:
            print(f"  Legit: {i}/{n_legit}")

    print("Generating fraud VPAs...")
    for i in range(n_fraud):
        records.append({'vpa': generate_fraud_vpa(), 'label': 1})
        if i % 5000 == 0:
            print(f"  Fraud: {i}/{n_fraud}")

    return pd.DataFrame(records).sample(frac=1).reset_index(drop=True)


def train():
    random.seed(42)
    np.random.seed(42)

    df = build_dataset()
    print("\n Dataset ready!")
    print(df['label'].value_counts())
    print(f"Total samples: {len(df)}")

    feature_list = df['vpa'].apply(extract_features)
    feature_df = pd.DataFrame(feature_list.tolist())
    feature_df['label'] = df['label']
    feature_df.dropna(inplace=True)

    print(feature_df.head())
    print(f"Features: {len(feature_df.columns) - 1}")

    X = feature_df.drop('label', axis=1)
    y = feature_df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=500,
            max_depth=7,
            learning_rate=0.05,
            scale_pos_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            gamma=0.1,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        results[name] = {'model': model, 'auc': auc}

        print(f"\n{'=' * 40}")
        print(f"Model: {name} | AUC: {auc:.4f}")
        print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))

    best_model = results['XGBoost']['model']
    joblib.dump(best_model, BASE_DIR / "upi_fraud_model.pkl")
    joblib.dump(X.columns.tolist(), BASE_DIR / "feature_columns.pkl")

    size = (BASE_DIR / "upi_fraud_model.pkl").stat().st_size / (1024 * 1024)
    print(f"\n Model saved! Size: {round(size, 2)} MB")


if __name__ == "__main__":
    train()
