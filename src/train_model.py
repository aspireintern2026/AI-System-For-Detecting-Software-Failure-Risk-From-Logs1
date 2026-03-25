"""
train_model.py
Trains failure prediction models (Logistic Regression, Random Forest, XGBoost).
Saves the best model and feature engineer to disk.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from text_preprocessing import preprocess_dataframe
from feature_engineering import FeatureEngineer

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not installed; skipping XGBoost model.")

MODELS = {
    "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
}

if XGBOOST_AVAILABLE:
    MODELS["XGBoost"] = XGBClassifier(
        n_estimators=100,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=3,
    )


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.dropna(subset=["message", "failure"], inplace=True)
    print(f"Loaded {len(df)} records. Failure rate: {df['failure'].mean():.2%}")
    return df


def train(data_path: str = "data/processed/processed_logs.csv",
          model_dir: str = "models/",
          test_size: float = 0.2):

    os.makedirs(model_dir, exist_ok=True)

    # 1. Load & preprocess
    df = load_dataset(data_path)
    df = preprocess_dataframe(df)

    # 2. Feature engineering
    fe = FeatureEngineer(max_tfidf_features=2000)
    X = fe.fit_transform(df)
    y = df["failure"].values

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"Train size: {X_train.shape[0]}  Test size: {X_test.shape[0]}")

    results = {}
    best_model_name = None
    best_auc = -1

    # 4. Train & evaluate each model
    for name, model in MODELS.items():
        print(f"\n{'='*50}")
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba") else y_pred
        )
        auc = roc_auc_score(y_test, y_prob)
        report = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            "model": model,
            "auc": auc,
            "accuracy": report["accuracy"],
            "precision": report.get("1", {}).get("precision", 0),
            "recall": report.get("1", {}).get("recall", 0),
            "f1": report.get("1", {}).get("f1-score", 0),
        }

        print(f"  Accuracy : {report['accuracy']:.4f}")
        print(f"  ROC-AUC  : {auc:.4f}")
        print(f"  F1 (fail): {report.get('1', {}).get('f1-score', 0):.4f}")
        print(classification_report(y_test, y_pred))

        if auc > best_auc:
            best_auc = auc
            best_model_name = name

    # 5. Save best model + feature engineer
    best_model = results[best_model_name]["model"]
    model_path = os.path.join(model_dir, "failure_model.pkl")
    fe_path = os.path.join(model_dir, "feature_engineer.pkl")

    joblib.dump(best_model, model_path)
    fe.save(fe_path)

    print(f"\n{'='*50}")
    print(f"Best model: {best_model_name} (ROC-AUC: {best_auc:.4f})")
    print(f"Saved to  : {model_path}")

    # 6. Summary table
    summary = pd.DataFrame([
        {
            "Model": k,
            "Accuracy": f"{v['accuracy']:.4f}",
            "ROC-AUC": f"{v['auc']:.4f}",
            "Precision": f"{v['precision']:.4f}",
            "Recall": f"{v['recall']:.4f}",
            "F1": f"{v['f1']:.4f}",
        }
        for k, v in results.items()
    ])
    print("\nModel Comparison:")
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(model_dir, "model_comparison.csv"), index=False)

    return best_model, fe, results


if __name__ == "__main__":
    train()