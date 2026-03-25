"""
evaluate_model.py
Evaluates a trained failure-prediction model with detailed metrics and plots.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from text_preprocessing import preprocess_dataframe
from feature_engineering import FeatureEngineer


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Normal", "Failure"],
        yticklabels=["Normal", "Failure"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_roc_curve(y_true, y_prob, save_path=None):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#E63946", lw=2, label=f"ROC AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"ROC curve saved to {save_path}")
    plt.close()
    return auc


def plot_pr_curve(y_true, y_prob, save_path=None):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color="#457B9D", lw=2, label=f"AP = {ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"PR curve saved to {save_path}")
    plt.close()


def evaluate(
    data_path: str = "data/processed/processed_logs.csv",
    model_path: str = "models/failure_model.pkl",
    fe_path: str = "models/feature_engineer.pkl",
    report_dir: str = "reports/",
):
    os.makedirs(report_dir, exist_ok=True)

    # Load artifacts
    model = joblib.load(model_path)
    fe: FeatureEngineer = joblib.load(fe_path)
    print(f"Loaded model from {model_path}")

    # Load & preprocess data
    df = pd.read_csv(data_path)
    df.dropna(subset=["message", "failure"], inplace=True)
    df = preprocess_dataframe(df)

    X = fe.transform(df)
    y = df["failure"].values

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred

    # Metrics
    print("\n" + "=" * 50)
    print("EVALUATION REPORT")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=["Normal", "Failure"]))

    auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC: {auc:.4f}")

    # Plots
    plot_confusion_matrix(y_test, y_pred, save_path=os.path.join(report_dir, "confusion_matrix.png"))
    plot_roc_curve(y_test, y_prob, save_path=os.path.join(report_dir, "roc_curve.png"))
    plot_pr_curve(y_test, y_prob, save_path=os.path.join(report_dir, "pr_curve.png"))

    # Save metrics CSV
    report = classification_report(y_test, y_pred, output_dict=True)
    metrics_df = pd.DataFrame(report).transpose()
    metrics_df.to_csv(os.path.join(report_dir, "evaluation_metrics.csv"))
    print(f"\nReports saved to {report_dir}")


if __name__ == "__main__":
    evaluate()