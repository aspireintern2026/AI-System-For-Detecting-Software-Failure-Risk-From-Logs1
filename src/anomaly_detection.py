"""
anomaly_detection.py
Detects unusual system behavior using unsupervised methods:
  - Isolation Forest
  - Z-score anomaly detection
  - Optional: Autoencoder (requires TensorFlow)
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from text_preprocessing import preprocess_dataframe
from feature_engineering import FeatureEngineer, METRIC_COLS


# ─────────────────────────────────────────────
# Z-score detector
# ─────────────────────────────────────────────

def zscore_anomalies(df: pd.DataFrame, threshold: float = 2.5) -> pd.Series:
    """Flag rows where any metric deviates more than `threshold` std devs."""
    available = [c for c in METRIC_COLS if c in df.columns]
    if not available:
        return pd.Series(False, index=df.index)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[available].fillna(0))
    z_max = np.abs(scaled).max(axis=1)
    return pd.Series(z_max > threshold, index=df.index)


# ─────────────────────────────────────────────
# Isolation Forest detector
# ─────────────────────────────────────────────

class IsolationForestDetector:
    def __init__(self, contamination: float = 0.05, n_estimators: int = 100):
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
        )
        self.scaler = StandardScaler()
        self.fitted = False

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        available = [c for c in METRIC_COLS if c in df.columns]
        if available:
            metric_mat = df[available].fillna(df[available].median()).values
        else:
            metric_mat = np.zeros((len(df), 1))

        # Log level as numeric
        level_map = {"INFO": 0, "WARNING": 1, "ERROR": 2, "CRITICAL": 3}
        levels = df["log_level"].map(level_map).fillna(0).values.reshape(-1, 1)
        return np.hstack([metric_mat, levels])

    def fit(self, df: pd.DataFrame):
        X = self._build_features(df)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.fitted = True
        print("IsolationForest fitted.")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Returns 1 for normal, -1 for anomaly (sklearn convention)."""
        X = self._build_features(df)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        """Returns raw anomaly scores (more negative = more anomalous)."""
        X = self._build_features(df)
        X_scaled = self.scaler.transform(X)
        return self.model.score_samples(X_scaled)

    def save(self, path: str = "models/anomaly_detector.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"Anomaly detector saved to {path}")

    @classmethod
    def load(cls, path: str) -> "IsolationForestDetector":
        return joblib.load(path)


# ─────────────────────────────────────────────
# Visualization
# ─────────────────────────────────────────────

def plot_anomaly_scores(df: pd.DataFrame, scores: np.ndarray, labels: np.ndarray, save_path: str = None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Score distribution
    axes[0].hist(scores[labels == 1], bins=40, alpha=0.6, color="#457B9D", label="Normal")
    axes[0].hist(scores[labels == -1], bins=40, alpha=0.6, color="#E63946", label="Anomaly")
    axes[0].set_xlabel("Anomaly Score")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Anomaly Score Distribution")
    axes[0].legend()

    # Time series
    time_idx = np.arange(len(scores))
    colors = np.where(labels == -1, "#E63946", "#457B9D")
    axes[1].scatter(time_idx, scores, c=colors, s=10, alpha=0.6)
    axes[1].set_xlabel("Log Index")
    axes[1].set_ylabel("Anomaly Score")
    axes[1].set_title("Anomaly Scores over Time")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120)
        print(f"Anomaly plot saved to {save_path}")
    plt.close()


# ─────────────────────────────────────────────
# Main: train & evaluate anomaly detector
# ─────────────────────────────────────────────

def run_anomaly_detection(
    data_path: str = "data/processed/processed_logs.csv",
    model_dir: str = "models/",
    report_dir: str = "reports/",
    contamination: float = 0.05,
):
    os.makedirs(report_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    df.dropna(subset=["message"], inplace=True)
    df = preprocess_dataframe(df)

    # Z-score detection
    df["zscore_anomaly"] = zscore_anomalies(df)
    print(f"Z-score anomalies detected: {df['zscore_anomaly'].sum()}")

    # Isolation Forest
    detector = IsolationForestDetector(contamination=contamination)
    detector.fit(df)
    df["if_label"] = detector.predict(df)
    df["if_score"] = detector.anomaly_scores(df)

    n_anomalies = (df["if_label"] == -1).sum()
    print(f"Isolation Forest anomalies: {n_anomalies} / {len(df)} ({n_anomalies / len(df):.2%})")

    # Save & plot
    detector.save(os.path.join(model_dir, "anomaly_detector.pkl"))
    plot_anomaly_scores(
        df, df["if_score"].values, df["if_label"].values,
        save_path=os.path.join(report_dir, "anomaly_scores.png")
    )

    anomalies = df[df["if_label"] == -1][["timestamp", "log_level", "message", "if_score"]].head(20)
    print("\nTop anomalies:")
    print(anomalies.to_string(index=False))

    anomalies.to_csv(os.path.join(report_dir, "detected_anomalies.csv"), index=False)
    return detector, df


if __name__ == "__main__":
    run_anomaly_detection()