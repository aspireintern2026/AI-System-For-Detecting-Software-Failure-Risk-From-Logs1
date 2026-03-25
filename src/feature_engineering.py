"""
feature_engineering.py
Converts cleaned log messages and system metrics into ML-ready feature matrices.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Columns that represent system metrics
METRIC_COLS = ["cpu_usage", "memory_usage", "disk_usage", "network_latency"]

# Log level encoding
LOG_LEVEL_MAP = {"INFO": 0, "WARNING": 1, "ERROR": 2, "CRITICAL": 3, "DEBUG": 0}


class FeatureEngineer:
    def __init__(self, max_tfidf_features: int = 4000):
        self.max_tfidf_features = max_tfidf_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_tfidf_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.scaler = StandardScaler()
        self.fitted = False

    # ------------------------------------------------------------------
    # Helper feature derivation
    # ------------------------------------------------------------------

    @staticmethod
    def encode_log_level(df: pd.DataFrame) -> np.ndarray:
        levels = df["log_level"].map(LOG_LEVEL_MAP).fillna(0).values
        return levels.reshape(-1, 1)

    @staticmethod
    def extract_log_stats(df: pd.DataFrame) -> np.ndarray:
        """Message-level statistical features."""
        msg = df["message"].fillna("").astype(str)
        char_count = msg.str.len().values
        word_count = msg.str.split().str.len().fillna(0).values
        has_number = msg.str.contains(r"\d").astype(int).values
        has_exception = msg.str.lower().str.contains("exception|error|fail|timeout|crash").astype(int).values
        return np.column_stack([char_count, word_count, has_number, has_exception])

    @staticmethod
    def extract_metric_features(df: pd.DataFrame) -> np.ndarray:
        """Extract numeric system metrics; fill missing with median."""
        available = [c for c in METRIC_COLS if c in df.columns]
        if not available:
            return np.zeros((len(df), 1))
        return df[available].fillna(df[available].median()).values

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on training data and return combined feature matrix."""
        text_col = "cleaned_message" if "cleaned_message" in df.columns else "message"
        texts = df[text_col].fillna("").astype(str)

        tfidf = self.vectorizer.fit_transform(texts).toarray()
        level = self.encode_log_level(df)
        stats = self.extract_log_stats(df)
        metrics = self.extract_metric_features(df)

        # Combine then scale only dense features
        dense = np.hstack([level, stats, metrics])
        dense_scaled = self.scaler.fit_transform(dense)

        self.fitted = True
        print(f"TF-IDF features : {tfidf.shape[1]}")
        print(f"Dense features  : {dense_scaled.shape[1]}")
        return np.hstack([tfidf, dense_scaled])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using already-fitted encoders."""
        if not self.fitted:
            raise RuntimeError("FeatureEngineer must be fit before calling transform.")
        text_col = "cleaned_message" if "cleaned_message" in df.columns else "message"
        texts = df[text_col].fillna("").astype(str)

        tfidf = self.vectorizer.transform(texts).toarray()
        level = self.encode_log_level(df)
        stats = self.extract_log_stats(df)
        metrics = self.extract_metric_features(df)

        dense = np.hstack([level, stats, metrics])
        dense_scaled = self.scaler.transform(dense)
        return np.hstack([tfidf, dense_scaled])

    def save(self, path: str = "models/feature_engineer.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        print(f"FeatureEngineer saved to {path}")

    @classmethod
    def load(cls, path: str = "models/feature_engineer.pkl") -> "FeatureEngineer":
        obj = joblib.load(path)
        print(f"FeatureEngineer loaded from {path}")
        return obj


if __name__ == "__main__":
    from text_preprocessing import preprocess_dataframe

    df = pd.DataFrame({
        "log_level": ["INFO", "WARNING", "ERROR", "CRITICAL"],
        "message": [
            "User login successful",
            "Disk usage at 92% capacity",
            "Database connection timeout",
            "Out of memory: killing process",
        ],
        "cpu_usage": [20, 65, 85, 98],
        "memory_usage": [30, 70, 88, 99],
        "disk_usage": [40, 91, 75, 80],
        "network_latency": [10, 120, 250, 400],
        "failure": [0, 0, 1, 1],
    })

    df = preprocess_dataframe(df)
    fe = FeatureEngineer(max_tfidf_features=100)
    X = fe.fit_transform(df)
    print(f"Feature matrix shape: {X.shape}")