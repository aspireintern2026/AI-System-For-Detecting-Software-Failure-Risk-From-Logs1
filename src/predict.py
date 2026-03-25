"""
predict.py
End-to-end inference pipeline.
Given raw log text (and optional metrics), returns a failure risk score.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(__file__))
from text_preprocessing import preprocess
from feature_engineering import FeatureEngineer


RISK_THRESHOLDS = {
    "Low":    (0.0, 0.40),
    "Medium": (0.40, 0.65),
    "High":   (0.65, 1.01),
}

ISSUE_KEYWORDS = {
    "Memory leak detected":        ["memory", "allocation", "heap", "oom", "out of memory"],
    "Database connection failure":  ["database", "connection", "timeout", "db"],
    "Disk space critical":          ["disk", "storage", "write", "full", "capacity"],
    "Service unavailable":          ["service", "unavailable", "down", "unreachable"],
    "Unhandled exception":          ["exception", "nullpointer", "stacktrace", "crash", "segfault"],
    "Network degradation":          ["network", "latency", "refused", "ssl", "packet"],
    "High resource utilization":    ["cpu", "load", "thread", "queue", "overflow"],
    "Authentication failure":       ["auth", "login", "credential", "unauthorized", "forbidden"],
}


def infer_issue(log_message: str) -> str:
    text = log_message.lower()
    for issue, keywords in ISSUE_KEYWORDS.items():
        if any(k in text for k in keywords):
            return issue
    return "Abnormal system behavior detected"


def risk_level(score: float) -> str:
    for level, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= score < hi:
            return level
    return "High"


class FailurePredictor:
    def __init__(
        self,
        model_path: str = "models/failure_model.pkl",
        fe_path: str = "models/feature_engineer.pkl",
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}. Run train_model.py first.")
        if not os.path.exists(fe_path):
            raise FileNotFoundError(f"Feature engineer not found: {fe_path}.")

        self.model = joblib.load(model_path)
        self.fe: FeatureEngineer = joblib.load(fe_path)
        print("FailurePredictor loaded.")

    def predict_single(
        self,
        log_message: str,
        log_level: str = "ERROR",
        cpu_usage: float = 50.0,
        memory_usage: float = 50.0,
        disk_usage: float = 50.0,
        network_latency: float = 100.0,
        server_id: str = "S01",
    ) -> dict:
        row = pd.DataFrame([{
            "log_level": log_level,
            "message": log_message,
            "cleaned_message": preprocess(log_message),
            "cpu_usage": cpu_usage,
            "memory_usage": memory_usage,
            "disk_usage": disk_usage,
            "network_latency": network_latency,
        }])

        X = self.fe.transform(row)
        prob = (
            self.model.predict_proba(X)[0, 1]
            if hasattr(self.model, "predict_proba")
            else float(self.model.predict(X)[0])
        )

        level = risk_level(prob)
        issue = infer_issue(log_message) if level != "Low" else "No issue detected"

        result = {
            "server_id": server_id,
            "log_message": log_message,
            "log_level": log_level,
            "failure_risk_score": round(float(prob), 4),
            "risk_level": level,
            "potential_issue": issue,
        }
        return result

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict failure risk for an entire DataFrame of logs."""
        if "cleaned_message" not in df.columns:
            df["cleaned_message"] = df["message"].apply(preprocess)
        X = self.fe.transform(df)
        probs = (
            self.model.predict_proba(X)[:, 1]
            if hasattr(self.model, "predict_proba")
            else self.model.predict(X).astype(float)
        )
        df = df.copy()
        df["failure_risk_score"] = probs.round(4)
        df["risk_level"] = df["failure_risk_score"].apply(risk_level)
        df["potential_issue"] = df["message"].apply(
            lambda m: infer_issue(m) if risk_level(df.loc[df["message"] == m, "failure_risk_score"].values[0]) != "Low" else "No issue"
        )
        return df


def format_output(result: dict) -> str:
    return (
        f"Server ID: {result['server_id']}\n"
        f"Failure Risk Score: {result['failure_risk_score']}\n"
        f"Risk Level: {result['risk_level']}\n\n"
        f"Potential Issue:\n{result['potential_issue']}"
    )


if __name__ == "__main__":
    predictor = FailurePredictor()

    test_logs = [
        ("INFO User authenticated successfully", "INFO", 20, 30, 40, 10),
        ("WARNING Disk usage at 92% capacity", "WARNING", 60, 70, 92, 150),
        ("ERROR Database connection timeout", "ERROR", 80, 85, 60, 400),
        ("CRITICAL Out of memory: killing process 4521", "CRITICAL", 99, 99, 80, 800),
    ]

    for msg, level, cpu, mem, disk, latency in test_logs:
        result = predictor.predict_single(
            log_message=msg, log_level=level,
            cpu_usage=cpu, memory_usage=mem,
            disk_usage=disk, network_latency=latency,
        )
        print(format_output(result))
        print("-" * 40)