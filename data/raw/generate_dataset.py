"""
Synthetic Log Dataset Generator
Generates realistic system logs for training the failure detection model.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

LOG_TEMPLATES = {
    "INFO": [
        "User authenticated successfully",
        "Service started on port {port}",
        "Request processed in {ms}ms",
        "Cache refreshed successfully",
        "Health check passed",
        "Scheduled job completed",
        "Database connection established",
        "Config loaded from file",
        "Session created for user {uid}",
        "Backup completed successfully",
    ],
    "WARNING": [
        "Disk usage at {pct}% capacity",
        "Memory usage approaching threshold: {pct}%",
        "Slow query detected: {ms}ms",
        "Retry attempt {n} for service call",
        "High CPU usage: {pct}%",
        "Connection pool nearing limit: {n}/{max}",
        "Response time degraded: {ms}ms",
        "Cache miss rate elevated: {pct}%",
        "Deprecated API endpoint accessed",
        "Rate limit approaching for client {uid}",
    ],
    "ERROR": [
        "Database connection timeout",
        "NullPointerException in module {mod}",
        "Failed to write to disk: permission denied",
        "Service {svc} returned HTTP 500",
        "Authentication failed for user {uid}",
        "Memory allocation failed",
        "Unhandled exception in thread {tid}",
        "Connection refused to {host}:{port}",
        "SSL certificate validation failed",
        "Queue overflow: dropping messages",
    ],
    "CRITICAL": [
        "Service unavailable: {svc} is down",
        "Out of memory: killing process",
        "Disk full: cannot write to {path}",
        "Database replication lag critical: {ms}ms",
        "Core dump detected in process {pid}",
        "System load critical: {load}",
        "Network interface failure detected",
        "Deadlock detected in database",
        "Security breach attempt detected",
        "Watchdog timeout: restarting service",
    ],
}

COMPONENTS = ["Auth", "Database", "API", "Cache", "Scheduler", "Network", "Storage", "Monitor"]


def fill_template(template):
    return (
        template
        .replace("{port}", str(random.randint(3000, 9999)))
        .replace("{ms}", str(random.randint(10, 5000)))
        .replace("{pct}", str(random.randint(60, 99)))
        .replace("{uid}", f"user_{random.randint(100, 999)}")
        .replace("{n}", str(random.randint(1, 10)))
        .replace("{max}", str(random.randint(50, 200)))
        .replace("{mod}", random.choice(["AuthModule", "DataService", "APIGateway"]))
        .replace("{svc}", random.choice(["PaymentService", "UserService", "OrderService"]))
        .replace("{tid}", f"thread-{random.randint(1, 50)}")
        .replace("{host}", f"192.168.1.{random.randint(1, 254)}")
        .replace("{path}", random.choice(["/var/log", "/tmp", "/data"]))
        .replace("{pid}", str(random.randint(1000, 9999)))
        .replace("{load}", f"{random.uniform(5.0, 15.0):.2f}")
    )


def assign_failure(level, message):
    """Determine failure label based on level and message content."""
    if level == "CRITICAL":
        return 1
    if level == "ERROR":
        keywords = ["timeout", "out of memory", "overflow", "exception", "failed", "refused"]
        return 1 if any(k in message.lower() for k in keywords) else random.choice([0, 1])
    if level == "WARNING":
        keywords = ["disk usage at 9", "memory usage approaching", "high cpu"]
        return 1 if any(k in message.lower() for k in keywords) else 0
    return 0


def generate_metrics(level):
    """Generate correlated system metrics based on log level."""
    base = {"INFO": 0.3, "WARNING": 0.6, "ERROR": 0.8, "CRITICAL": 0.95}[level]
    noise = lambda: random.uniform(-0.1, 0.1)
    return {
        "cpu_usage": round(min(100, base * 100 + noise() * 20), 2),
        "memory_usage": round(min(100, base * 100 + noise() * 15), 2),
        "disk_usage": round(min(100, (base * 0.7) * 100 + noise() * 10), 2),
        "network_latency": round(max(1, base * 300 + noise() * 50), 2),
    }


def generate_logs(n=2000):
    records = []
    start_time = datetime(2024, 1, 1, 0, 0, 0)

    level_weights = {"INFO": 0.55, "WARNING": 0.25, "ERROR": 0.15, "CRITICAL": 0.05}
    levels = list(level_weights.keys())
    weights = list(level_weights.values())

    for i in range(n):
        level = random.choices(levels, weights=weights)[0]
        message = fill_template(random.choice(LOG_TEMPLATES[level]))
        component = random.choice(COMPONENTS)
        timestamp = start_time + timedelta(seconds=i * random.randint(1, 60))
        metrics = generate_metrics(level)
        failure = assign_failure(level, message)

        records.append({
            "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "log_level": level,
            "component": component,
            "message": message,
            "cpu_usage": metrics["cpu_usage"],
            "memory_usage": metrics["memory_usage"],
            "disk_usage": metrics["disk_usage"],
            "network_latency": metrics["network_latency"],
            "failure": failure,
        })

    return pd.DataFrame(records)


if __name__ == "__main__":
    df = generate_logs(2000)
    df.to_csv("system_logs.csv", index=False)
    print(f"Generated {len(df)} log records.")
    print(df["failure"].value_counts())
    print(df.head())