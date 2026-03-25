"""
log_parser.py
Parses raw log files into structured DataFrames.
Supports CSV logs and plain-text log formats.
"""

import re
import pandas as pd
from pathlib import Path


# Regex for a common log format: [TIMESTAMP] [LEVEL] [COMPONENT] message
LOG_PATTERN = re.compile(
    r"(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})?"
    r"\s*(?P<log_level>INFO|WARNING|ERROR|CRITICAL|DEBUG)"
    r"\s*(?P<component>\w+)?\s*:?\s*(?P<message>.+)"
)


def parse_line(line: str) -> dict | None:
    """Parse a single log line using regex."""
    line = line.strip()
    if not line:
        return None
    match = LOG_PATTERN.search(line)
    if match:
        return match.groupdict()
    # Fallback: treat entire line as message with UNKNOWN level
    return {
        "timestamp": None,
        "log_level": "INFO",
        "component": "Unknown",
        "message": line,
    }


def parse_text_log(filepath: str) -> pd.DataFrame:
    """Parse a plain-text log file into a DataFrame."""
    records = []
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {filepath}")

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parsed = parse_line(line)
            if parsed:
                records.append(parsed)

    df = pd.DataFrame(records)
    df["failure"] = 0  # Default label; annotate externally
    return df


def parse_csv_log(filepath: str) -> pd.DataFrame:
    """Load a CSV-format log file."""
    df = pd.read_csv(filepath)
    required = ["log_level", "message"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    df.dropna(subset=["message"], inplace=True)
    return df


def load_logs(filepath: str) -> pd.DataFrame:
    """Auto-detect format and load logs."""
    if filepath.endswith(".csv"):
        df = parse_csv_log(filepath)
    else:
        df = parse_text_log(filepath)

    print(f"Loaded {len(df)} log records from {filepath}")
    print(f"Columns: {list(df.columns)}")
    return df


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "system_logs.csv"
    df = load_logs(path)
    print(df.head())