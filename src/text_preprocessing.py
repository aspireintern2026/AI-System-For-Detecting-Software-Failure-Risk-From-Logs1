"""
text_preprocessing.py
Cleans and normalizes log messages for ML feature extraction.
"""

import re
import string
import pandas as pd

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer

    nltk.download("stopwords", quiet=True)
    nltk.download("punkt", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    NLTK_AVAILABLE = True
except Exception:
    STOP_WORDS = set()
    stemmer = None
    NLTK_AVAILABLE = False


# Patterns to strip from logs
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?")
_IP_RE = re.compile(r"\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_NUMBER_RE = re.compile(r"\b\d+\b")
_SPECIAL_RE = re.compile(r"[^a-zA-Z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_log(log: str) -> str:
    """Full cleaning pipeline for a single log message."""
    if not isinstance(log, str):
        return ""
    log = log.lower()
    log = _TIMESTAMP_RE.sub(" ", log)
    log = _IP_RE.sub(" <IP> ", log)
    log = _HEX_RE.sub(" <HEX> ", log)
    log = _NUMBER_RE.sub(" <NUM> ", log)
    log = _SPECIAL_RE.sub(" ", log)
    log = _WHITESPACE_RE.sub(" ", log).strip()
    return log


def tokenize(text: str) -> list[str]:
    """Split cleaned text into tokens."""
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Remove common English stopwords."""
    return [t for t in tokens if t not in STOP_WORDS]


def stem_tokens(tokens: list[str]) -> list[str]:
    """Apply Porter stemming."""
    if stemmer:
        return [stemmer.stem(t) for t in tokens]
    return tokens


def preprocess(log: str, use_stemming: bool = False) -> str:
    """Full preprocessing: clean → tokenize → remove stopwords → (stem) → rejoin."""
    cleaned = clean_log(log)
    tokens = tokenize(cleaned)
    tokens = remove_stopwords(tokens)
    if use_stemming:
        tokens = stem_tokens(tokens)
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame, column: str = "message") -> pd.DataFrame:
    """Apply preprocessing to an entire DataFrame column."""
    df = df.copy()
    df["cleaned_message"] = df[column].apply(preprocess)
    print(f"Preprocessed {len(df)} log messages.")
    return df


if __name__ == "__main__":
    samples = [
        "2024-01-15 12:05:33 ERROR Database connection timeout after 5000ms",
        "WARNING Disk usage at 92% capacity",
        "INFO User user_123 authenticated successfully",
        "CRITICAL Out of memory: killing process 4521",
    ]
    for s in samples:
        print(f"Original : {s}")
        print(f"Processed: {preprocess(s)}")
        print()