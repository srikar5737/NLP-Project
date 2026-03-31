"""Shared helpers for training, evaluation, and prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF, TER


SQL_COLUMN_CANDIDATES = ("query", "sql")
TEXT_COLUMN_CANDIDATES = ("question", "target", "text")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as Path."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def detect_column(df: pd.DataFrame, candidates: Iterable[str], kind: str) -> str:
    """Return the first matching column from candidates."""
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find a {kind} column. Checked: {list(candidates)}")


def normalize_text(value: str) -> str:
    """Normalize whitespace in text fields."""
    if value is None:
        return ""
    return " ".join(str(value).strip().split())


def add_t5_prefix(sql: str) -> str:
    """Format model input in a T5-friendly style."""
    return f"translate SQL to English: {normalize_text(sql)}"


def load_csv_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV file and normalize SQL/text columns."""
    df = pd.read_csv(path)
    sql_col = detect_column(df, SQL_COLUMN_CANDIDATES, "SQL")
    text_col = detect_column(df, TEXT_COLUMN_CANDIDATES, "target text")
    df = df.copy()
    df[sql_col] = df[sql_col].astype(str).map(normalize_text)
    df[text_col] = df[text_col].astype(str).map(normalize_text)
    return df


def load_train_data(path: str | Path) -> pd.DataFrame:
    """Load training data from JSON or CSV into `query`/`question` columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    if path.suffix.lower() == ".json":
        with open(path, "r", encoding="utf-8") as f:
            items = json.load(f)
        df = pd.DataFrame(items)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Training file must be .json or .csv")

    sql_col = detect_column(df, SQL_COLUMN_CANDIDATES, "SQL")
    text_col = detect_column(df, TEXT_COLUMN_CANDIDATES, "target text")
    out = df[[sql_col, text_col]].copy()
    out.columns = ["query", "question"]
    out["query"] = out["query"].astype(str).map(normalize_text)
    out["question"] = out["question"].astype(str).map(normalize_text)
    return out


def load_train_json(path: str | Path) -> pd.DataFrame:
    """Backward-compatible alias for loading training data."""
    return load_train_data(path)


def evaluate_predictions(
    references: List[str], predictions: List[str]
) -> Tuple[List[float], List[float], List[float], Dict[str, float]]:
    """Compute row-level and corpus-level BLEU/chrF/TER."""
    bleu = BLEU(lowercase=True, effective_order=True)
    chrf = CHRF(lowercase=True)
    ter = TER(case_sensitive=False)

    bleu_scores: List[float] = []
    chrf_scores: List[float] = []
    ter_scores: List[float] = []
    for ref, pred in zip(references, predictions):
        bleu_scores.append(float(bleu.sentence_score(pred, [ref]).score))
        chrf_scores.append(float(chrf.sentence_score(pred, [ref]).score))
        ter_scores.append(float(ter.sentence_score(pred, [ref]).score))

    summary = {
        "bleu_mean": float(np.mean(bleu_scores)),
        "chrf_mean": float(np.mean(chrf_scores)),
        "ter_mean": float(np.mean(ter_scores)),
        "bleu_corpus": float(bleu.corpus_score(predictions, [references]).score),
        "chrf_corpus": float(chrf.corpus_score(predictions, [references]).score),
        "ter_corpus": float(ter.corpus_score(predictions, [references]).score),
    }
    return bleu_scores, chrf_scores, ter_scores, summary


def bucket_name_from_path(path: str | Path) -> str:
    """Convert eval CSV filename to a short bucket label."""
    stem = Path(path).stem
    stem = stem.replace("test_", "").replace("_queries", "")
    return stem
