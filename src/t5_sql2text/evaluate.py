"""Evaluate a trained T5 SQL-to-English model on bucketed CSV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate T5 SQL-to-English model.")
    parser.add_argument("--model-dir", default="saved_models/t5_sql2text")
    parser.add_argument("--eval-dir", default="data/eval")
    parser.add_argument("--results-dir", default="results/csv")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--pattern",
        default="test_*_queries.csv",
        help="Glob pattern for eval files under eval-dir.",
    )
    return parser.parse_args()


def generate_batch(generator, sql_values: List[str]) -> List[str]:
    try:
        from .utils import add_t5_prefix
    except ImportError:  # pragma: no cover
        from utils import add_t5_prefix

    prompts = [add_t5_prefix(sql) for sql in sql_values]
    outputs = generator(prompts)
    return [o["generated_text"].strip() for o in outputs]


def main() -> None:
    args = parse_args()
    import pandas as pd
    from transformers import pipeline
    try:
        from .utils import (
            SQL_COLUMN_CANDIDATES,
            TEXT_COLUMN_CANDIDATES,
            bucket_name_from_path,
            detect_column,
            ensure_dir,
            evaluate_predictions,
            load_csv_dataset,
        )
    except ImportError:  # pragma: no cover
        from utils import (
            SQL_COLUMN_CANDIDATES,
            TEXT_COLUMN_CANDIDATES,
            bucket_name_from_path,
            detect_column,
            ensure_dir,
            evaluate_predictions,
            load_csv_dataset,
        )

    if not Path(args.model_dir).exists():
        raise FileNotFoundError(
            f"Model directory not found: {args.model_dir}. "
            "Run training first or place model files in saved_models/t5_sql2text/."
        )

    results_dir = ensure_dir(args.results_dir)
    eval_dir = Path(args.eval_dir)
    eval_files = sorted(eval_dir.glob(args.pattern))
    if not eval_files:
        raise FileNotFoundError(f"No eval files found in {eval_dir} with pattern {args.pattern}")

    generator = pipeline(
        "text2text-generation",
        model=args.model_dir,
        tokenizer=args.model_dir,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )

    summary_rows = []
    for eval_file in eval_files:
        df = load_csv_dataset(eval_file)
        sql_col = detect_column(df, SQL_COLUMN_CANDIDATES, "SQL")
        text_col = detect_column(df, TEXT_COLUMN_CANDIDATES, "target text")

        predictions = generate_batch(generator, df[sql_col].tolist())
        bleu_scores, chrf_scores, ter_scores, summary = evaluate_predictions(
            references=df[text_col].tolist(),
            predictions=predictions,
        )

        out_df = df.copy()
        out_df["pred_question"] = predictions
        out_df["BLEU_score"] = bleu_scores
        out_df["CHRF_score"] = chrf_scores
        out_df["TER_score"] = ter_scores

        output_csv = results_dir / f"{eval_file.stem}_result.csv"
        out_df.to_csv(output_csv, index=False)

        bucket = bucket_name_from_path(eval_file)
        summary_row = {"bucket": bucket, "file": str(eval_file), "n_rows": len(df), **summary}
        summary_rows.append(summary_row)
        print(f"[{bucket}] saved: {output_csv}")
        print(json.dumps(summary_row, indent=2))

    summary_df = pd.DataFrame(summary_rows).sort_values("bucket")
    summary_path = results_dir / "metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
