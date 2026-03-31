"""Run a single SQL-to-English prediction with a trained T5 model."""

from __future__ import annotations

import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict English text from SQL.")
    parser.add_argument("--model-dir", default="saved_models/t5_sql2text")
    parser.add_argument("--sql", required=True, help="SQL query to translate.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from pathlib import Path
    from transformers import pipeline
    try:
        from .utils import add_t5_prefix
    except ImportError:  # pragma: no cover
        from utils import add_t5_prefix

    if not Path(args.model_dir).exists():
        raise FileNotFoundError(
            f"Model directory not found: {args.model_dir}. "
            "Run training first or place model files in saved_models/t5_sql2text/."
        )

    generator = pipeline(
        "text2text-generation",
        model=args.model_dir,
        tokenizer=args.model_dir,
        max_new_tokens=args.max_new_tokens,
    )
    prompt = add_t5_prefix(args.sql)
    output = generator(prompt)[0]["generated_text"].strip()
    print("SQL:")
    print(args.sql)
    print("\nPrediction:")
    print(output)


if __name__ == "__main__":
    main()
