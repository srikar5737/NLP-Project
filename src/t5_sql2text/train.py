"""Train a T5-small SQL-to-English model."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune T5-small for SQL-to-English.")
    parser.add_argument(
        "--train-file",
        "--train-json",
        dest="train_file",
        default="data/train/train_spider.json",
        help="Path to training file (JSON or CSV) with SQL-query and target text columns.",
    )
    parser.add_argument(
        "--output-dir",
        default="saved_models/t5_sql2text",
        help="Directory to save model and tokenizer.",
    )
    parser.add_argument("--model-name", default="google-t5/t5-small")
    parser.add_argument("--max-input-length", type=int, default=256)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from .utils import add_t5_prefix, ensure_dir, load_train_data
    except ImportError:  # pragma: no cover
        from utils import add_t5_prefix, ensure_dir, load_train_data

    from datasets import Dataset
    from sklearn.model_selection import train_test_split
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    output_dir = ensure_dir(args.output_dir)

    df = load_train_data(args.train_file)
    train_df, val_df = train_test_split(df, test_size=args.val_size, random_state=args.seed)

    train_df = train_df.copy()
    val_df = val_df.copy()
    train_df["input_text"] = train_df["query"].map(add_t5_prefix)
    val_df["input_text"] = val_df["query"].map(add_t5_prefix)

    train_ds = Dataset.from_pandas(train_df[["input_text", "question"]], preserve_index=False)
    val_ds = Dataset.from_pandas(val_df[["input_text", "question"]], preserve_index=False)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)

    def preprocess(batch):
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=args.max_input_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["question"],
            max_length=args.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    tokenized_val = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    train_args = Seq2SeqTrainingArguments(
        output_dir=str(Path(output_dir) / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        predict_with_generate=True,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=train_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved fine-tuned model to: {output_dir}")


if __name__ == "__main__":
    main()
