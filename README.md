# SQL-to-English Generation (Semester NLP Project)

## 1) Project Title
**SQL-to-English Generation with T5 Baseline and Structure-Aware Exploration**

## 2) Project Overview
This project converts SQL queries into natural-language English descriptions/questions.  
The repository is standardized around a reproducible **T5-small fine-tuning pipeline** as the main deliverable for the semester project.

## 3) Problem Statement
Given a SQL query, generate a fluent English sentence that captures the same meaning.  
The goal is to support both simple queries and structurally complex queries.

## 4) Main Paper Inspiration
Main inspiration: **"SQL-to-Text Generation with Graph-to-Sequence Model"**.  
The project follows the paper motivation (structure-aware SQL understanding) while using a practical T5 baseline as the primary implementation path.

## 5) Main Approach in This Repo
The official pipeline is:
- Fine-tune `google-t5/t5-small` on SQL-question pairs
- Use a consistent prompt format (`translate SQL to English: ...`)
- Evaluate by SQL complexity buckets
- Report BLEU, chrF, and TER

## 6) Experimental Extension
An exploratory structure-aware extension is preserved in `experimental/`:
- SQL parsing into AST/tree
- TreeLSTM-style encoder + copy-style decoding components
- Kept for research exploration and future work

This extension is **not** the main reproducible pipeline for grading/reproduction.

## 7) Repository Structure
```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── train/
│   ├── eval/
│   └── processed/
├── notebooks/
│   ├── t5_training.ipynb
│   ├── evaluation.ipynb
│   └── data_preparation.ipynb
├── src/
│   └── t5_sql2text/
│       ├── __init__.py
│       ├── train.py
│       ├── evaluate.py
│       ├── predict.py
│       └── utils.py
├── experimental/
│   ├── README.md
│   ├── sql_parser.py
│   ├── model.py
│   └── inference.py
├── results/
│   ├── csv/
│   └── plots/
├── reports/
│   ├── final_report.pdf
│   └── presentation.pdf
└── saved_models/
```

## 8) Dataset / Data Organization
- `data/train/`: training data (e.g., `train_spider.json`)
- `data/eval/`: bucketed evaluation CSVs  
  (`test_simple_queries.csv`, `test_joins_queries.csv`, `test_nested_queries.csv`, `test_unions_queries.csv`, `test_groubby_queries.csv`)
- `data/processed/`: optional intermediate files

Each eval CSV includes SQL, reference English question, and bucket counters (`count_groupby`, `count_nested`, `count_joins`, `count_unions`).

## 9) Setup Instructions
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 10) Training Instructions
Main script:
```bash
python -m src.t5_sql2text.train \
  --train-file data/train/train_spider.json \
  --output-dir saved_models/t5_sql2text
```

Main notebook: `notebooks/t5_training.ipynb`

## 11) Evaluation Instructions
```bash
python -m src.t5_sql2text.evaluate \
  --model-dir saved_models/t5_sql2text \
  --eval-dir data/eval \
  --results-dir results/csv
```

Main notebook: `notebooks/evaluation.ipynb`

## 12) Inference / Prediction Instructions
```bash
python -m src.t5_sql2text.predict \
  --model-dir saved_models/t5_sql2text \
  --sql "SELECT area FROM state WHERE state_name = 'new mexico';"
```

## 13) Metrics Used
- **BLEU**: n-gram overlap precision-style metric
- **chrF**: character n-gram F-score, useful for surface similarity
- **TER**: translation edit rate (lower is better)

## 14) Results Summary
Evaluation is reported per SQL complexity bucket:
- Simple
- Join
- Nested
- Union
- Group By

Existing result CSVs are stored in `results/csv/`.  
The T5 baseline is the official reported system. Experimental tree-model outputs are preserved separately under `results/csv/experimental_tree2seq/`.

## 15) Limitations
- T5 baseline can produce semantically plausible but imprecise English for very complex SQL.
- Bucket sizes are imbalanced (for example, union category is much smaller).
- Evaluation is text-similarity based and does not fully capture semantic equivalence.

## 16) Future Work
- Improve structure-aware conditioning for complex SQL
- Add robust semantic evaluation beyond lexical overlap
- Compare larger instruction-tuned models with controlled reproducibility
- Integrate AST-aware experiments more tightly with main training/evaluation scripts

---

### Example Input / Output
**Input SQL**
```sql
SELECT area FROM state WHERE state_name = 'new mexico';
```

**Possible English Output**
```text
What is the area of the state named "new mexico"?
```

## Practical Reproducibility Notes (Fresh Clone)

### What works immediately after cloning
- Repository structure inspection and notebook/script review
- CLI interface checks:
  - `python -m src.t5_sql2text.train --help`
  - `python -m src.t5_sql2text.evaluate --help`
  - `python -m src.t5_sql2text.predict --help`

### What requires installing dependencies first
- Any actual training/evaluation/prediction run
- Install first with:
```bash
pip install -r requirements.txt
```

### What requires trained model artifacts
- Evaluation and prediction require files under `saved_models/t5_sql2text/`
- If no model is available, run training first:
```bash
python -m src.t5_sql2text.train --train-file data/train/train_spider.json
```

### Data format assumptions
- Training script accepts **JSON or CSV**:
  - JSON: records with `query` and `question` (Spider-style)
  - CSV: must contain SQL column (`query` or `sql`) and target text column (`question`, `target`, or `text`)
- Evaluation script expects CSV files in `data/eval/` with:
  - SQL column: `query` or `sql`
  - Reference text column: `question` (preferred), or `target`/`text`
