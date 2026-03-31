# Experimental: Structure-Aware SQL-to-Text

This folder contains exploratory work that is **not** the main reproducible pipeline of this repository.

## What this includes
- `sql_parser.py`: parses SQL into tree/AST-like structures
- `model.py`: structure-aware model components (TreeLSTM-style encoding + copy-style decoding logic)
- `inference.py`: inference helper for the experimental model

## Purpose
These files represent an experimental extension inspired by structure-aware SQL-to-text ideas:
- SQL is parsed into a tree / AST representation
- The model uses structure-aware encoding
- Decoding includes copy-style behavior

## Important
- The **official main pipeline** for this project is the T5-small baseline in `src/t5_sql2text/` and `notebooks/`.
- This experimental folder is preserved for comparison and future work.
- Some experimental assets (older notebook outputs / saved files) may require additional manual setup.
- Experimental inference expects tree-model artifacts under `experimental/saved_models/` (or via `TREE2SEQ_MODEL_DIR`).
- Legacy notebooks in `experimental/notebooks/` and `experimental/data/eval/TestData.ipynb` are archived and may reference optional external raw datasets.
