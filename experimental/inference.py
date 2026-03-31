# inference.py

import torch
import pickle
import json
import os
from pathlib import Path
from transformers import BartTokenizer
try:
    from experimental.model import Tree2SeqWithCopy
    from experimental.sql_parser import parse_sql_to_tree
except ImportError:  # pragma: no cover
    from model import Tree2SeqWithCopy
    from sql_parser import parse_sql_to_tree

_BASE_DIR = Path(__file__).resolve().parent
_MODEL_DIR = Path(os.getenv("TREE2SEQ_MODEL_DIR", _BASE_DIR / "saved_models"))
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_tokenizer = None
_model = None


def _load_resources():
    """Lazily load experimental artifacts so module import stays lightweight."""
    global _tokenizer, _model
    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    required = [
        _MODEL_DIR / "tokenizer_copy",
        _MODEL_DIR / "tree_vocab.pkl",
        _MODEL_DIR / "model_config.json",
        _MODEL_DIR / "best_model.pt",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Experimental model artifacts not found. Missing: "
            + ", ".join(missing)
            + ". Set TREE2SEQ_MODEL_DIR or place files under experimental/saved_models/."
        )

    _tokenizer = BartTokenizer.from_pretrained(str(_MODEL_DIR / "tokenizer_copy"))
    with open(_MODEL_DIR / "tree_vocab.pkl", "rb") as f:
        tree_vocab = pickle.load(f)
    with open(_MODEL_DIR / "model_config.json", "r") as f:
        cfg = json.load(f)

    _model = Tree2SeqWithCopy(
        tree_vocab=tree_vocab,
        enc_input_size=cfg["enc_input_size"],
        enc_hidden_size=cfg["enc_hidden_size"],
    )
    _model.bart.resize_token_embeddings(len(_tokenizer))
    state = torch.load(_MODEL_DIR / "best_model.pt", map_location=_device)
    _model.load_state_dict(state)
    _model.to(_device).eval()
    return _tokenizer, _model


def sql_to_text(sql: str, max_len: int = 30) -> str:
    """
    Translate a SQL string → natural language using the trained Tree2Seq model.
    """
    tokenizer, model = _load_resources()

    # 1) Parse SQL → AST
    tree = parse_sql_to_tree(sql)

    # 2) Encode AST
    (_, _), ast_states = model.tree_encoder(tree)     # [1, N, H_enc]
    ast_states = ast_states.to(_device)
    ast_mask   = torch.ones(1, ast_states.size(1), dtype=torch.bool, device=_device)

    # 3) Tokenize SQL text
    enc = tokenizer(
        sql,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(_device)
    src_ids  = enc["input_ids"]          # [1, L_s]
    src_mask = enc["attention_mask"]     # [1, L_s]

    # 4) Greedy decode loop
    generated = torch.full(
        (1, 1),
        tokenizer.bos_token_id,
        dtype=torch.long,
        device=_device,
    )
    for _ in range(max_len):
        with torch.no_grad():
            dist = model(
                enc_states=ast_states,
                enc_mask=ast_mask,
                src_input_ids=src_ids,
                src_attention_mask=src_mask,
                decoder_input_ids=generated,
                decoder_attention_mask=(generated != tokenizer.pad_token_id).long(),
            )
        next_tok = dist[:, -1:].argmax(dim=-1)
        generated = torch.cat([generated, next_tok], dim=1)
        if next_tok.item() == tokenizer.eos_token_id:
            break

    # 5) Detokenize output
    gen_ids = generated[0].tolist()[1:]  # drop BOS
    if tokenizer.eos_token_id in gen_ids:
        gen_ids = gen_ids[:gen_ids.index(tokenizer.eos_token_id)]
    toks = tokenizer.convert_ids_to_tokens(gen_ids)
    toks = [t for t in toks if t not in tokenizer.all_special_tokens]
    return tokenizer.convert_tokens_to_string(toks)