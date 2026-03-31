# inference.py

import torch
import pickle
import json
from transformers import BartTokenizer
from model import Tree2SeqWithCopy
from sql_parser import parse_sql_to_tree

# ─── 1) Load Tokenizer ─────────────────────────────────────────
_tokenizer = BartTokenizer.from_pretrained("saved_models/tokenizer_copy")

# ─── 2) Load AST vocab & model config ─────────────────────────
with open("saved_models/tree_vocab.pkl", "rb") as f:
    _tree_vocab = pickle.load(f)
with open("saved_models/model_config.json", "r") as f:
    _cfg = json.load(f)

# ─── 3) Instantiate & load the trained model ─────────────────
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = Tree2SeqWithCopy(
    tree_vocab      = _tree_vocab,
    enc_input_size  = _cfg["enc_input_size"],
    enc_hidden_size = _cfg["enc_hidden_size"],
)
_model.bart.resize_token_embeddings(len(_tokenizer))
_state = torch.load("saved_models/best_model.pt", map_location=_device)
_model.load_state_dict(_state)
_model.to(_device).eval()


def sql_to_text(sql: str, max_len: int = 30) -> str:
    """
    Translate a SQL string → natural language using the trained Tree2Seq model.
    """
    # 1) Parse SQL → AST
    tree = parse_sql_to_tree(sql)

    # 2) Encode AST
    (_, _), ast_states = _model.tree_encoder(tree)     # [1, N, H_enc]
    ast_states = ast_states.to(_device)
    ast_mask   = torch.ones(1, ast_states.size(1), dtype=torch.bool, device=_device)

    # 3) Tokenize SQL text
    enc = _tokenizer(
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
        _tokenizer.bos_token_id,
        dtype=torch.long,
        device=_device,
    )
    for _ in range(max_len):
        with torch.no_grad():
            dist = _model(
                enc_states=ast_states,
                enc_mask=ast_mask,
                src_input_ids=src_ids,
                src_attention_mask=src_mask,
                decoder_input_ids=generated,
                decoder_attention_mask=(generated != _tokenizer.pad_token_id).long(),
            )
        next_tok = dist[:, -1:].argmax(dim=-1)
        generated = torch.cat([generated, next_tok], dim=1)
        if next_tok.item() == _tokenizer.eos_token_id:
            break

    # 5) Detokenize output
    gen_ids = generated[0].tolist()[1:]  # drop BOS
    if _tokenizer.eos_token_id in gen_ids:
        gen_ids = gen_ids[:gen_ids.index(_tokenizer.eos_token_id)]
    toks = _tokenizer.convert_ids_to_tokens(gen_ids)
    toks = [t for t in toks if t not in _tokenizer.all_special_tokens]
    return _tokenizer.convert_tokens_to_string(toks)