
import torch
import torch.nn as nn

class TreeLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # for input, output, update
        self.W_iou = nn.Linear(input_size, 3 * hidden_size)
        self.U_iou = nn.Linear(hidden_size, 3 * hidden_size)
        # separate forget‐gate weights
        self.W_f = nn.Linear(input_size, hidden_size)
        self.U_f = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, child_c, child_h):
        # sum of child hidden states
        if child_h:
            h_sum = torch.sum(torch.cat([h.view(1, -1) for h in child_h], 0), 0, keepdim=True)
        else:
            h_sum = torch.zeros(1, self.hidden_size, device=x.device)

        # input, output, update gates
        iou = self.W_iou(x) + self.U_iou(h_sum)
        i, o, u = iou.chunk(3, dim=1)
        i = torch.sigmoid(i)
        o = torch.sigmoid(o)
        u = torch.tanh(u)

        # per‐child forget gates
        if child_c:
            fc = 0
            for c_j, h_j in zip(child_c, child_h):
                f_j = torch.sigmoid(self.W_f(x) + self.U_f(h_j.view(1, -1)))
                fc = fc + f_j * c_j
            c = i * u + fc
        else:
            c = i * u

        h = o * torch.tanh(c)
        return c, h


class TreeLSTMEncoder(nn.Module):
    def __init__(self, tree_vocab, input_size, hidden_size):
        super().__init__()
        self.tree_vocab = tree_vocab
        self.embedding = nn.Embedding(len(tree_vocab), input_size)
        self.cell = TreeLSTMCell(input_size, hidden_size)
        self.dropout = nn.Dropout(0.3)

    def forward(self, node):
        """
        Returns:
          (c_root, h_root), enc_states
          where enc_states is a tensor of shape [1, num_nodes, hidden_size]
        """
        all_states = []

        def recurse(n):
            child_cs, child_hs = [], []
            # process children
            for ch in n.get("children", []):
                c_j, h_j = recurse(ch)
                child_cs.append(c_j)
                child_hs.append(h_j)
            # lookup embedding
            idx = self.tree_vocab.get(n["type"], self.tree_vocab["<UNK>"])
            x = self.embedding(torch.tensor([idx], device=next(self.parameters()).device))
            x = self.dropout(x)
            # apply TreeLSTMCell
            c, h = self.cell(x, child_cs, child_hs)
            all_states.append(h)  # collect for attention
            return c, h

        c_root, h_root = recurse(node)
        # stack into [1, num_nodes, hidden_size]
        enc_states = torch.cat(all_states, dim=0).unsqueeze(0)
        return (c_root, h_root), enc_states
    
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BartForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

# ─── load BART‑base with fast attention ───────────────────────────
bart_for_gen = BartForConditionalGeneration.from_pretrained(
    "facebook/bart-base",
    attn_implementation="eager"
)
H_DEC = bart_for_gen.config.d_model  # typically 768

class Tree2SeqWithCopy(nn.Module):
    def __init__(self, tree_vocab, enc_input_size, enc_hidden_size):
        super().__init__()
        # 1) keep the AST encoder around (for one‑time use in Dataset)
        self.tree_encoder = TreeLSTMEncoder(tree_vocab, enc_input_size, enc_hidden_size)
        # 2) projection from AST hidden to BART hidden
        self.ast2dec = nn.Linear(enc_hidden_size, H_DEC)
        # 3) the bare BART model (encoder + decoder + lm_head)
        self.bart      = bart_for_gen.model
        self.lm_head   = bart_for_gen.lm_head
        # 4) pointer‑generator mixing
        self.p_gen     = nn.Linear(H_DEC * 2, 1)

    def forward_from_states(
        self,
        enc_states,             # Tensor [B, N_max, H_enc] (pre‑computed AST states)
        enc_mask,               # BoolTensor [B, N_max] (AST mask)
        src_input_ids,          # LongTensor [B, L_s]
        src_attention_mask,     # LongTensor [B, L_s]
        decoder_input_ids,      # LongTensor [B, T]
        decoder_attention_mask  # LongTensor [B, T]
    ):
        B, L_s = src_input_ids.size()
        device = src_input_ids.device

        # ── A) encode raw SQL text via BART’s encoder ─────────
        text_outputs = self.bart.encoder(
            input_ids=src_input_ids,
            attention_mask=src_attention_mask,
            return_dict=True,
        )
        text_states = text_outputs.last_hidden_state  # [B, L_s, H_DEC]

        # ── B) project AST states into BART hidden space ─────
        # enc_states: [B, N_max, H_enc]
        ast_proj = self.ast2dec(enc_states)            # [B, N_max, H_DEC]

        # ── C) concatenate along sequence dimension ──────────
        enc_states_comb = torch.cat([text_states, ast_proj], dim=1)  
        enc_mask_comb   = torch.cat([src_attention_mask, enc_mask], dim=1)

        encoder_outputs = BaseModelOutput(last_hidden_state=enc_states_comb)

        # ── D) run decoder with cross‑attention ─────────────
        dec_outputs = self.bart.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=encoder_outputs.last_hidden_state,
            encoder_attention_mask=enc_mask_comb,
            output_attentions=True,
            return_dict=True,
        )
        h_dec      = dec_outputs.last_hidden_state                 # [B, T, H_DEC]
        cross_attn = dec_outputs.cross_attentions[-1]              # [B, heads, T, L_s+N]
        attn_w     = cross_attn.mean(dim=1)                        # [B, T, L_s+N]

        # ── E) generation distribution ─────────────────────────
        logits     = self.lm_head(h_dec)                           # [B, T, V]
        vocab_dist = F.softmax(logits, dim=-1)                     # [B, T, V]

        # ── F) copy distribution (only over the SQL sub‑sequence) ──
        attn_sql  = attn_w[:, :, :L_s]                             # [B, T, L_s]
        copy_dist = torch.zeros_like(vocab_dist)                   # [B, T, V]
        copy_dist = copy_dist.scatter_add(
            dim=2,
            index=src_input_ids.unsqueeze(1).expand(-1, h_dec.size(1), -1),
            src=attn_sql
        )

        # ── G) mix generate vs copy ─────────────────────────────
        context = torch.bmm(attn_sql, enc_states_comb[:, :L_s, :])  # [B, T, H_DEC]
        p_gen   = torch.sigmoid(self.p_gen(torch.cat([h_dec, context], dim=-1)))  # [B, T, 1]

        final_dist = (1 - p_gen) * vocab_dist + p_gen * copy_dist  # [B, T, V]
        return final_dist

    # alias forward to forward_from_states
    forward = forward_from_states
