"""Nível 3 — Mini-transformer escrito do zero (atenção implementada à mão).

Arquitetura (encoder estilo BERT, pre-LayerNorm):
    tokens BPE -> embedding + posição -> N x [Atenção multi-cabeça -> Feed-forward] -> pooling -> cabeças

Pode ser pré-treinado com MLM (scripts/pretrain.py) antes da classificação:
o modelo primeiro aprende português "adivinhando palavras escondidas" e depois
aprende a detectar ofensa. Isso ajuda muito quando há poucos exemplos rotulados.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import path
from ..data import LabeledData
from ..tokenization import BPETokenizer
from .torch_common import MultiTaskHeads, TorchOffenseModel


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model precisa ser divisível por n_heads"
        self.h, self.dk = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)  # 3 x (B,h,L,dk)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dk)                       # (B,h,L,L)
        scores = scores.masked_fill(key_mask[:, None, None, :] == 0, float("-inf"))   # ignora padding
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = (attn @ v).transpose(1, 2).reshape(B, L, D)
        return self.out(ctx)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), mask))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, d_model: int, n_heads: int, n_layers: int, d_ff: int, dropout: float, pad_id: int):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(EncoderBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(input_ids.size(1), device=input_ids.device)
        x = self.drop(self.tok(input_ids) + self.pos(pos)[None])
        for blk in self.blocks:
            x = blk(x, attention_mask)
        return self.ln(x)                                                             # (B, L, D)


class TransformerClassifier(nn.Module):
    def __init__(self, encoder: Encoder, d_model: int, n_labels: int, n_categories: int, dropout: float):
        super().__init__()
        self.encoder = encoder
        self.heads = MultiTaskHeads(2 * d_model, n_labels, n_categories, dropout)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.encoder(input_ids, attention_mask)
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        cls = h[:, 0]                                                                 # token [CLS]
        return self.heads(torch.cat([cls, mean], dim=-1))


class MLMHead(nn.Module):
    """Cabeça de pré-treino: prevê o token escondido. Pesos amarrados ao embedding."""

    def __init__(self, encoder: Encoder, d_model: int):
        super().__init__()
        self.encoder = encoder
        self.transform = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.bias = nn.Parameter(torch.zeros(encoder.tok.num_embeddings))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Retorna a perda só nas posições mascaradas (labels != -100).

        Calcular o vocabulário inteiro só onde há máscara economiza ~85% do custo da saída.
        """
        h = self.encoder(input_ids, attention_mask)
        sel = labels != -100
        h = self.transform(h[sel])                                                    # (n_mask, D)
        logits = F.linear(h, self.encoder.tok.weight, self.bias)                     # (n_mask, vocab)
        return F.cross_entropy(logits, labels[sel])


def build_encoder(params: dict[str, Any], tokenizer: BPETokenizer) -> Encoder:
    return Encoder(
        vocab_size=tokenizer.vocab_size,
        max_len=tokenizer.max_len,
        d_model=params.get("d_model", 256),
        n_heads=params.get("n_heads", 4),
        n_layers=params.get("n_layers", 4),
        d_ff=params.get("d_ff", 1024),
        dropout=params.get("dropout", 0.1),
        pad_id=tokenizer.pad_id,
    )


class TransformerModel(TorchOffenseModel):
    name = "transformer"

    def build_tokenizer(self, texts: list[str]) -> None:
        t = self.config.get("tokenizer", {})
        self.tokenizer = BPETokenizer.train(texts, t.get("vocab_size", 16000), t.get("min_frequency", 2), t.get("max_len", 128))
        print(f"[tokenizer] BPE próprio: {self.tokenizer.vocab_size} subpalavras")

    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer.encode(texts)

    def build_net(self) -> nn.Module:
        p = self.config.get("params", {})
        enc = build_encoder(p, self.tokenizer)
        return TransformerClassifier(
            enc, p.get("d_model", 256), len(self.label_names), len(self.category_names), p.get("dropout", 0.1)
        )

    def before_fit(self, train: LabeledData) -> None:
        pre_dir = path(self.config.get("pretrain", {}).get("output", "artifacts/transformer/_pretrained"))
        use_pre = self.train_cfg.get("init_from_pretrained", True) and (pre_dir / "encoder.pt").exists()
        if not use_pre:
            print("[transformer] sem pré-treino: treinando do zero só com os dados rotulados")
            super().before_fit(train)
            return
        print(f"[transformer] carregando pré-treino MLM de {pre_dir}")
        pre_meta = json.loads((pre_dir / "pretrain_meta.json").read_text(encoding="utf-8"))
        # a arquitetura tem que ser a mesma do pré-treino
        self.config["params"] = pre_meta["params"]
        self.tokenizer = BPETokenizer.load(pre_dir / "tokenizer.json")
        self.net = self.build_net()
        state = torch.load(pre_dir / "encoder.pt", map_location="cpu", weights_only=True)
        self.net.encoder.load_state_dict(state)

    def save_tokenizer(self, out: Path) -> None:
        self.tokenizer.save(out / "tokenizer.json")

    def load_tokenizer(self, model_dir: Path) -> None:
        self.tokenizer = BPETokenizer.load(model_dir / "tokenizer.json")
