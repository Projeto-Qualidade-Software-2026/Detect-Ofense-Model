"""Nível 2 — Rede neural própria: Embedding -> BiGRU -> pooling (máx + média) -> cabeças.

Os embeddings começam aleatórios e são aprendidos só com os nossos dados — ou, com `params.embeddings`,
começam de um word2vec treinado em texto sem rótulo (scripts/treina_embeddings.py) e são ajustados no treino.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..config import path as _path

from ..tokenization import WordVocab
from .torch_common import MultiTaskHeads, TorchOffenseModel


class BiGRUNet(nn.Module):
    def __init__(self, vocab_size: int, n_labels: int, n_categories: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.rnn = nn.GRU(
            embed_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.heads = MultiTaskHeads(4 * hidden_dim, n_labels, n_categories, dropout)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        lengths = attention_mask.sum(1).clamp(min=1).cpu()
        x = self.emb_drop(self.embed(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=input_ids.size(1))
        m = attention_mask.unsqueeze(-1).to(out.dtype)
        mean = (out * m).sum(1) / m.sum(1).clamp(min=1)
        mx = out.masked_fill(m == 0, -1e4).max(1).values
        return self.heads(torch.cat([mean, mx], dim=-1))


class NeuralModel(TorchOffenseModel):
    name = "neural"

    def build_tokenizer(self, texts: list[str]) -> None:
        t = self.config.get("tokenizer", {})
        n_vocab = t.get("vocab_size", 30000)
        self.tokenizer = WordVocab.build(texts, n_vocab, t.get("min_freq", 2), t.get("max_len", 128))
        emb = self.config.get("params", {}).get("embeddings")
        if emb:  # completa o vocabulário com palavras que só o word2vec viu (já chegam com um vetor que faz sentido)
            itos, ja = list(self.tokenizer.itos), set(self.tokenizer.itos)
            itos += [w for w in self._emb_words(emb) if w not in ja][: max(0, n_vocab - len(itos))]
            self.tokenizer = WordVocab(itos, self.tokenizer.max_len)
        print(f"[tokenizer] vocabulário próprio: {len(self.tokenizer)} palavras")

    @staticmethod
    def _emb_words(f: str) -> list[str]:
        with open(_path(f), encoding="utf-8") as fh:
            next(fh)
            return [ln.split(" ", 1)[0] for ln in fh]

    def before_fit(self, train) -> None:
        super().before_fit(train)
        emb = self.config.get("params", {}).get("embeddings")
        if not emb:
            return
        W = self.net.embed.weight.data
        achou = 0
        with open(_path(emb), encoding="utf-8") as fh:
            _, dim = map(int, next(fh).split())
            if dim != W.shape[1]:
                raise ValueError(f"{emb} tem dimensão {dim}, mas embed_dim = {W.shape[1]}")
            for ln in fh:
                w, vec = ln.rstrip().split(" ", 1)
                i = self.tokenizer.stoi.get(w)
                if i is not None and i > 1:
                    W[i] = torch.from_numpy(np.array(vec.split(), dtype=np.float32))
                    achou += 1
        print(f"[embeddings] {achou}/{len(self.tokenizer) - 2} palavras começam do word2vec ({emb})")

    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer.encode(texts)

    def build_net(self) -> nn.Module:
        p = self.config.get("params", {})
        return BiGRUNet(
            vocab_size=len(self.tokenizer),
            n_labels=len(self.label_names),
            n_categories=len(self.category_names),
            embed_dim=p.get("embed_dim", 200),
            hidden_dim=p.get("hidden_dim", 192),
            num_layers=p.get("num_layers", 1),
            dropout=p.get("dropout", 0.3),
        )

    def save_tokenizer(self, out: Path) -> None:
        self.tokenizer.save(out / "vocab.json")

    def load_tokenizer(self, model_dir: Path) -> None:
        self.tokenizer = WordVocab.load(model_dir / "vocab.json")
