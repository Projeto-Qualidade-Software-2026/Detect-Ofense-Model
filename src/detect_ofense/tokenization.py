"""Tokenizers treinados do zero com os NOSSOS dados (nenhum vocabulário pré-pronto).

- WordVocab: vocabulário por palavra (nível 2). Simples e fácil de inspecionar.
- train_bpe: BPE por subpalavras (nível 3). Lida melhor com palavras raras e variações
  ("desgraçado", "desgracado", "desgraçados" compartilham pedaços).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch

from .text import word_tokenize

PAD, UNK, CLS, SEP, MASK = "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"
SPECIALS = [PAD, UNK, CLS, SEP, MASK]


class WordVocab:
    def __init__(self, itos: list[str], max_len: int):
        self.itos = itos
        self.stoi = {t: i for i, t in enumerate(itos)}
        self.max_len = max_len

    @classmethod
    def build(cls, texts: list[str], vocab_size: int, min_freq: int, max_len: int) -> "WordVocab":
        counts = Counter(tok for t in texts for tok in word_tokenize(t))
        words = [w for w, c in counts.most_common(vocab_size - 2) if c >= min_freq]
        return cls([PAD, UNK] + words, max_len)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        ids = torch.zeros((len(texts), self.max_len), dtype=torch.long)
        for i, t in enumerate(texts):
            toks = [self.stoi.get(w, 1) for w in word_tokenize(t)][: self.max_len] or [1]
            ids[i, : len(toks)] = torch.tensor(toks)
        return {"input_ids": ids, "attention_mask": (ids != 0).long()}

    def save(self, f: Path) -> None:
        f.write_text(json.dumps({"itos": self.itos, "max_len": self.max_len}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, f: Path) -> "WordVocab":
        d = json.loads(f.read_text(encoding="utf-8"))
        return cls(d["itos"], d["max_len"])


class BPETokenizer:
    """Fina camada sobre a lib `tokenizers` (só o algoritmo; o vocabulário é aprendido aqui)."""

    def __init__(self, tok, max_len: int):
        self.tok = tok
        self.max_len = max_len
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding(pad_id=self.pad_id, pad_token=PAD, length=None)

    @classmethod
    def train(cls, texts: list[str], vocab_size: int, min_frequency: int, max_len: int) -> "BPETokenizer":
        from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers

        tok = Tokenizer(models.BPE(unk_token=UNK))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIALS
        )
        tok.train_from_iterator(texts, trainer=trainer)
        tok.post_processor = processors.TemplateProcessing(
            single=f"{CLS} $A", special_tokens=[(CLS, tok.token_to_id(CLS))]
        )
        return cls(tok, max_len)

    @property
    def pad_id(self) -> int:
        return self.tok.token_to_id(PAD)

    @property
    def mask_id(self) -> int:
        return self.tok.token_to_id(MASK)

    @property
    def vocab_size(self) -> int:
        return self.tok.get_vocab_size()

    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        out = self.tok.encode_batch([t if t else " " for t in texts])
        ids = torch.full((len(texts), self.max_len), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(texts), self.max_len), dtype=torch.long)
        for i, e in enumerate(out):
            n = len(e.ids)
            ids[i, :n] = torch.tensor(e.ids)
            mask[i, :n] = torch.tensor(e.attention_mask)
        return {"input_ids": ids, "attention_mask": mask}

    def save(self, f: Path) -> None:
        self.tok.save(str(f))
        f.with_suffix(".meta.json").write_text(json.dumps({"max_len": self.max_len}), encoding="utf-8")

    @classmethod
    def load(cls, f: Path) -> "BPETokenizer":
        from tokenizers import Tokenizer

        meta = json.loads(f.with_suffix(".meta.json").read_text(encoding="utf-8"))
        return cls(Tokenizer.from_file(str(f)), meta["max_len"])
