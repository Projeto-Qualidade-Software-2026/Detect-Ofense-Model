"""Leitura dos splits em um formato comum para todos os modelos.

Dois formatos de dados (escolhidos pelo `format:` do YAML de dados):

- `moderacao` (padrão, configs/data_moderacao.yaml): data/moderacao/*.csv gerados por
  scripts/build_moderacao.py, com 4 rótulos NAO_OFENSIVO | OFENSIVO | DISCURSO_ODIO | SENSIVEL.
- `binario` (legado, configs/data.yaml): HateBR + ToLD-Br, 2 rótulos NAO_OFENSIVO | OFENSIVO.

Nos dois casos o modelo enxerga a mesma coisa: um rótulo de classe (0..C-1, onde 0 é sempre
NAO_OFENSIVO) + categorias multi-rótulo (com máscara para quando a categoria é desconhecida).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import load_yaml, path
from ..text import normalize

CATEGORY_PREFIX = "cat_"
DEFAULT_DATA_CONFIG = "configs/data_moderacao.yaml"


@dataclass
class LabeledData:
    texts: list[str]               # já normalizados (entrada dos modelos)
    labels: np.ndarray             # (n,) int 0..C-1 — 0 = NAO_OFENSIVO
    label_names: list[str]
    categories: np.ndarray         # (n, k) 0/1, NaN = desconhecido
    category_names: list[str]
    sources: np.ndarray
    raw_texts: list[str] = field(default_factory=list)
    synthetic: np.ndarray | None = None   # (n,) bool — texto gerado por IA (ToxSyn)

    def __len__(self) -> int:
        return len(self.texts)

    @property
    def offensive(self) -> np.ndarray:
        """Binário 'tem algum problema?' (qualquer rótulo diferente de NAO_OFENSIVO)."""
        return (self.labels != 0).astype(np.int64)

    @property
    def category_mask(self) -> np.ndarray:
        """1 onde a categoria é conhecida, 0 onde não é."""
        return (~np.isnan(self.categories)).astype(np.float32)


def load_split(split: str, data_config: str | None = None) -> LabeledData:
    cfg = load_yaml(data_config or DEFAULT_DATA_CONFIG)
    if cfg.get("format", "binario") == "moderacao":
        return _load_moderacao(split, cfg)
    return _load_binario(split, cfg)


def _load_binario(split: str, cfg: dict) -> LabeledData:
    f = path(cfg["output_dir"]) / f"{split}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} não existe. Rode antes: python scripts/prepare_data.py")
    df = pd.read_csv(f, keep_default_na=True)
    df["text"] = df["text"].fillna("").astype(str)
    cats = cfg["categories"]
    return LabeledData(
        texts=df["text"].tolist(),
        labels=df["offensive"].to_numpy(dtype=np.int64),
        label_names=["NAO_OFENSIVO", "OFENSIVO"],
        categories=df[[CATEGORY_PREFIX + c for c in cats]].to_numpy(dtype=np.float32),
        category_names=cats,
        sources=df["source"].to_numpy(),
        raw_texts=df["text_raw"].fillna("").astype(str).tolist() if "text_raw" in df else df["text"].tolist(),
    )


def _load_moderacao(split: str, cfg: dict) -> LabeledData:
    f = path(cfg["dir"]) / f"{split}.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} não existe. Rode antes: python scripts/build_moderacao.py")
    df = pd.read_csv(f, dtype=str, keep_default_na=False)
    names = list(cfg["labels"])
    idx = {n: i for i, n in enumerate(names)}
    desconhecidos = set(df["rotulo"]) - set(idx)
    if desconhecidos:
        raise ValueError(f"rótulos fora do esquema em {f}: {desconhecidos}")

    cats = list(cfg["categories"])
    alias = cfg.get("category_aliases") or {}
    col = {c: j for j, c in enumerate(cats)}
    Y = np.zeros((len(df), len(cats)), dtype=np.float32)
    for i, raw in enumerate(df["categoria"]):
        for c in filter(None, raw.split(";")):
            j = col.get(alias.get(c, c))
            if j is not None:
                Y[i, j] = 1.0
    # Categoria é "conhecida" quando o texto é limpo (todas = 0) ou quando a fonte anotou
    # alguma categoria para ele. Ofensivo/ódio sem categoria (Fortuna, OffComBR...) fica NaN:
    # o treino das categorias simplesmente ignora essas linhas.
    known = (df["rotulo"] == names[0]).to_numpy() | (df["categoria"] != "").to_numpy()
    Y[~known] = np.nan

    raw = df["texto"].tolist()
    return LabeledData(
        texts=[normalize(t) for t in raw],
        labels=df["rotulo"].map(idx).to_numpy(dtype=np.int64),
        label_names=names,
        categories=Y,
        category_names=cats,
        sources=df["fonte"].to_numpy(),
        raw_texts=raw,
        synthetic=(df["sintetico"] == "1").to_numpy(),
    )
