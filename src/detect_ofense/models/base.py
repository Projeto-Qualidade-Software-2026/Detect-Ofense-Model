"""Interface comum: todo modelo (baseline, neural, transformer) segue este contrato.

Assim o treino, a avaliação e a API não precisam saber qual modelo está por trás.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ..data import LabeledData


class OffenseModel(ABC):
    name: str = "base"

    def __init__(self, config: dict[str, Any], label_names: list[str], category_names: list[str]):
        self.config = config
        self.label_names = list(label_names)        # índice 0 = NAO_OFENSIVO
        self.category_names = list(category_names)

    @abstractmethod
    def fit(self, train: LabeledData, val: LabeledData) -> dict[str, Any]:
        """Treina e devolve um histórico/resumo do treino."""

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Recebe textos JÁ normalizados.

        Retorna (prob_rotulos: (n, C) somando 1 por linha, prob_categorias: (n, k)).
        """

    @abstractmethod
    def _save_weights(self, out: Path) -> None: ...

    @classmethod
    @abstractmethod
    def _load_weights(cls, model_dir: Path, meta: dict[str, Any], device: str) -> "OffenseModel": ...

    # ---- persistência comum -------------------------------------------------
    def save(self, out: Path, extra_meta: dict[str, Any] | None = None) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self._save_weights(out)
        meta = {
            "model": self.name,
            "config": self.config,
            "label_names": self.label_names,
            "category_names": self.category_names,
            **(extra_meta or {}),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def read_meta(model_dir: Path) -> dict[str, Any]:
        return json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))

    @classmethod
    def load(cls, model_dir: Path, device: str = "cpu") -> "OffenseModel":
        meta = cls.read_meta(model_dir)
        if "label_names" not in meta:
            raise ValueError(
                f"{model_dir} é do esquema antigo (só ofensivo sim/não). Retreine com o dataset de 4 rótulos: "
                f"python scripts/train.py --config configs/{meta.get('model', 'baseline')}.yaml"
            )
        return cls._load_weights(model_dir, meta, device)


def compute_class_weights(labels: np.ndarray, n_classes: int, mode: str | None = "sqrt", cap: float = 10.0) -> np.ndarray:
    """Peso de cada classe na perda. Classe rara pesa mais para o modelo não ignorá-la.

    - "balanced": n / (C * n_classe)  -> cada classe pesa igual no total (agressivo)
    - "sqrt":     raiz do balanced     -> meio-termo (padrão; evita exagero em classe minúscula)
    - None:       tudo 1
    `cap` limita o peso máximo: com SENSIVEL tendo ~60 exemplos, "balanced" daria ~300x,
    e o modelo passaria a ver SENSIVEL em todo lugar.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    if mode in (None, "none"):
        return np.ones(n_classes)
    w = len(labels) / (n_classes * np.clip(counts, 1, None))
    if mode == "sqrt":
        w = np.sqrt(w)
    elif mode != "balanced":
        raise ValueError(f"class_weight desconhecido: {mode}")
    w = w / w[counts > 0].min()     # classe mais comum = 1
    return np.clip(w, None, cap)    # nenhuma classe pesa mais que `cap` vezes a mais comum
