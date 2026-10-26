"""Ensemble de produção: média das probabilidades de vários modelos já treinados (decisão do Pedro, 25/out/2026).

Lista dos modelos em configs/ensemble_producao.yaml. Cada modelo é carregado de artifacts/ e todos precisam ter
os mesmos rótulos. As categorias auxiliares são alinhadas por NOME (modelos treinados com listas diferentes
funcionam; categoria que um modelo não tem é média só dos que têm).
Não é um OffenseModel treinável: só tem o que a API e a avaliação usam (predict_proba, label_names, category_names).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import load_yaml, path
from .registry import load_model


class EnsembleModel:
    name = "ensemble"

    def __init__(self, models: list, dirs: list[Path]):
        if not models:
            raise ValueError("ensemble sem modelos")
        self.models, self.dirs = models, dirs
        self.label_names = list(models[0].label_names)
        for m in models[1:]:
            if list(m.label_names) != self.label_names:
                raise ValueError("modelos do ensemble têm rótulos diferentes")
        cats: list[str] = []
        for m in models:
            cats += [c for c in m.category_names if c not in cats]
        self.category_names = cats

    @classmethod
    def from_yaml(cls, cfg_path: str | Path = "configs/ensemble_producao.yaml", device: str = "cpu", n: int | None = None) -> "EnsembleModel":
        cfg = load_yaml(cfg_path)
        dirs = [path(d) for d in cfg["modelos"]][: n or None]
        return cls([load_model(d, device) for d in dirs], dirs)

    def predict_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        labs, cat_sum, cat_n = [], np.zeros((len(texts), len(self.category_names)), np.float64), np.zeros(len(self.category_names))
        for m in self.models:
            p_lab, p_cat = m.predict_proba(texts)
            labs.append(np.asarray(p_lab, np.float64))
            for j, c in enumerate(m.category_names):
                k = self.category_names.index(c)
                cat_sum[:, k] += p_cat[:, j]
                cat_n[k] += 1
        p_lab = np.mean(labs, axis=0)
        return p_lab.astype(np.float32), (cat_sum / np.maximum(cat_n, 1)).astype(np.float32)

    def info_meta(self) -> dict[str, Any]:
        return {"model": self.name, "version": "+".join(d.name for d in self.dirs), "created_at": None, "test_metrics": None}
