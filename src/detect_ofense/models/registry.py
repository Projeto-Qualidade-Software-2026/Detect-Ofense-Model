"""Mapeia nome -> classe. Import preguiçoso: o baseline funciona sem PyTorch instalado."""
from __future__ import annotations

from pathlib import Path

from .base import OffenseModel

AVAILABLE = ("baseline", "neural", "transformer")


def get_model_class(name: str) -> type[OffenseModel]:
    if name == "baseline":
        from .baseline import BaselineModel

        return BaselineModel
    if name == "neural":
        from .neural import NeuralModel

        return NeuralModel
    if name == "transformer":
        from .transformer import TransformerModel

        return TransformerModel
    raise ValueError(f"Modelo desconhecido: {name}. Opções: {AVAILABLE}")


def load_model(model_dir: Path, device: str = "cpu") -> OffenseModel:
    meta = OffenseModel.read_meta(model_dir)
    return get_model_class(meta["model"]).load(model_dir, device)
