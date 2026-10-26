"""Métricas compartilhadas (sem depender de PyTorch)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y: np.ndarray, pred: np.ndarray, n_labels: int, min_support: int = 20) -> float:
    """F1 médio entre os rótulos, ignorando os com menos de `min_support` exemplos no conjunto.

    Com só 2-3 SENSIVEL na validação, um acerto a mais mudaria o F1 dele de 0 para 1 e
    sacudiria a média inteira — e o early stopping escolheria a época por sorte.
    """
    labels = [c for c in range(n_labels) if (y == c).sum() >= min_support] or list(range(n_labels))
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))
