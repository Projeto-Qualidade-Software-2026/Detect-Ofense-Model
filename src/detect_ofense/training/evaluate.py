"""Métricas de avaliação + simulação da política de decisão no conjunto de teste.

Duas visões do mesmo modelo:
- MULTICLASSE (o que importa agora): acertou o rótulo certo entre os C? -> macro-F1, F1 por
  rótulo e matriz de confusão (quem é confundido com quem).
- BINÁRIA "tem problema?" (qualquer rótulo != NAO_OFENSIVO): continua útil para comparar com
  os modelos antigos e é o `offensive_score` que a API devolve ao PHP.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..data import LabeledData
from ..metrics import macro_f1


def problem_score(p_labels: np.ndarray) -> np.ndarray:
    """Probabilidade de 'tem algum problema' = 1 - P(NAO_OFENSIVO)."""
    return 1.0 - p_labels[:, 0]


def _binary(y: np.ndarray, p: np.ndarray, thr: float) -> dict[str, Any]:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(thr), 3),
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Limiar que maximiza F1 (calculado na VALIDAÇÃO, nunca no teste)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])]) if len(thr) else 0.5


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    return round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) > 1 else None


def multiclass(y: np.ndarray, p_labels: np.ndarray, names: list[str]) -> dict[str, Any]:
    pred = p_labels.argmax(1)
    ids = list(range(len(names)))
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=ids, zero_division=0)
    per = {}
    for i, n in enumerate(names):
        per[n] = {
            "support": int(sup[i]), "precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4),
            "f1": round(float(f1[i]), 4), "roc_auc_um_contra_todos": _auc((y == i).astype(int), p_labels[:, i]),
        }
        if sup[i] < 20:
            per[n]["note"] = "poucos exemplos: número instável, não confie"
    cm = confusion_matrix(y, pred, labels=ids)
    return {
        "macro_f1": round(macro_f1(y, pred, len(names)), 4),
        "macro_f1_todos_rotulos": round(float(f1_score(y, pred, labels=ids, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "per_label": per,
        # linhas = rótulo verdadeiro, colunas = previsto
        "confusion": {names[i]: {names[j]: int(cm[i, j]) for j in ids} for i in ids},
    }


def evaluate(
    data: LabeledData, p_labels: np.ndarray, p_cat: np.ndarray, tuned_threshold: float | None = None
) -> dict[str, Any]:
    y_bin = data.offensive
    p_off = problem_score(p_labels)
    rep: dict[str, Any] = {
        "rows": len(data),
        "labels": multiclass(data.labels, p_labels, data.label_names),
        "offensive": {"roc_auc": _auc(y_bin, p_off), "at_0.5": _binary(y_bin, p_off, 0.5)},
        "by_source": {},
        "categories": {},
    }
    if tuned_threshold is not None:
        rep["offensive"]["at_tuned"] = _binary(y_bin, p_off, tuned_threshold)
    if data.synthetic is not None and data.synthetic.any() and not data.synthetic.all():
        # Texto sintético é "fácil" (escrito por IA, sem gíria nem ironia) e infla a média.
        # ESTE é o número que mostra como o modelo vai no mundo real.
        real = ~data.synthetic
        rep["labels_sem_sinteticos"] = multiclass(data.labels[real], p_labels[real], data.label_names)
        rep["labels_sem_sinteticos"]["rows"] = int(real.sum())

    pred = p_labels.argmax(1)
    for src in np.unique(data.sources):
        m = data.sources == src
        rep["by_source"][str(src)] = {
            "rows": int(m.sum()),
            "macro_f1": round(macro_f1(data.labels[m], pred[m], len(data.label_names), min_support=10), 4),
            "accuracy": round(float((pred[m] == data.labels[m]).mean()), 4),
            "f1_ofensivo_sim_nao": round(f1_score(y_bin[m], p_off[m] >= 0.5, zero_division=0), 4),
            "roc_auc": _auc(y_bin[m], p_off[m]),
        }

    mask = data.category_mask
    for j, cat in enumerate(data.category_names):
        rows = mask[:, j] == 1
        yc = data.categories[rows, j].astype(int)
        pc = p_cat[rows, j]
        if yc.sum() == 0 or yc.sum() == len(yc):
            rep["categories"][cat] = {"positives": int(yc.sum()), "note": "sem positivos suficientes no split"}
            continue
        rep["categories"][cat] = {
            "positives": int(yc.sum()),
            "roc_auc": round(roc_auc_score(yc, pc), 4),
            "f1_at_0.5": round(f1_score(yc, pc >= 0.5, zero_division=0), 4),
        }
    return rep


def simulate_policy(policy, data: LabeledData, p_labels: np.ndarray, p_cat: np.ndarray) -> dict[str, Any]:
    """Como a política (approved/review/blocked) se comporta no teste.

    Os números mais importantes para moderação: quanto conteúdo problemático passou como
    'approved' (escapou) e quanto conteúdo limpo foi 'blocked' (bloqueio injusto).
    """
    p_off = problem_score(p_labels)
    statuses = np.array([
        policy.decide(
            float(p_off[i]),
            dict(zip(data.category_names, map(float, p_cat[i]))),
            dict(zip(data.label_names, map(float, p_labels[i]))),
        )[0]
        for i in range(len(data))
    ])
    y = data.offensive
    out = {"distribution": {s: int((statuses == s).sum()) for s in ("approved", "review", "blocked")}}
    off, clean = y == 1, y == 0
    out["offensive_escaped_as_approved"] = round(float((statuses[off] == "approved").mean()), 4) if off.any() else None
    out["clean_wrongly_blocked"] = round(float((statuses[clean] == "blocked").mean()), 4) if clean.any() else None
    out["sent_to_review"] = round(float((statuses == "review").mean()), 4)
    # o que acontece com cada rótulo verdadeiro (ex.: quanto DISCURSO_ODIO é bloqueado)
    out["by_true_label"] = {
        n: {s: round(float((statuses[data.labels == i] == s).mean()), 4) for s in ("approved", "review", "blocked")}
        for i, n in enumerate(data.label_names) if (data.labels == i).any()
    }
    return out
