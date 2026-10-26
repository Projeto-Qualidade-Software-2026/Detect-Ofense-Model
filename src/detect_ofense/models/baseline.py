"""Nível 1 — TF-IDF (palavras + caracteres) + Regressão Logística.

Não é deep learning, mas é um modelo 100% treinado por você e serve de régua:
os níveis 2 e 3 só valem a pena se baterem este aqui.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..data import LabeledData
from .base import OffenseModel, compute_class_weights


class BaselineModel(OffenseModel):
    name = "baseline"

    def __init__(self, config: dict[str, Any], label_names: list[str], category_names: list[str]):
        super().__init__(config, label_names, category_names)
        p = config.get("params", {})
        self.word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=tuple(p.get("word_ngrams", [1, 2])),
            max_features=p.get("max_features_word", 50000),
            min_df=p.get("min_df", 2),
            sublinear_tf=True,
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(p.get("char_ngrams", [2, 5])),
            max_features=p.get("max_features_char", 100000),
            min_df=p.get("min_df", 2),
            sublinear_tf=True,
        )
        self.C = p.get("C", 0.5)
        self.class_weight = p.get("class_weight", "sqrt")
        self.class_weight_cap = p.get("class_weight_cap", 10.0)
        # categorias são binárias e bem representadas: "balanced" do sklearn funciona bem
        self._lr_kwargs = dict(C=self.C, class_weight="balanced", max_iter=2000)
        self.label_clf: LogisticRegression | None = None
        self.category_clfs: dict[str, LogisticRegression | None] = {}

    def _features(self, texts: list[str], fit: bool = False):
        if fit:
            return hstack([self.word_vec.fit_transform(texts), self.char_vec.fit_transform(texts)]).tocsr()
        return hstack([self.word_vec.transform(texts), self.char_vec.transform(texts)]).tocsr()

    def fit(self, train: LabeledData, val: LabeledData) -> dict[str, Any]:
        X = self._features(train.texts, fit=True)
        # Rótulo principal: UMA regressão logística multiclasse (softmax) sobre os C rótulos.
        # Cada rótulo ganha seu próprio vetor de pesos; a maior pontuação vence.
        w = compute_class_weights(train.labels, len(self.label_names), self.class_weight, self.class_weight_cap)
        self.label_clf = LogisticRegression(C=self.C, max_iter=3000).fit(X, train.labels, sample_weight=w[train.labels])

        # Uma regressão por categoria, só com as linhas que têm essa informação (ToLD-Br).
        mask = train.category_mask
        for j, cat in enumerate(self.category_names):
            rows = mask[:, j] == 1
            y = train.categories[rows, j].astype(int)
            if y.sum() < 2:
                self.category_clfs[cat] = None  # positivos insuficientes
                continue
            self.category_clfs[cat] = LogisticRegression(**self._lr_kwargs).fit(X[rows], y)
        return {"features": int(X.shape[1]), "class_weights": dict(zip(self.label_names, map(lambda v: round(float(v), 3), w)))}

    def predict_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X = self._features(texts)
        probs = np.zeros((len(texts), len(self.label_names)), dtype=np.float32)
        probs[:, self.label_clf.classes_] = self.label_clf.predict_proba(X)  # classe ausente no treino fica 0
        cats = np.zeros((len(texts), len(self.category_names)), dtype=np.float32)
        for j, cat in enumerate(self.category_names):
            clf = self.category_clfs.get(cat)
            if clf is not None:
                cats[:, j] = clf.predict_proba(X)[:, 1]
        return probs, cats

    def _save_weights(self, out: Path) -> None:
        joblib.dump(
            {
                "word_vec": self.word_vec,
                "char_vec": self.char_vec,
                "label_clf": self.label_clf,
                "category_clfs": self.category_clfs,
            },
            out / "model.joblib",
        )

    @classmethod
    def _load_weights(cls, model_dir: Path, meta: dict[str, Any], device: str) -> "BaselineModel":
        m = cls(meta["config"], meta["label_names"], meta["category_names"])
        state = joblib.load(model_dir / "model.joblib")
        m.word_vec, m.char_vec = state["word_vec"], state["char_vec"]
        m.label_clf, m.category_clfs = state["label_clf"], state["category_clfs"]
        return m
