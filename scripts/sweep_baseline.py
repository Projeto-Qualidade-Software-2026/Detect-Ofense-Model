"""Varre a força de regularização (C) e o peso de classe do baseline e mostra treino x validação.

C pequeno  -> regularização forte -> pesos pequenos -> modelo simples demais (underfitting)
C grande   -> regularização fraca -> pesos livres   -> modelo decora o treino (overfitting)

F1 = macro-F1 entre os rótulos (ignora SENSIVEL na validação: só ~3 exemplos).

    python scripts/sweep_baseline.py
"""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from detect_ofense.config import REPORTS, load_yaml
from detect_ofense.data import load_split
from detect_ofense.metrics import macro_f1
from detect_ofense.models.base import compute_class_weights
from detect_ofense.models.baseline import BaselineModel

if __name__ == "__main__":
    cfg = load_yaml("configs/baseline.yaml")
    train, val = load_split("train", cfg.get("data")), load_split("val", cfg.get("data"))
    C_ = len(train.label_names)
    m = BaselineModel(cfg, train.label_names, train.category_names)
    Xtr = m._features(train.texts, fit=True)
    Xva = m._features(val.texts)
    real = ~val.synthetic if val.synthetic is not None else np.ones(len(val), bool)
    rows = []

    def fit(C, mode):
        w = compute_class_weights(train.labels, C_, mode)
        return LogisticRegression(C=C, max_iter=3000).fit(Xtr, train.labels, sample_weight=w[train.labels])

    print("1) Regularização (class_weight=sqrt)")
    print(f"{'C':>6} | {'F1 treino':>9} | {'F1 valid.':>9} | {'F1 val real':>11} | {'gap':>6} | {'|peso| médio':>12}")
    for C in [0.05, 0.2, 0.5, 2, 8]:
        clf = fit(C, "sqrt")
        ftr = macro_f1(train.labels, clf.predict(Xtr), C_)
        pv = clf.predict(Xva)
        fva, frl = macro_f1(val.labels, pv, C_), macro_f1(val.labels[real], pv[real], C_)
        wabs = float(np.abs(clf.coef_).mean())
        rows.append({"exp": "C", "C": C, "train_f1": round(ftr, 4), "val_f1": round(fva, 4), "val_f1_real": round(frl, 4)})
        print(f"{C:>6} | {ftr:9.4f} | {fva:9.4f} | {frl:11.4f} | {ftr - fva:6.3f} | {wabs:12.4f}")

    print(f"\n2) Peso de classe (C={cfg['params'].get('C', 0.5)})")
    print(f"{'class_weight':>12} | {'F1 valid.':>9} | " + " | ".join(f"{n[:10]:>10}" for n in train.label_names))
    for mode in ["none", "sqrt", "balanced"]:
        clf = fit(cfg["params"].get("C", 0.5), mode)
        pv = clf.predict(Xva)
        per = f1_score(val.labels, pv, labels=list(range(C_)), average=None, zero_division=0)
        rows.append({"exp": "class_weight", "mode": mode, "val_f1": round(macro_f1(val.labels, pv, C_), 4),
                     "per_label": dict(zip(train.label_names, map(float, per)))})
        print(f"{mode:>12} | {macro_f1(val.labels, pv, C_):9.4f} | " + " | ".join(f"{v:10.4f}" for v in per))

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "sweep_baseline.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n[ok] {REPORTS / 'sweep_baseline.json'}")
