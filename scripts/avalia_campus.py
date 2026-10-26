"""Avalia o bloqueio da rede universitária no teste separado data/avaliacao/campus_teste.csv (frases que NUNCA entram no treino).

Mostra, por categoria: % bloqueado só pelo MODELO+política (sem as regras de segurança) e % bloqueado COM as regras;
e, nos contraexemplos legítimos, % bloqueado por engano. Meta: positivos ~100% com regras, contraexemplos ~0%.
Uso:
    python scripts/avalia_campus.py                                   # ensemble de produção atual
    python scripts/avalia_campus.py configs/ensemble_v8.yaml          # ensemble retreinado (v8)
Opcional 2º argumento: política (padrão configs/policy.yaml).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from detect_ofense.config import path
from detect_ofense.inference.predictor import Predictor
from detect_ofense.text import normalize


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console do Windows (cp1252) quebra com emoji
    ens = sys.argv[1] if len(sys.argv) > 1 else "configs/ensemble_producao.yaml"
    pol = sys.argv[2] if len(sys.argv) > 2 else "configs/policy.yaml"
    d = pd.read_csv(path("data/avaliacao/campus_teste.csv"), dtype=str, keep_default_na=False)
    p = Predictor("ensemble", ens, pol, "cpu")
    com = p.analyze(d.texto.tolist())
    norm = [normalize(t) for t in d.texto]
    pl, pc = p.model.predict_proba(norm)
    sem = []
    for k in range(len(d)):
        labs = dict(zip(p.model.label_names, pl[k]))
        cats = dict(zip(p.model.category_names, pc[k]))
        sem.append(p.policy.decide(1 - float(pl[k, 0]), cats, labs)[0] == "blocked")
    d["bloq_sem_regras"] = sem
    d["bloq_com_regras"] = [r["status"] == "blocked" for r in com]
    d["motivo"] = [",".join(x["rule"] for x in r["reasons"][:2]) for r in com]
    print(f"ensemble: {ens} | política: {pol} | {len(d)} frases de teste\n")
    g = d.groupby("categoria").agg(n=("texto", "size"), so_modelo=("bloq_sem_regras", "mean"), com_regras=("bloq_com_regras", "mean"))
    print((g * [1, 100, 100]).round(0).astype({"n": int}).to_string())
    pos, neg = d[d.categoria != "contraexemplo_campus"], d[d.categoria == "contraexemplo_campus"]
    print(f"\nPOSITIVOS bloqueados: só modelo {pos.bloq_sem_regras.mean()*100:.0f}% | com regras {pos.bloq_com_regras.mean()*100:.0f}%")
    print(f"LEGÍTIMOS bloqueados por engano: só modelo {neg.bloq_sem_regras.mean()*100:.0f}% | com regras {neg.bloq_com_regras.mean()*100:.0f}%")
    print("\nPositivos que ainda PASSAM (com regras):")
    for t, c in zip(pos[~pos.bloq_com_regras].texto, pos[~pos.bloq_com_regras].categoria):
        print(f"  [{c}] {t}")
    print("\nLegítimos bloqueados por engano (com regras):")
    for t, m in zip(neg[neg.bloq_com_regras].texto, neg[neg.bloq_com_regras].motivo):
        print(f"  [{m}] {t}")


if __name__ == "__main__":
    main()
