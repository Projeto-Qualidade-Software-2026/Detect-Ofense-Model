"""Monta configs/ensemble_v8.yaml com os 3 modelos v8 mais recentes (sufixos v8-a*, v8-b*, v8-c*) em artifacts/neural/.
Depois: python scripts/avalia_limpo.py ensemble:configs/ensemble_v8.yaml  e  python scripts/avalia_campus.py configs/ensemble_v8.yaml
"""
from __future__ import annotations

import sys

import _bootstrap  # noqa: F401
from detect_ofense.config import ARTIFACTS, path

achados = []
for suf in ("v8-a", "v8-b", "v8-c"):
    c = sorted(d for d in (ARTIFACTS / "neural").glob(f"*-{suf}*") if (d / "meta.json").exists())
    if not c:
        sys.exit(f"não achei modelo com sufixo {suf} em artifacts/neural (rodou configs/v8/{suf[-1]}.yaml?)")
    achados.append(c[-1])
txt = ("# Ensemble v8 (retreinado com os exemplos da rede universitária). Mesma ideia do ensemble_producao.yaml: média das probabilidades.\n"
       "metodo: media_das_probabilidades\nmodelos:\n" + "".join(f"  - artifacts/neural/{d.name}\n" for d in achados))
path("configs/ensemble_v8.yaml").write_text(txt, encoding="utf-8")
print(txt)
