"""Análise de erros: onde o modelo erra no conjunto de VALIDAÇÃO.

Gera reports/erros_<modelo>_<versao>.csv com:
  - erros de rótulo (verdade x previsto), dos mais "confiantes" primeiro -> o que o modelo
    aprendeu errado OU rótulo errado no dataset (acontece bastante!)
  - casos de dúvida (as duas maiores probabilidades quase empatadas) -> os melhores
    candidatos para rotular à mão (active learning)

Usamos a validação (e não o teste) para que o teste continue "virgem" e honesto.

    python scripts/error_analysis.py --model baseline
    python scripts/error_analysis.py --model neural --only DISCURSO_ODIO
"""
import argparse

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from detect_ofense.config import REPORTS, model_dir
from detect_ofense.data import load_split
from detect_ofense.models import load_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="baseline")
    ap.add_argument("--version", default="latest")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--only", help="mostra só erros cujo rótulo verdadeiro é este (ex.: OFENSIVO)")
    ap.add_argument("--show", type=int, default=8)
    args = ap.parse_args()

    d = model_dir(args.model, args.version)
    m = load_model(d)
    data = load_split(args.split, m.read_meta(d).get("data_config"))
    p, _ = m.predict_proba(data.texts)
    names = np.array(m.label_names)
    pred = p.argmax(1)
    top2 = np.sort(p, axis=1)[:, -2:]
    df = pd.DataFrame({
        "verdade": names[data.labels], "previsto": names[pred],
        "confianca": np.round(p.max(1), 4), "margem": np.round(top2[:, 1] - top2[:, 0], 4),
        "fonte": data.sources, "texto": data.raw_texts,
    })
    df["erro"] = df.verdade != df.previsto

    print(f"{args.model} {d.name} | {args.split}: {len(df)} textos | {int(df.erro.sum())} erros "
          f"({df.erro.mean():.1%})")
    print("\ntaxa de erro por fonte:")
    print(df.groupby("fonte")["erro"].mean().round(3).sort_values(ascending=False).to_string())
    print("\nconfusões mais comuns (verdade -> previsto):")
    print(df[df.erro].groupby(["verdade", "previsto"]).size().sort_values(ascending=False).head(8).to_string())

    err = df[df.erro].sort_values("confianca", ascending=False)
    if args.only:
        err = err[err.verdade == args.only]
    for (t, pr), part in err.groupby(["verdade", "previsto"], sort=False):
        print(f"\n== verdade {t} -> previsto {pr} ({len(part)}) | os mais confiantes:")
        for _, r in part.head(args.show).iterrows():
            print(f"  [{r.confianca:.2f}] ({r.fonte}) {r.texto[:110]!r}")

    doubt = df.sort_values("margem").head(300).assign(tipo="duvida")
    out = REPORTS / f"erros_{args.model}_{d.name}.csv"
    REPORTS.mkdir(parents=True, exist_ok=True)
    cols = ["tipo", "verdade", "previsto", "confianca", "margem", "fonte", "texto"]
    pd.concat([err.assign(tipo="erro")[cols], doubt[cols]]).to_csv(out, index=False, encoding="utf-8")
    print(f"\n[ok] {out}  (abra no Excel; a parte 'duvida' é a fila ideal para rotular à mão)")
