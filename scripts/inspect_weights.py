"""Mostra os PESOS que o baseline aprendeu: quais palavras/pedaços empurram para cada rótulo.

No baseline cada feature (palavra ou n-grama de caracteres) tem 1 peso POR RÓTULO:
  peso > 0  -> aumenta a chance daquele rótulo
  peso < 0  -> diminui
  |peso| grande -> a feature influencia muito

    python scripts/inspect_weights.py                         (DISCURSO_ODIO)
    python scripts/inspect_weights.py --target OFENSIVO
    python scripts/inspect_weights.py --target racismo --top 15   (uma categoria)
"""
import argparse

import numpy as np

import _bootstrap  # noqa: F401
from detect_ofense.config import model_dir
from detect_ofense.models import load_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="latest")
    ap.add_argument("--target", default="DISCURSO_ODIO", help="um rótulo (OFENSIVO...) ou uma categoria (racismo...)")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--words-only", action="store_true", help="ignora n-gramas de caracteres")
    args = ap.parse_args()

    m = load_model(model_dir("baseline", args.version))
    if args.target in m.label_names:
        clf = m.label_clf
        row = list(clf.classes_).index(m.label_names.index(args.target))
    elif args.target in m.category_clfs and m.category_clfs[args.target] is not None:
        clf, row = m.category_clfs[args.target], 0
    else:
        raise SystemExit(f"alvo desconhecido. Rótulos: {m.label_names} | categorias: {list(m.category_clfs)}")
    names = np.concatenate([
        ["palavra: " + n for n in m.word_vec.get_feature_names_out()],
        ["chars:   " + repr(n) for n in m.char_vec.get_feature_names_out()],
    ])
    w = clf.coef_[row]
    if args.words_only:
        keep = np.array([n.startswith("palavra") for n in names])
        names, w = names[keep], w[keep]

    order = np.argsort(w)
    print(f"alvo: {args.target} | {len(w)} pesos | viés (intercepto) = {clf.intercept_[row]:+.3f}\n")
    print(f"MAIS EMPURRAM PARA {args.target.upper()}:")
    for i in order[::-1][: args.top]:
        print(f"  {w[i]:+7.3f}  {names[i]}")
    print("\nMAIS EMPURRAM PARA O LADO CONTRÁRIO:")
    for i in order[: args.top]:
        print(f"  {w[i]:+7.3f}  {names[i]}")
