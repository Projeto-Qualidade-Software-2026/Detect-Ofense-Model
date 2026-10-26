"""Treina embeddings word2vec (autossupervisionado: só texto, sem rótulo) para a rede neural começar sabendo
que "lixo"/"lixa"/"lixao" ou "vtnc"/"vsf" são parecidos, em vez de aprender isso só com ~36 mil textos rotulados.

Texto usado: corpus de tweets (data/corpus/tweets_pt.txt, já sem nada do dataset rotulado) + treino do dataset.
Validação, teste e régua limpa NÃO entram (para não vazar a prova).

Uso:
    python scripts/treina_embeddings.py                                   # padrão: v6, 200 dimensões
    python scripts/treina_embeddings.py --data configs/data_moderacao_v6.yaml --dim 200 --out artifacts/embeddings/w2v_v6_200.txt
Depois, no config do neural:  params.embeddings: artifacts/embeddings/w2v_v6_200.txt  (embed_dim igual a --dim)
"""
from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
from gensim.models import Word2Vec

from detect_ofense.config import path
from detect_ofense.data import load_split
from detect_ofense.text import normalize, word_tokenize


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/data_moderacao_v6.yaml")
    ap.add_argument("--corpus", nargs="*", default=["data/corpus/tweets_pt.txt"])
    ap.add_argument("--dim", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--out", help="padrão: artifacts/embeddings/w2v_<versão do data config>_<dim>.txt")
    a = ap.parse_args()
    from detect_ofense.config import load_yaml
    dcfg = load_yaml(a.data)
    if not a.out:
        tag = path(a.data).stem.replace("data_moderacao_", "")
        a.out = f"artifacts/embeddings/w2v_{tag}_{a.dim}.txt"
    # textos das fontes que saíram do treino por causa do rótulo cru: o TEXTO continua útil para o word2vec
    crus = path(dcfg.get("dir", "")) / "crus_sem_rotulo.txt"
    if crus.exists() and str(crus) not in map(str, map(path, a.corpus)):
        a.corpus = list(a.corpus) + [str(crus)]

    frases = [word_tokenize(t) for t in load_split("train", a.data).texts]
    print(f"[embeddings] treino rotulado: {len(frases)} textos")
    for c in a.corpus:
        with open(path(c), encoding="utf-8") as fh:
            n0 = len(frases)
            frases += [word_tokenize(normalize(ln)) for ln in fh if ln.strip()]
        print(f"[embeddings] {c}: {len(frases) - n0} textos")

    t0 = time.time()
    # skip-gram (sg=1) é melhor que CBOW para palavras raras — gíria e xingamento costumam ser raros
    m = Word2Vec(frases, vector_size=a.dim, window=5, min_count=a.min_count, sg=1, negative=10,
                 epochs=a.epochs, workers=8, seed=42)
    print(f"[embeddings] {len(m.wv)} palavras, {a.dim} dimensões, {time.time() - t0:.0f}s")
    for w in ("lixo", "viado", "buceta", "nordestino", "vtnc"):
        if w in m.wv:
            print(f"  {w}: " + ", ".join(x for x, _ in m.wv.most_similar(w, topn=6)))

    out = path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    m.wv.save_word2vec_format(str(out))  # texto puro: a rede lê sem precisar do gensim
    print(f"[ok] {out}")


if __name__ == "__main__":
    main()
