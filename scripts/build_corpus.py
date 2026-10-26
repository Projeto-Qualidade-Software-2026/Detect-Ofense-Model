"""Monta o corpus de texto SEM rótulo para o pré-treino (MLM) do transformer.

Fonte: tweets em português do dataset "tweets_pt_sentiment_analysis" (ricardo-filho, Hugging Face),
~819 mil tweets de 2018. Usamos só o TEXTO (o rótulo de sentimento é ignorado).
Licença: não declarada no card do Hugging Face — use para pesquisa/estudo; confirme antes de uso comercial.

Saída: data/corpus/tweets_pt.txt (um texto por linha) + data/corpus/tweets_pt.parquet (id, texto).

Limpeza (igual à do build_moderacao): URL -> <URL>, @menção -> @user, espaços normalizados;
remove textos com menos de 10 caracteres, duplicados e QUALQUER texto que já exista no dataset
rotulado (data/moderacao_v2) — assim nada do teste vaza para o pré-treino.

Uso:
    python scripts/build_corpus.py
    python scripts/build_corpus.py --offline   # usa o parquet já baixado em data/raw
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_moderacao import chave, limpa, path  # noqa: E402

URL = ("https://huggingface.co/datasets/ricardo-filho/tweets_pt_sentiment_analysis/resolve/main/"
       "data/train-00000-of-00001-5aca64f3166cd1c3.parquet")
RAW = path("data/raw/tweets_pt_train.parquet")
OUT = path("data/corpus")
LABELED = [path("data/moderacao_v2/dataset_completo.csv"), path("data/moderacao/dataset_completo.csv")]


def carrega(offline: bool) -> pd.DataFrame:
    if not RAW.exists():
        if offline:
            sys.exit(f"[erro] {RAW} não existe e --offline foi pedido")
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download] {URL}")
        urllib.request.urlretrieve(URL, RAW)
    return pd.read_parquet(RAW)


def limpa_tweets(t: pd.DataFrame) -> pd.DataFrame:
    t = t.rename(columns={"text": "texto"})[["id", "texto"]].copy()
    n0 = len(t)
    t["texto"] = t["texto"].map(limpa)
    t = t[t["texto"].str.len() >= 10]
    k = t["texto"].map(chave)
    t = t[~k.duplicated()]
    rotulados: set[str] = set()
    for f in LABELED:
        if f.exists():
            rotulados |= set(pd.read_csv(f, dtype=str, keep_default_na=False)["texto"].map(chave))
    t = t[~t["texto"].map(chave).isin(rotulados)]
    print(f"[corpus] {n0} tweets -> {len(t)} depois de limpar/deduplicar/remover o que já está rotulado")
    return t.sort_values("id").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    t = limpa_tweets(carrega(args.offline))
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_parquet(OUT / "tweets_pt.parquet", index=False)
    # Um texto por linha (o pré-treino lê data/corpus/*.txt)
    (OUT / "tweets_pt.txt").write_text("\n".join(t["texto"].str.replace("\n", " ")), encoding="utf-8")
    print(f"[ok] {OUT / 'tweets_pt.txt'} ({len(t)} linhas)")


if __name__ == "__main__":
    main()
