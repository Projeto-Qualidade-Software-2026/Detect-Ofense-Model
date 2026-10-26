"""Unifica HateBR + ToLD-Br em um esquema único e separa treino/validação/teste.

Esquema de saída (data/processed/{train,val,test}.csv):
    text        texto já normalizado (entrada dos modelos)
    text_raw    texto original
    source      hatebr | toldbr
    offensive   0/1
    cat_<nome>  0/1 por categoria — vazio (NaN) quando o dataset não tem essa informação
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import load_yaml, path
from ..text import normalize
from .dataset import CATEGORY_PREFIX


def _load_hatebr(file, categories: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path(file))
    out = pd.DataFrame(
        {
            "text_raw": df["comentario"].astype(str),
            "source": "hatebr",
            "offensive": df["label_final"].astype(int),
        }
    )
    for c in categories:  # HateBR não tem categorias: fica NaN (o treino ignora)
        out[CATEGORY_PREFIX + c] = np.nan
    return out


def _load_toldbr(file, categories: list[str], off_votes: int, cat_votes: int, off_cats: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path(file))
    votes = df[categories].fillna(0)
    out = pd.DataFrame(
        {
            "text_raw": df["text"].astype(str),
            "source": "toldbr",
            # só as categorias em off_cats definem "ofensivo"; as demais viram só informação
            "offensive": (votes[off_cats] >= off_votes).any(axis=1).astype(int),
        }
    )
    for c in categories:
        out[CATEGORY_PREFIX + c] = (votes[c] >= cat_votes).astype(float)
    return out


def build_dataset(config: str = "configs/data.yaml") -> dict:
    cfg = load_yaml(config)
    cats = cfg["categories"]
    lab = cfg["labels"]

    frames = [
        _load_hatebr(cfg["sources"]["hatebr"]["file"], cats),
        _load_toldbr(
            cfg["sources"]["toldbr"]["file"], cats, lab["offensive_min_votes"], lab["category_min_votes"],
            lab.get("offensive_categories") or cats,
        ),
    ]
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text_raw"].map(normalize)
    df = df[df["text"].str.len() > 0]

    # Duplicatas: mesmo texto normalizado. Se os rótulos divergem, o exemplo é ambíguo -> descarta.
    before = len(df)
    conflict = df.groupby("text")["offensive"].transform("nunique") > 1
    df = df[~conflict].drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    removed = before - len(df)

    # Estratifica por fonte + rótulo para cada split ter a mesma proporção de tudo.
    strat = df["source"] + "_" + df["offensive"].astype(str)
    sp = cfg["split"]
    train, rest = train_test_split(
        df, test_size=sp["val_size"] + sp["test_size"], stratify=strat, random_state=sp["seed"]
    )
    rel_test = sp["test_size"] / (sp["val_size"] + sp["test_size"])
    val, test = train_test_split(
        rest,
        test_size=rel_test,
        stratify=rest["source"] + "_" + rest["offensive"].astype(str),
        random_state=sp["seed"],
    )

    out_dir = path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["text", "text_raw", "source", "offensive"] + [CATEGORY_PREFIX + c for c in cats]
    stats = {"removed_duplicates_or_conflicts": int(removed), "categories": cats, "splits": {}}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part[cols].to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
        stats["splits"][name] = {
            "rows": int(len(part)),
            "offensive_rate": round(float(part["offensive"].mean()), 3),
            "by_source": part["source"].value_counts().to_dict(),
            "category_positives": {
                c: int(part[CATEGORY_PREFIX + c].sum()) for c in cats
            },
        }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats
