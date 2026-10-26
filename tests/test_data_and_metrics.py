import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from detect_ofense.data import load_split
from detect_ofense.metrics import macro_f1
from detect_ofense.models.base import compute_class_weights
from detect_ofense.training.evaluate import evaluate, problem_score


def _write_moderacao(tmp_path):
    d = tmp_path / "mod"
    d.mkdir()
    pd.DataFrame({
        "texto": ["Bom dia @fulano", "seu lixo", "odeio esse povo", "o velório é amanhã", "pqp que frio"],
        "rotulo": ["NAO_OFENSIVO", "OFENSIVO", "DISCURSO_ODIO", "SENSIVEL", "OFENSIVO"],
        "categoria": ["", "insulto", "xenofobia;racismo_indigenas", "morte", ""],
        "fonte": ["manual", "olidbr", "toxsyn", "manual", "offcombr3"],
        "sintetico": ["0", "0", "1", "0", "0"],
    }).to_csv(d / "train.csv", index=False)
    cfg = tmp_path / "data.yaml"
    cfg.write_text(
        f"format: moderacao\ndir: {d.as_posix()}\n"
        "labels: [NAO_OFENSIVO, OFENSIVO, DISCURSO_ODIO, SENSIVEL]\n"
        "categories: [insulto, racismo, xenofobia]\ncategory_aliases: {racismo_indigenas: racismo}\n",
        encoding="utf-8",
    )
    return str(cfg)


def test_load_moderacao(tmp_path):
    data = load_split("train", _write_moderacao(tmp_path))
    assert data.labels.tolist() == [0, 1, 2, 3, 1]
    assert data.offensive.tolist() == [0, 1, 1, 1, 1]
    assert data.texts[0] == "bom dia @user"            # normalizado igual à API
    assert data.synthetic.tolist() == [False, False, True, False, False]
    # limpo: categorias conhecidas e = 0 | com categoria: conhecidas | ofensivo sem categoria: NaN
    assert data.categories[0].tolist() == [0, 0, 0]
    assert data.categories[2].tolist() == [0, 1, 1]  # alias racismo_indigenas -> racismo
    assert np.isnan(data.categories[4]).all()


def test_class_weights_capped():
    y = np.array([0] * 1000 + [1] * 100 + [3] * 2)
    w = compute_class_weights(y, 4, "balanced", cap=10)
    assert w[0] == 1 and w[3] <= w[0] * 10 + 1e-9 and w[1] > 1
    assert np.allclose(compute_class_weights(y, 4, "none"), 1)


def test_macro_f1_ignores_tiny_classes():
    y = np.array([0] * 30 + [1] * 30 + [3] * 2)
    pred = np.array([0] * 30 + [1] * 30 + [1] * 2)  # erra os 2 SENSIVEL
    # SENSIVEL (2 exemplos, F1 = 0) fica de fora da média: só NAO e OFENSIVO contam
    assert macro_f1(y, pred, 4) == f1_score(y, pred, labels=[0, 1], average="macro")
    assert macro_f1(y, pred, 4) > 0.95


def test_evaluate_multiclass(tmp_path):
    data = load_split("train", _write_moderacao(tmp_path))
    p = np.eye(4)[data.labels] * 0.9 + 0.025
    rep = evaluate(data, p, np.zeros((5, 3)))
    assert rep["labels"]["accuracy"] == 1.0
    assert rep["labels"]["confusion"]["OFENSIVO"]["OFENSIVO"] == 2
    assert "labels_sem_sinteticos" in rep and rep["labels_sem_sinteticos"]["rows"] == 4
    assert np.allclose(problem_score(p), 1 - p[:, 0])
