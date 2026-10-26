"""Avalia modelos na régua limpa (data/avaliacao/teste_limpo_v2.csv), do mesmo jeito que a API decide.

Por que existe: o teste oficial herdou o ruído das fontes (ex.: muito "DISCURSO_ODIO" do TuPyE/OLID
que, pela regra do projeto, é só OFENSIVO ou até NAO_OFENSIVO). Um modelo que aprende a regra certa
pode PIORAR no teste oficial. A régua foi relida sem ver o rótulo original nem a previsão de modelo.

Igual à produção (25/out/2026):
- o texto passa pelo mesmo normalize() da API e do treino (antes ia cru: ~metade da régua mudava);
- além do macro-F1, aplica a política (configs/policy.yaml: só approved/blocked) + as regras de texto do Predictor
  (ameacas, regras_campus, regras_extra) e mostra quanto de cada rótulo verdadeiro é BLOQUEADO — é o que o app vê.

Uso:
    python scripts/avalia_limpo.py                         # ensemble de produção + os modelos dele
    python scripts/avalia_limpo.py --todos                 # todos os modelos em artifacts/ (a fila da noite usa)
    python scripts/avalia_limpo.py artifacts/neural/2026...  ensemble  ensemble:configs/x.yaml
    python scripts/avalia_limpo.py --policy configs/outra.yaml
    python scripts/avalia_limpo.py --cru                   # texto sem normalizar (reproduz as notas antigas)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from detect_ofense.config import ARTIFACTS, load_yaml, path
from detect_ofense.inference.ameacas import e_ameaca
from detect_ofense.inference.policy import DecisionPolicy
from detect_ofense.inference.regras_campus import categorias as regras_campus
from detect_ofense.inference.regras_extra import categorias as regras_extra
from detect_ofense.models import load_model
from detect_ofense.text import normalize

ROT = ["NAO_OFENSIVO", "OFENSIVO", "DISCURSO_ODIO", "SENSIVEL"]
PASTA = Path(__file__).resolve().parents[1] / "data" / "avaliacao"
# v2 (23/out): 1.753 textos — os 507 da v1 + 940 do teste relidos + 297 posts longos do 55chan que NUNCA
# entraram no treino (para ter >100 exemplos de DISCURSO_ODIO e de SENSIVEL). Se não existir, usa a v1.
ARQ = PASTA / "teste_limpo_v2.csv" if (PASTA / "teste_limpo_v2.csv").exists() else PASTA / "teste_limpo.csv"
CHAN = "lacafe55chan_holdout"
ENSEMBLE = "configs/ensemble_producao.yaml"


def carrega(alvo: Path | str):
    if str(alvo).startswith("ensemble"):
        from detect_ofense.models.ensemble import EnsembleModel

        cfg = str(alvo).split(":", 1)[1] if ":" in str(alvo) else ENSEMBLE
        return EnsembleModel.from_yaml(cfg), f"ensemble/{Path(cfg).stem}"
    return load_model(alvo), f"{alvo.parent.name}/{alvo.name}"


def regra(t: str) -> bool:
    """Regras de segurança que o Predictor aplica por cima do modelo (ameaça, campus, regras_extra)."""
    return bool(e_ameaca(t) or regras_campus(t) or regras_extra(t))


def bloqueia(p: np.ndarray, pol: DecisionPolicy, textos: list[str] | None = None) -> np.ndarray:
    """Mesma decisão do Predictor da API: política sobre as probabilidades + regras de texto (se textos for dado)."""
    b = np.array([pol.decide(1.0 - float(r[0]), {}, dict(zip(ROT, map(float, r))))[0] == "blocked" for r in p])
    return b | np.array([regra(t) for t in textos]) if textos is not None else b


def avalia(alvo: Path | str, s: pd.DataFrame, textos: list[str], pol: DecisionPolicy, sem_regras: bool = False) -> dict:
    m, nome = carrega(alvo)
    out = m.predict_proba(textos)
    p = np.asarray(out[0] if isinstance(out, tuple) else out)
    if p.ndim != 2 or p.shape[1] != len(ROT):
        raise ValueError("modelo não é de 4 rótulos")
    pr = p.argmax(1)
    y = s["rotulo_limpo"].map(ROT.index).to_numpy()
    orig = s["rotulo_original"].isin(ROT).to_numpy()
    yo = s["rotulo_original"].map(lambda r: ROT.index(r) if r in ROT else -1).to_numpy()
    chan = (s["fonte"] == CHAN).to_numpy()
    prob = (y > 0)
    blq = bloqueia(p, pol, None if sem_regras else textos)
    return {
        "modelo": nome,
        "macroF1_limpo": f1_score(y, pr, average="macro"),
        "acc_limpo": float((pr == y).mean()),
        "macroF1_tweets": f1_score(y[~chan], pr[~chan], average="macro", labels=range(4)),
        "macroF1_55chan": f1_score(y[chan], pr[chan], average="macro", labels=range(4)) if chan.any() else float("nan"),
        "macroF1_original": f1_score(yo[orig], pr[orig], average="macro", labels=range(4)),
        "problema_escapou": float((prob & (pr == 0)).sum() / max(1, prob.sum())),
        "limpo_marcado": float((~prob & (pr > 0)).sum() / max(1, (~prob).sum())),
        **{f"F1_{r[:4]}": f for r, f in zip(ROT, f1_score(y, pr, average=None, labels=range(4)))},
        # política: % de cada rótulo verdadeiro que vira "blocked" (limpo = bloqueado por engano)
        **{f"bloq_{r[:4]}": float(blq[y == i].mean()) if (y == i).any() else float("nan") for i, r in enumerate(ROT)},
        "_p": p,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("modelos", nargs="*", help="pastas em artifacts/, 'ensemble' ou 'ensemble:<yaml>'")
    ap.add_argument("--todos", action="store_true", help="todos os modelos de artifacts/")
    ap.add_argument("--policy", default="configs/policy.yaml")
    ap.add_argument("--cru", action="store_true", help="não normalizar o texto (como era antes de 25/out)")
    ap.add_argument("--sem-regras", action="store_true", help="bloqueio só pela política (sem as regras de texto)")
    ap.add_argument("--salvar", help="CSV com a previsão e a decisão de cada texto do PRIMEIRO modelo")
    a = ap.parse_args()

    s = pd.read_csv(ARQ, dtype=str, keep_default_na=False)
    s = s[s["rotulo_limpo"].isin(ROT)].reset_index(drop=True)
    textos = s["texto"].tolist() if a.cru else [normalize(t) for t in s["texto"]]
    pol = DecisionPolicy.from_yaml(a.policy)

    if a.todos:
        alvos = sorted(d for d in ARTIFACTS.glob("*/*") if (d / "meta.json").exists() and not d.name.startswith("_"))
    elif a.modelos:
        alvos = [m if m.startswith("ensemble") else Path(m) for m in a.modelos]
    else:  # padrão: o que vai para produção + cada modelo dele sozinho
        alvos = ["ensemble"] + [path(d) for d in load_yaml(ENSEMBLE)["modelos"]]

    linhas = []
    for d in alvos:
        try:
            linhas.append(avalia(d, s, textos, pol, a.sem_regras))
        except Exception as e:  # noqa: BLE001 (modelos antigos de 2 rótulos etc.)
            print(f"[pulado] {d}: {e}")
    if not linhas:
        print("nenhum modelo avaliado")
        return
    if a.salvar:
        p = linhas[0]["_p"]
        out = s[["texto", "rotulo_limpo", "fonte"]].copy()
        out["previsto"] = [ROT[i] for i in p.argmax(1)]
        out["status"] = np.where(bloqueia(p, pol, None if a.sem_regras else textos), "blocked", "approved")
        for i, r in enumerate(ROT):
            out[f"p_{r}"] = p[:, i].round(4)
        out.to_csv(a.salvar, index=False, encoding="utf-8")
        print(f"[ok] {a.salvar} ({linhas[0]['modelo']})")
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "_p"} for r in linhas]).sort_values("macroF1_limpo", ascending=False)
    print(f"Régua: {ARQ.name} | {len(s)} textos relidos às cegas | {s['rotulo_limpo'].value_counts().to_dict()}")
    print(f"Texto: {'CRU (sem normalize)' if a.cru else 'normalizado como na API'} | política: {a.policy} | regras de texto: {'NÃO' if a.sem_regras else 'sim'}")
    print("(macroF1_tweets = só os textos do teste; macroF1_55chan = posts longos do 55chan fora do treino;")
    print(" macroF1_original = textos do teste com o rótulo herdado das fontes;")
    print(" bloq_X = % dos textos que SÃO X e a política bloqueia — bloq_NAO_ = limpo bloqueado por engano)\n")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
