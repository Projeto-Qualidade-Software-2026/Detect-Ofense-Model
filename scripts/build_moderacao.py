"""Monta o dataset unificado de moderação PT-BR (4 rótulos).

    python scripts/build_moderacao.py            # baixa o que faltar e monta tudo
    python scripts/build_moderacao.py --offline  # usa só o que já está em data/raw/moderacao

Rótulos: NAO_OFENSIVO | OFENSIVO | DISCURSO_ODIO | SENSIVEL
Saída (data/moderacao/): dataset_completo.csv, train.csv, val.csv, test.csv, RELATORIO.md
Colunas: texto, rotulo, categoria, fonte, sintetico

HateBR e ToLD-Br NÃO são baixados aqui (já existem no projeto). Atenção: o TuPyE
já contém os textos deles relabelados — ver RELATORIO.md.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import _bootstrap  # noqa: F401
from detect_ofense.config import path

RAW = path("data/raw/moderacao")
OUT = path("data/moderacao")
MANUAL = path("data/manual/frases_rotuladas.tsv")
SEED = 42
ROTULOS = ["NAO_OFENSIVO", "OFENSIVO", "DISCURSO_ODIO", "SENSIVEL"]
GRAVIDADE = {"NAO_OFENSIVO": 0, "SENSIVEL": 1, "OFENSIVO": 2, "DISCURSO_ODIO": 3}
MAX_SINTETICO = 0.40       # ToxSyn no máximo 40% do total final
OVERSAMPLE_MANUAL = 3      # frases manuais repetidas 3x só no treino
# TuPyE marca ódio "político" (ex.: contra partido). Político não é grupo protegido no
# nosso esquema, então ódio SÓ político vira OFENSIVO. Mude para True se discordar.
POLITICO_COMO_ODIO = False

HF = "https://huggingface.co/datasets"
FONTES = {
    "olid_train.parquet": f"{HF}/dougtrajano/olid-br/resolve/main/data/train-00000-of-00001-0d8933b80051ca0e.parquet",
    "olid_test.parquet": f"{HF}/dougtrajano/olid-br/resolve/main/data/test-00000-of-00001-914dbee7561d2266.parquet",
    "tupye_train.csv": f"{HF}/Silly-Machine/TuPyE-Dataset/resolve/main/multilabel/multilabel_train.csv",
    "tupye_test.csv": f"{HF}/Silly-Machine/TuPyE-Dataset/resolve/main/multilabel/multilabel_test.csv",
    "fortuna.csv": "https://raw.githubusercontent.com/paulafortuna/Portuguese-Hate-Speech-Dataset/master/"
                   "2019-05-28_portuguese_hate_speech_binary_classification.csv",
    "offcombr3.arff": "https://raw.githubusercontent.com/rogersdepelle/OffComBR/master/OffComBR3.arff",
    "toxsyn_train.parquet": f"{HF}/AKCIT/ToxSyn-PT/resolve/main/data/train-00000-of-00001.parquet",
    "toxsyn_test.parquet": f"{HF}/AKCIT/ToxSyn-PT/resolve/main/data/test-00000-of-00001.parquet",
}
LICENCAS = {
    "olidbr": "OLID-BR (Trajano et al., 2023) — CC BY 4.0",
    "tupye": "TuPyE (Oliveira et al., 2023) — CC BY 4.0",
    "fortuna2019": "Fortuna et al., 2019 (ALW3/ACL) — licença não declarada no repositório; uso acadêmico com citação",
    "offcombr3": "OffComBR-3 (Pelle & Moreira, 2017) — licença não declarada (HF: unknown); uso acadêmico com citação",
    "toxsyn": "ToxSyn-PT (AKCIT) — licença não declarada no card do HF; confirmar antes de uso comercial",
    "manual": "Frases rotuladas manualmente pelo autor do projeto",
}

# ----------------------------------------------------------------------------- limpeza
_URL = re.compile(r"\bhttps?\S*|www\.\S+", re.IGNORECASE)   # inclui URLs truncadas ("http…", "https:/")
_MENTION = re.compile(r"@\w+")
# OLID-BR já vem anonimizado com marcadores em MAIÚSCULAS ("USER USER que só fala USER").
# 85% do OLID-BR é ofensivo/ódio: sem padronizar, o modelo aprende o atalho "USER = ofensivo".
_OLID_USER = re.compile(r"\bUSER\b")
_OLID_HASHTAG = re.compile(r"\bHASHTAG\b")
_OLID_URL = re.compile(r"(?<!<)\bURL\b(?!>)")
_SPACES = re.compile(r"\s+")
_MOJIBAKE = re.compile(r"[茫莽茅铆贸锚谩煤脙]")


def corrige_mojibake(s: str) -> tuple[str, bool]:
    """Parte do TuPyE veio com UTF-8 lido como GBK ('n茫o' em vez de 'não')."""
    if not _MOJIBAKE.search(s):
        return s, False
    try:
        return s.encode("gbk").decode("utf-8"), True
    except (UnicodeEncodeError, UnicodeDecodeError):
        # emojis quebrados ("鈥�") impedem a conversão limpa: descarta só os bytes perdidos
        t = s.encode("gbk", errors="ignore").decode("utf-8", errors="ignore")
        return (t, True) if t and not _MOJIBAKE.search(t) else (s, False)


def limpa(s) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s)
    s = _URL.sub("<URL>", s)
    s = _MENTION.sub("@user", s)
    s = _OLID_USER.sub("@user", s)
    s = _OLID_HASHTAG.sub("#hashtag", s)
    s = _OLID_URL.sub("<URL>", s)
    return _SPACES.sub(" ", s).strip()


def chave(s: str) -> str:
    return _SPACES.sub(" ", s.lower()).strip()


# ----------------------------------------------------------------------------- download
def baixa(offline: bool, falhas: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for nome, url in FONTES.items():
        dest = RAW / nome
        if dest.exists() or offline:
            continue
        try:
            print(f"[..] {nome}")
            req = urllib.request.Request(url, headers={"User-Agent": "detect-ofense/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
        except Exception as e:  # noqa: BLE001
            falhas[nome] = str(e)
            print(f"[falhou] {nome}: {e}")


def _existe(*nomes: str) -> bool:
    return all((RAW / n).exists() for n in nomes)


# ----------------------------------------------------------------------------- mapeamentos
def olidbr() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(RAW / "olid_train.parquet"), pd.read_parquet(RAW / "olid_test.parquet")])
    odio = {"racism": "racismo", "lgbtqphobia": "lgbtfobia", "xenophobia": "xenofobia",
            "religious_intolerance": "intolerancia_religiosa", "sexism": "misoginia"}
    outros = {"health": "saude", "physical_aspects": "aparencia", "ideology": "ideologia",
              "other_lifestyle": "estilo_de_vida", "insult": "insulto", "profanity_obscene": "obsceno"}
    rows = []
    for _, r in d.iterrows():
        if r.is_offensive != "OFF":
            rows.append((r.text, "NAO_OFENSIVO", ""))
            continue
        g = [v for k, v in odio.items() if bool(r[k])]
        if g:
            rows.append((r.text, "DISCURSO_ODIO", ";".join(g)))
        else:
            rows.append((r.text, "OFENSIVO", ";".join(v for k, v in outros.items() if bool(r[k]))))
    return pd.DataFrame(rows, columns=["texto", "rotulo", "categoria"]).assign(fonte="olidbr", sintetico=0)


def tupye(stats: dict) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(RAW / "tupye_train.csv"), pd.read_csv(RAW / "tupye_test.csv")], ignore_index=True)
    cats = {"racism": "racismo", "lgbtphobia": "lgbtfobia", "xenophobia": "xenofobia", "misogyny": "misoginia",
            "religious_intolerance": "intolerancia_religiosa", "capacitism": "capacitismo", "ageism": "etarismo",
            "body_shame": "gordofobia", "aporophobia": "aporofobia", "political": "politico", "other": "outro"}
    rows, moj = [], 0
    for _, r in d.iterrows():
        t, fixed = corrige_mojibake(str(r.text))
        moj += fixed
        if r.hate == 1:
            g = [v for k, v in cats.items() if r[k] == 1]
            if g == ["politico"] and not POLITICO_COMO_ODIO:
                rows.append((t, "OFENSIVO", "politico", r.researcher))
            else:
                rows.append((t, "DISCURSO_ODIO", ";".join(g), r.researcher))
        elif r.aggressive == 1:
            rows.append((t, "OFENSIVO", "", r.researcher))
        else:
            rows.append((t, "NAO_OFENSIVO", "", r.researcher))
    stats["tupye_mojibake_corrigido"] = moj
    out = pd.DataFrame(rows, columns=["texto", "rotulo", "categoria", "_origem"])
    stats["tupye_por_origem"] = out["_origem"].value_counts().to_dict()
    return out.assign(fonte="tupye", sintetico=0)


def fortuna() -> pd.DataFrame:
    d = pd.read_csv(RAW / "fortuna.csv")
    return pd.DataFrame({
        "texto": d["text"],
        "rotulo": np.where(d["hatespeech_comb"] == 1, "DISCURSO_ODIO", "NAO_OFENSIVO"),
        "categoria": "",
    }).assign(fonte="fortuna2019", sintetico=0)


def offcombr() -> pd.DataFrame:
    rows, dados = [], False
    for line in (RAW / "offcombr3.arff").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip().lower() == "@data":
            dados = True
            continue
        if not dados or not line.strip():
            continue
        label, _, text = line.partition(",")
        text = text.strip().strip("'")
        rows.append((text, "OFENSIVO" if label.strip() == "yes" else "NAO_OFENSIVO", ""))
    return pd.DataFrame(rows, columns=["texto", "rotulo", "categoria"]).assign(fonte="offcombr3", sintetico=0)


def toxsyn() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(RAW / "toxsyn_train.parquet"), pd.read_parquet(RAW / "toxsyn_test.parquet")])
    grupo = {"negros": "racismo", "povos indígenas": "racismo_indigenas", "muçulmanos": "intolerancia_religiosa",
             "judeus": "intolerancia_religiosa", "mulheres": "misoginia", "pessoas com deficiência": "capacitismo",
             "lgbtqia+": "lgbtfobia", "idosos": "etarismo", "imigrante": "xenofobia"}
    g = d["group"].str.lower().map(grupo).fillna("")
    return pd.DataFrame({
        "texto": d["text"],
        "rotulo": np.where(d["is_toxic"] == 1, "DISCURSO_ODIO", "NAO_OFENSIVO"),
        "categoria": np.where(d["is_toxic"] == 1, g, ""),
        "_grupo": d["group"].str.lower(),
    }).assign(fonte="toxsyn", sintetico=1)


def manual() -> pd.DataFrame:
    d = pd.read_csv(MANUAL, sep="\t", dtype=str).fillna("")
    assert set(d["rotulo"]) <= set(ROTULOS), set(d["rotulo"]) - set(ROTULOS)
    return d[["texto", "rotulo", "categoria"]].assign(fonte="manual", sintetico=0)


# ----------------------------------------------------------------------------- montagem
def dedup(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Mesmo texto normalizado = um exemplo. Rótulos conflitantes -> o mais grave.
    Exceção: frase manual sempre vence (é o gabarito dos casos ambíguos)."""
    df = df.copy()
    df["_k"] = df["texto"].map(chave)
    df["_g"] = df["rotulo"].map(GRAVIDADE)
    df["_manual"] = (df["fonte"] == "manual").astype(int)
    prio = {"manual": 0, "fortuna2019": 1, "olidbr": 2, "offcombr3": 3, "tupye": 4, "toxsyn": 5}
    df["_p"] = df["fonte"].map(prio)

    grp = df.groupby("_k")
    n_rot = grp["rotulo"].transform("nunique")
    tem_manual = grp["_manual"].transform("max") == 1
    conflitos = df[n_rot > 1].drop_duplicates("_k")
    stats["conflitos_total"] = int(len(conflitos))
    stats["conflitos_resolvidos_pelo_manual"] = int(conflitos["_k"].isin(df.loc[tem_manual, "_k"]).sum())
    pares = Counter()
    for _, sub in df[n_rot > 1].groupby("_k"):
        pares[" x ".join(sorted(sub["rotulo"].unique(), key=GRAVIDADE.get))] += 1
    stats["conflitos_por_par"] = dict(pares.most_common())

    df = df.sort_values(["_k", "_manual", "_g", "_p"], ascending=[True, False, False, True])
    antes = len(df)
    df = df.drop_duplicates("_k", keep="first")
    stats["duplicatas_removidas"] = int(antes - len(df))
    return df.drop(columns=["_k", "_g", "_manual", "_p"])


def limita_sintetico(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    real, sint = df[df["sintetico"] == 0], df[df["sintetico"] == 1]
    maximo = int(MAX_SINTETICO / (1 - MAX_SINTETICO) * len(real))
    stats["toxsyn_disponivel"] = int(len(sint))
    if len(sint) > maximo:
        # amostra estratificada por grupo + rótulo, mantém a proporção original
        estrato = sint["_grupo"].fillna("") + "|" + sint["rotulo"]
        sint, _ = train_test_split(sint, train_size=maximo, stratify=estrato, random_state=SEED)
    stats["toxsyn_usado"] = int(len(sint))
    return pd.concat([real, sint], ignore_index=True)


def divide(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # estratifica por rótulo + fonte: garante todas as fontes reais em val/test
    estrato = df["rotulo"] + "|" + df["fonte"]
    raros = estrato.map(estrato.value_counts()) < 10
    estrato[raros] = df.loc[raros, "rotulo"] + "|raro"
    train, resto = train_test_split(df, test_size=0.2, stratify=estrato, random_state=SEED)
    e2 = estrato.loc[resto.index]
    raros2 = e2.map(e2.value_counts()) < 2
    e2[raros2] = resto.loc[raros2, "rotulo"]
    val, test = train_test_split(resto, test_size=0.5, stratify=e2, random_state=SEED)
    return train, val, test


REVISAO = path("data/revisao")
OPCOES_REVISAO = set(ROTULOS) | {"DESCARTAR", "NAO_SEI"}


def le_revisoes(stats: dict) -> dict[str, str]:
    """Lê as planilhas data/revisao/*.xlsx (aba "Revisão": Frase + Classificação).

    Retorna {texto normalizado: decisão}. Vazio e NAO_SEI são ignorados. Se a mesma frase
    aparecer em duas planilhas, vale a do arquivo mais recente (ordem alfabética: _01, _02...).
    """
    dec: dict[str, str] = {}
    arquivos = sorted(REVISAO.glob("*.xlsx")) if REVISAO.exists() else []
    stats["revisao_arquivos"] = [a.name for a in arquivos]
    for arq in arquivos:
        if arq.name.startswith("~$"):  # arquivo temporário do Excel aberto
            continue
        r = pd.read_excel(arq, sheet_name="Revisão", dtype=str).fillna("")
        for frase, cl in zip(r["Frase"], r["Classificação"]):
            cl = cl.strip().upper()
            if cl in ("", "NAO_SEI"):
                continue
            if cl not in OPCOES_REVISAO:
                print(f"[aviso] {arq.name}: classificação desconhecida {cl!r} ignorada")
                continue
            dec[chave(limpa(frase))] = cl
    return dec


def le_correcoes(pasta) -> dict[str, str]:
    """Lê <pasta>/*.csv (texto, rotulo_novo): correções de RUÍDO aplicadas só em treino/validação."""
    dec: dict[str, str] = {}
    for arq in sorted(path(pasta).glob("*.csv")):
        r = pd.read_csv(arq, dtype=str, keep_default_na=False)
        for t, cl in zip(r["texto"], r["rotulo_novo"]):
            cl = cl.strip().upper()
            if cl and cl != "NAO_SEI" and cl in OPCOES_REVISAO:
                dec[chave(limpa(t))] = cl
    return dec


def aplica_revisao(train, val, test, df, stats, dec=None, nome="revisao"):
    """Aplica as suas correções DEPOIS da divisão: o split não muda e o teste fica intacto,
    então dá para comparar o modelo antes/depois da revisão no mesmo teste."""
    if dec is None:
        dec = le_revisoes(stats)
    st = {"decisoes": len(dec), "mudou_rotulo": 0, "confirmou": 0, "descartadas": 0,
          "no_teste_ignoradas": 0, "nao_encontradas": 0, "mudancas": {}}
    if not dec:
        stats[nome] = st
        return train, val, df
    achadas = set()
    test_keys = set(test["texto"].map(chave))
    st["no_teste_ignoradas"] = len(test_keys & set(dec))

    def aplica(part: pd.DataFrame, conta: bool) -> pd.DataFrame:
        k = part["texto"].map(chave)
        d = k.map(dec)
        hit = d.notna() & ~k.isin(test_keys)
        if conta:
            achadas.update(k[hit])
        drop = hit & (d == "DESCARTAR")
        muda = hit & ~drop & (d != part["rotulo"])
        if conta:
            st["descartadas"] += int(drop.sum())
            st["mudou_rotulo"] += int(muda.sum())
            st["confirmou"] += int((hit & ~drop & ~muda).sum())
            for (de, para), n in Counter(zip(part.loc[muda, "rotulo"], d[muda])).items():
                st["mudancas"][f"{de} -> {para}"] = st["mudancas"].get(f"{de} -> {para}", 0) + n
        part = part.copy()
        part.loc[muda, "rotulo"] = d[muda]
        part.loc[muda, "categoria"] = ""  # categoria antiga não vale mais para o rótulo novo
        return part[~drop]

    train, val = aplica(train, True), aplica(val, True)
    df = aplica(df, False)
    st["nao_encontradas"] = len(set(dec) - achadas - test_keys)
    stats[nome] = st
    print(f"[{nome}] {st['decisoes']} decisões | mudou {st['mudou_rotulo']} | confirmou {st['confirmou']} | "
          f"descartou {st['descartadas']} | não encontradas {st['nao_encontradas']}")
    return train, val, df


def le_reclassificacao(pasta) -> dict[str, str]:
    """Lê data/reclassificacao/*.csv (texto, rotulo_novo): correções de DEFINIÇÃO, aplicadas no
    dataset inteiro — inclusive no teste, para a régua medir pela mesma regra que o modelo aprende."""
    dec: dict[str, str] = {}
    for arq in sorted(path(pasta).glob("*.csv")):
        r = pd.read_csv(arq, dtype=str, keep_default_na=False)
        for t, cl in zip(r["texto"], r["rotulo_novo"]):
            cl = cl.strip().upper()
            if cl and cl != "NAO_SEI" and cl in OPCOES_REVISAO:
                dec[chave(limpa(t))] = cl
    return dec


def aplica_reclassificacao(parts: dict, df: pd.DataFrame, pasta, stats: dict):
    """Mesma lógica da revisão, mas em TODOS os splits. Split não muda (mesmos textos em cada um),
    só o rótulo — dá para comparar o modelo v1 e v2 nos mesmos textos de teste."""
    dec = le_reclassificacao(pasta)
    st = {"pasta": str(pasta), "decisoes": len(dec), "por_split": {}, "mudancas": {}}

    def aplica(part: pd.DataFrame, nome: str | None) -> pd.DataFrame:
        d = part["texto"].map(chave).map(dec)
        hit = d.notna()
        drop = hit & (d == "DESCARTAR")
        muda = hit & ~drop & (d != part["rotulo"])
        if nome:
            st["por_split"][nome] = {"mudou": int(muda.sum()), "descartou": int(drop.sum())}
            for (de, para), n in Counter(zip(part.loc[muda, "rotulo"], d[muda])).items():
                st["mudancas"][f"{de} -> {para}"] = st["mudancas"].get(f"{de} -> {para}", 0) + n
        part = part.copy()
        part.loc[muda, "rotulo"] = d[muda]
        part.loc[muda, "categoria"] = ""
        return part[~drop]

    parts = {k: aplica(v, k) for k, v in parts.items()}
    df = aplica(df, None)
    stats["reclassificacao"] = st
    print(f"[reclassificação] {st['decisoes']} decisões | " +
          " | ".join(f"{k}: mudou {v['mudou']}, descartou {v['descartou']}" for k, v in st["por_split"].items()))
    return parts, df


def adiciona_extra(train, test, df, pasta, stats):
    """Textos extras (pseudo-rotulados, sintéticos): entram só no treino, nunca em val/teste,
    para a régua continuar sendo dado real rotulado por gente. Remove o que já existe no dataset."""
    existentes = set(df["texto"].map(chave)) | set(test["texto"].map(chave))
    st = {"pasta": str(pasta), "arquivos": {}, "por_rotulo": {}, "por_fonte": {}}
    novos = []
    pastas = [pasta] if isinstance(pasta, str) else list(pasta)
    for arq in [a for p in pastas for a in sorted(path(p).glob("*.csv"))]:
        e = pd.read_csv(arq, dtype=str, keep_default_na=False)
        e["texto"] = e["texto"].map(limpa)
        e = e[(e["texto"].str.len() >= 3) & e["rotulo"].isin(ROTULOS)]
        k = e["texto"].map(chave)
        e = e[~k.isin(existentes) & ~k.duplicated()]
        existentes |= set(e["texto"].map(chave))
        e["sintetico"] = pd.to_numeric(e.get("sintetico", 0), errors="coerce").fillna(0).astype(int)
        st["arquivos"][arq.name] = len(e)
        novos.append(e[["texto", "rotulo", "categoria", "fonte", "sintetico"]])
    if novos:
        extra = pd.concat(novos, ignore_index=True)
        st["por_rotulo"] = {k: int(v) for k, v in extra["rotulo"].value_counts().items()}
        st["por_fonte"] = {k: int(v) for k, v in extra["fonte"].value_counts().items()}
        train = pd.concat([train, extra], ignore_index=True)
        df = pd.concat([df, extra], ignore_index=True)
    stats["extra"] = st
    print(f"[extra] {sum(st['arquivos'].values())} textos só no treino: {st['por_rotulo']}")
    return train, df


def usa_val_limpo(train, val, df, arq, stats, n_toxsyn=400):
    """Troca a validação pela amostra relida à mão (data/avaliacao/val_limpo.csv).
    O early stopping e a escolha da melhor época passam a seguir a regra do projeto, não o ruído das fontes.
    - val = textos relidos (rótulo novo; DESCARTAR sai) + uma amostra do ToxSyn (para não perder esse domínio)
    - o resto da validação antiga (rótulo das fontes, sem releitura) vai para o TREINO, então nada se perde."""
    r = pd.read_csv(arq, dtype=str, keep_default_na=False)
    dec = {chave(limpa(t)): l for t, l in zip(r["texto"], r["rotulo_limpo"])}
    k = val["texto"].map(chave)
    relido = k.isin(dec)
    novo = val[relido].copy()
    novo["rotulo"] = k[relido].map(dec)
    novo.loc[novo["rotulo"] != val.loc[relido, "rotulo"], "categoria"] = ""
    novo = novo[novo["rotulo"].isin(ROTULOS)]
    tox = val[~relido & (val["fonte"] == "toxsyn")]
    tox_val = tox.sample(n=min(n_toxsyn, len(tox)), random_state=SEED)
    vai_treino = val[~relido & ~val.index.isin(tox_val.index)]
    st = {"arquivo": str(arq), "relidos": int(relido.sum()), "val_final": len(novo) + len(tox_val),
          "toxsyn_na_val": len(tox_val), "movidos_para_treino": len(vai_treino),
          "rotulos_val": {k2: int(v) for k2, v in pd.concat([novo, tox_val])["rotulo"].value_counts().items()}}
    stats["val_limpo"] = st
    print(f"[val_limpo] val = {len(novo)} relidos + {len(tox_val)} toxsyn | {len(vai_treino)} textos movidos para o treino")
    return pd.concat([train, vai_treino], ignore_index=True), pd.concat([novo, tox_val], ignore_index=True), df


REVISADO_COM_REGRA = {"tweets_garimpo"}
FONTES_ORIGINAIS = {"olidbr", "tupye", "fortuna2019", "offcombr3"}


def so_revisados(train, args, stats, max_contra=None):
    """Treino só com textos que seguem a regra do Pedro (25/out): fica o que foi relido à mão
    (revisão, reclassificação, correções), os extras (OfensaBR/55chan/garimpo/sintéticos), os exemplos manuais e o
    ToxSyn (já limitado). SAI o resto das fontes originais (TuPyE, OLID, Fortuna, OffComBR) com o rótulo cru da fonte.
    max_contra: limita os NAO do garimpo (contraexemplos com termo de grupo) para não deixar o modelo cego para ódio."""
    chaves = set(le_revisoes({}))
    if args.reclassificacao:
        chaves |= set(le_reclassificacao(args.reclassificacao))
    if args.correcoes:
        chaves |= set(le_correcoes(args.correcoes))
    k = train["texto"].map(chave)
    cru = train["fonte"].isin(FONTES_ORIGINAIS) & ~k.isin(chaves)
    # --manter-cru NAO_OFENSIVO,SENSIVEL: o rótulo cru dessas classes bate com a regra do Pedro em ~90% (régua limpa:
    # NAO da fonte -> 88% NAO; SENSIVEL -> 93%), então elas FICAM com rótulo; só o resto (OFENSIVO cru: só 70% certo,
    # 24% era palavrão sem alvo = NAO) sai do treino e vai para o professor rotular pela regra.
    manter = [r.strip() for r in (getattr(args, "manter_cru", None) or "").split(",") if r.strip()]
    if manter:
        cru = cru & ~train["rotulo"].isin(manter)
    st = {"manteve_rotulo_cru": manter, "saiu_rotulo_cru": {f: int(v) for f, v in train.loc[cru, "fonte"].value_counts().items()},
          "saiu_por_rotulo": {r: int(v) for r, v in train.loc[cru, "rotulo"].value_counts().items()}}
    # o TEXTO das fontes continua útil (jeito de escrever de tweet): salva sem rótulo para o word2vec e para o
    # professor rotular pela regra do Pedro (configs/v7/professor.yaml -> textos_extra)
    OUT.mkdir(parents=True, exist_ok=True)
    crus_txt = OUT / "crus_sem_rotulo.txt"
    with open(crus_txt, "w", encoding="utf-8") as fh:
        for t in train.loc[cru, "texto"]:
            fh.write(t.replace("\n", " ").strip() + "\n")
    st["crus_sem_rotulo"] = str(crus_txt)
    train = train[~cru]
    if max_contra:
        contra = train[(train["fonte"] == "tweets_garimpo") & (train["rotulo"] == "NAO_OFENSIVO")]
        if len(contra) > max_contra:
            sai = contra.drop(contra.sample(n=max_contra, random_state=SEED).index).index
            train = train.drop(sai)
            st["contraexemplos_garimpo"] = {"antes": len(contra), "depois": max_contra}
    st["treino_final"] = {r: int(v) for r, v in train["rotulo"].value_counts().items()}
    stats["so_revisados"] = st
    print(f"[so_revisados] saíram {int(cru.sum())} textos com rótulo cru das fontes {st['saiu_rotulo_cru']} | "
          f"contraexemplos {st.get('contraexemplos_garimpo')} | treino agora {st['treino_final']}")
    return train


def aplica_regra_sensivel(train, val, stats):
    """Regra do Pedro (23/out): genitália / ato sexual citado = SENSIVEL (ver scripts/regra_sensivel.py).
    Vale para treino (inclusive extras) e validação. O teste oficial não muda; a régua limpa já foi atualizada."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("regra_sensivel", Path(__file__).with_name("regra_sensivel.py"))
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    st = {}
    for nome, part in (("train", train), ("val", val)):
        novo = rs.aplica(part["rotulo"].tolist(), part["texto"].tolist())
        # já revisados à mão COM a regra: termo usado só como intensificador ("buceta de eleição") ficou NAO de propósito
        muda = (pd.Series(novo, index=part.index) != part["rotulo"]) & ~part["fonte"].isin(REVISADO_COM_REGRA)
        novo = [n if m else r for n, r, m in zip(novo, part["rotulo"], muda)]
        st[nome] = {k: int(v) for k, v in part.loc[muda, "rotulo"].value_counts().items()}
        part.loc[muda, "categoria"] = ""
        part["rotulo"] = novo
    stats["regra_sensivel"] = st
    print(f"[regra_sensivel] viraram SENSIVEL: treino {st['train']} | val {st['val']}")
    return train, val


def limita_toxsyn(train, maximo, stats):
    """O ToxSyn (frases sintéticas longas sobre grupos) era ~94% do DISCURSO_ODIO do treino: o modelo aprendia
    "texto formal sobre grupo = ódio" e não reconhecia o ódio de tweet. Limita cada rótulo do ToxSyn no TREINO."""
    tox = train[train["fonte"] == "toxsyn"]
    fica = pd.concat([g.sample(n=min(maximo, len(g)), random_state=SEED) for _, g in tox.groupby("rotulo")]) if len(tox) else tox
    stats["max_toxsyn"] = {"maximo": maximo, "antes": len(tox), "depois": len(fica),
                           "por_rotulo": {k: int(v) for k, v in fica["rotulo"].value_counts().items()}}
    print(f"[toxsyn] treino: {len(tox)} -> {len(fica)} (máx. {maximo} por rótulo)")
    return pd.concat([train[train["fonte"] != "toxsyn"], fica], ignore_index=True)


def balanceia(train, frac_nao, stats):
    """Reduz NAO_OFENSIVO no TREINO até virar `frac_nao` do total (ex.: 0.5 = 50% não ofensivo,
    50% ofensivo/ódio/sensível). Val e teste ficam intocados (distribuição real).
    Prioriza manter NAO 'difícil': manual, sintético, extras revisados (OfensaBR/55chan/tweets)
    — o corte aleatório cai sobre o NAO comum das fontes originais e o pseudo-rotulado."""
    nao = train["rotulo"] == "NAO_OFENSIVO"
    pos = int((~nao).sum())
    alvo = int(round(pos * frac_nao / (1 - frac_nao)))
    t_nao = train[nao]
    if len(t_nao) <= alvo:
        stats["balanceamento"] = {"frac_nao": frac_nao, "nao_antes": len(t_nao), "nao_depois": len(t_nao), "positivos": pos}
        print(f"[balanceia] NAO já ≤ alvo ({len(t_nao)} ≤ {alvo})"); return train
    comum = t_nao["fonte"].isin(["olidbr", "tupye", "fortuna2019", "offcombr3", "toxsyn", "pseudo_tweets"]) & (t_nao["sintetico"].astype(int) == 0)
    fica = t_nao[~comum]
    resto = t_nao[comum].sample(frac=1, random_state=SEED)
    vagas = max(alvo - len(fica), 0)
    if len(fica) > alvo:
        fica = fica.sample(n=alvo, random_state=SEED); vagas = 0
    novo_nao = pd.concat([fica, resto.iloc[:vagas]])
    # o NAO que sobrou não é jogado fora: vai sem rótulo para o word2vec e para o professor (destilação)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "nao_excedente.txt", "w", encoding="utf-8") as fh:
        for t in resto.iloc[vagas:]["texto"]:
            fh.write(str(t).replace("\n", " ").strip() + "\n")
    stats["balanceamento"] = {"frac_nao": frac_nao, "nao_antes": len(t_nao), "nao_depois": len(novo_nao), "positivos": pos,
                              "nao_prioritario": len(fica)}
    print(f"[balanceia] NAO {len(t_nao)} -> {len(novo_nao)} (positivos {pos}, alvo {frac_nao:.0%} NAO)")
    return pd.concat([train[~nao], novo_nao], ignore_index=True)


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default="data/moderacao", help="pasta de saída (ex.: data/moderacao_v2)")
    ap.add_argument("--reclassificacao", help="pasta com CSVs de reclassificação global (ex.: data/reclassificacao)")
    ap.add_argument("--correcoes", help="pasta com CSVs de correção de ruído, só treino/val (ex.: data/correcoes)")
    ap.add_argument("--extra", nargs="+", help="pasta(s) com CSVs extras (texto,rotulo,categoria,fonte,sintetico) que entram só no TREINO")
    ap.add_argument("--val-limpo", help="CSV com a validação relida (texto,rotulo_limpo): vira a nova validação")
    ap.add_argument("--regra-sensivel", action="store_true", help="genitália/ato sexual citado = SENSIVEL (treino e val)")
    ap.add_argument("--so-revisados", action="store_true", help="treino só com textos relidos/extras (tira rótulo cru das fontes)")
    ap.add_argument("--manter-cru", help="com --so-revisados: classes cujo rótulo cru das fontes fica (ex.: NAO_OFENSIVO,SENSIVEL)")
    ap.add_argument("--max-contraexemplos", type=int, help="máx. de NAO do garimpo (contraexemplos) no treino")
    ap.add_argument("--max-toxsyn", type=int, help="máximo de textos do ToxSyn por rótulo no treino (ex.: 3000)")
    ap.add_argument("--balancear", type=float, metavar="FRAC_NAO",
                    help="corta NAO_OFENSIVO do treino até essa fração (ex.: 0.5 = 50/50)")
    args = ap.parse_args()
    OUT = path(args.out)

    falhas: dict[str, str] = {}
    stats: dict = {}
    baixa(args.offline, falhas)

    partes, por_fonte_bruto = [], {}
    loaders = [
        ("olidbr", ("olid_train.parquet", "olid_test.parquet"), olidbr),
        ("tupye", ("tupye_train.csv", "tupye_test.csv"), lambda: tupye(stats)),
        ("fortuna2019", ("fortuna.csv",), fortuna),
        ("offcombr3", ("offcombr3.arff",), offcombr),
        ("toxsyn", ("toxsyn_train.parquet", "toxsyn_test.parquet"), toxsyn),
    ]
    for nome, arquivos, fn in loaders:
        if not _existe(*arquivos):
            falhas.setdefault(nome, "arquivo não disponível")
            continue
        try:
            p = fn()
            por_fonte_bruto[nome] = len(p)
            partes.append(p)
        except Exception as e:  # noqa: BLE001
            falhas[nome] = f"erro ao ler: {e}"
    m = manual()
    por_fonte_bruto["manual"] = len(m)
    partes.append(m)

    df = pd.concat(partes, ignore_index=True)
    df["texto"] = df["texto"].map(limpa)
    curtos = df["texto"].str.len() < 3
    stats["removidos_curtos"] = int(curtos.sum())
    df = df[~curtos]
    df["categoria"] = df["categoria"].fillna("")

    df = dedup(df, stats)
    df = limita_sintetico(df, stats)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    train, val, test = divide(df)
    train, val, df = aplica_revisao(train, val, test, df, stats)
    if args.reclassificacao:
        parts, df = aplica_reclassificacao({"train": train, "val": val, "test": test}, df, args.reclassificacao, stats)
        train, val, test = parts["train"], parts["val"], parts["test"]
    if args.correcoes:
        train, val, df = aplica_revisao(train, val, test, df, stats, le_correcoes(args.correcoes), "correcoes")
        stats["correcoes"]["pasta"] = args.correcoes
    if args.val_limpo:
        train, val, df = usa_val_limpo(train, val, df, args.val_limpo, stats)
    if args.extra:
        train, df = adiciona_extra(train, test, df, args.extra, stats)
    if args.regra_sensivel:
        train, val = aplica_regra_sensivel(train, val, stats)
    if args.so_revisados:
        train = so_revisados(train, args, stats, args.max_contraexemplos)
    if args.max_toxsyn:
        train = limita_toxsyn(train, args.max_toxsyn, stats)
    if args.balancear:
        train = balanceia(train, args.balancear, stats)
    man = train[train["fonte"] == "manual"]
    train = pd.concat([train] + [man] * (OVERSAMPLE_MANUAL - 1), ignore_index=True)
    train = train.sample(frac=1, random_state=SEED).reset_index(drop=True)

    cols = ["texto", "rotulo", "categoria", "fonte", "sintetico"]
    OUT.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(OUT / "dataset_completo.csv", index=False, encoding="utf-8")
    for nome, part in (("train", train), ("val", val), ("test", test)):
        part[cols].to_csv(OUT / f"{nome}.csv", index=False, encoding="utf-8")

    stats.update({"falhas": falhas, "por_fonte_bruto": por_fonte_bruto})
    escreve_relatorio(df, train, val, test, stats)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
    print((OUT / "RELATORIO.md").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- relatório
def fmt(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def pct(v, total) -> str:
    return f"{100 * v / total:.1f}%".replace(".", ",")


def _tab(s: pd.Series, total: int | None = None) -> str:
    total = total or int(s.sum())
    linhas = ["| | qtd | % |", "|---|---:|---:|"]
    linhas += [f"| {k} | {fmt(v)} | {pct(v, total)} |" for k, v in s.items()]
    return "\n".join(linhas)


def _txt_revisao(st) -> str:
    r = st["revisao"]
    linhas = [
        f"- Arquivos: {', '.join(st.get('revisao_arquivos', []))}",
        f"- Decisões (sem contar vazio/NAO_SEI): **{fmt(r['decisoes'])}**",
        f"- Rótulo corrigido: **{fmt(r['mudou_rotulo'])}** | confirmado: {fmt(r['confirmou'])} | "
        f"descartado: {fmt(r['descartadas'])}",
    ]
    if r["mudancas"]:
        linhas.append("- Correções: " + "; ".join(f"{k}: {fmt(v)}" for k, v in sorted(r["mudancas"].items(), key=lambda x: -x[1])))
    if r["nao_encontradas"]:
        linhas.append(f"- ⚠️ {r['nao_encontradas']} frases da planilha não foram achadas no dataset (frase editada?)")
    linhas.append("- Aplicado só em treino/validação, depois da divisão: o teste é o mesmo de antes da revisão.")
    return "\n".join(linhas) + "\n"


def _txt_reclass(st) -> str:
    r = st.get("reclassificacao")
    if not r:
        return ""
    linhas = [
        "", "## Reclassificação global (definição de OFENSIVO)", "",
        f"Pasta `{r['pasta']}` — {fmt(r['decisoes'])} decisões, aplicadas em **todos** os splits (inclusive teste).",
        "Regra: palavrão sem alvo (desabafo, interjeição, elogio com palavrão) = NAO_OFENSIVO; xingamento com",
        "alvo = OFENSIVO; conteúdo sexual explícito/violência descrita = SENSIVEL.", "",
        "| split | rótulo corrigido | descartado |", "|---|---:|---:|",
    ] + [f"| {k} | {fmt(v['mudou'])} | {fmt(v['descartou'])} |" for k, v in r["por_split"].items()]
    if r["mudancas"]:
        linhas.append("")
        linhas.append("Correções: " + "; ".join(f"{k}: {fmt(v)}" for k, v in sorted(r["mudancas"].items(), key=lambda x: -x[1])))
    linhas.append("")
    linhas.append("⚠️ Só os textos OFENSIVO **com palavrão** foram relidos. NAO_OFENSIVO com xingamento direcionado")
    linhas.append("(o erro no sentido contrário) ainda não foi varrido no dataset inteiro.")
    return "\n".join(linhas) + "\n"


def _txt_correcoes(st) -> str:
    out = ""
    r = st.get("correcoes")
    if r:
        out += "\n## Correção de ruído (só treino/val)\n\n"
        out += (f"Pasta `{r.get('pasta')}` — {fmt(r['decisoes'])} decisões a partir dos suspeitos do OOF (5-fold). "
                f"Rótulo corrigido: **{fmt(r['mudou_rotulo'])}** | descartado: {fmt(r['descartadas'])} | "
                f"não encontradas: {fmt(r['nao_encontradas'])}.\n")
        if r["mudancas"]:
            out += "\nCorreções: " + "; ".join(f"{k}: {fmt(v)}" for k, v in sorted(r["mudancas"].items(), key=lambda x: -x[1])) + "\n"
        out += "\nO teste NÃO foi corrigido (evita o modelo ser avaliado pela mesma régua que gerou as correções).\n"
    e = st.get("extra")
    if e:
        out += "\n## Dados extras (só treino)\n\n| arquivo | textos |\n|---|---:|\n"
        out += "".join(f"| {k} | {fmt(v)} |\n" for k, v in e["arquivos"].items())
        out += "\nPor rótulo: " + "; ".join(f"{k}: {fmt(v)}" for k, v in e["por_rotulo"].items()) + "\n"
    v = st.get("val_limpo")
    if v:
        out += (f"\n## Validação limpa\n\nA validação agora é a amostra relida à mão (`{v['arquivo']}`): "
                f"{fmt(v['relidos'])} textos relidos + {fmt(v['toxsyn_na_val'])} do ToxSyn = **{fmt(v['val_final'])}**. "
                f"Rótulos: " + "; ".join(f"{k}: {fmt(n)}" for k, n in v["rotulos_val"].items()) +
                f". Os outros {fmt(v['movidos_para_treino'])} textos da validação antiga foram para o treino.\n")
    rsv = st.get("regra_sensivel")
    if rsv:
        out += ("\n## Regra: genitália/sexo citado = SENSIVEL\n\nViraram SENSIVEL — treino: "
                + "; ".join(f"{k}: {fmt(v)}" for k, v in rsv["train"].items()) + " | val: "
                + "; ".join(f"{k}: {fmt(v)}" for k, v in rsv["val"].items()) + ".\n")
    sr = st.get("so_revisados")
    if sr:
        out += ("\n## Treino só com textos revisados\n\nSaíram do treino os textos com rótulo cru das fontes: "
                + "; ".join(f"{k}: {fmt(v)}" for k, v in sr["saiu_rotulo_cru"].items())
                + (f". Contraexemplos do garimpo: {fmt(sr['contraexemplos_garimpo']['antes'])} -> "
                   f"{fmt(sr['contraexemplos_garimpo']['depois'])}" if sr.get("contraexemplos_garimpo") else "")
                + ". Treino final: " + "; ".join(f"{k}: {fmt(v)}" for k, v in sr["treino_final"].items()) + ".\n")
    t = st.get("max_toxsyn")
    if t:
        out += (f"\n## ToxSyn limitado no treino\n\n{fmt(t['antes'])} -> **{fmt(t['depois'])}** (máx. {fmt(t['maximo'])} por rótulo): "
                "o sintético dominava o DISCURSO_ODIO e o modelo não reconhecia ódio em tweet.\n")
    b = st.get("balanceamento")
    if b:
        out += (f"\n## Balanceamento do treino\n\nNAO_OFENSIVO cortado de {fmt(b['nao_antes'])} para **{fmt(b['nao_depois'])}** "
                f"({b['frac_nao']:.0%} do treino) contra {fmt(b['positivos'])} positivos (OFENSIVO+ODIO+SENSIVEL). "
                "NAO de exemplos manuais/sintéticos/revisados foi mantido; o corte caiu sobre NAO comum das fontes originais. "
                "Val e teste não foram balanceados (distribuição real).\n")
    return out


def escreve_relatorio(df, train, val, test, st) -> None:
    n = len(df)
    cat = df["categoria"].replace("", np.nan).dropna().str.split(";").explode().value_counts()
    fonte_rot = pd.crosstab(df["fonte"], df["rotulo"]).reindex(columns=ROTULOS, fill_value=0)
    split_rot = pd.DataFrame({s: p["rotulo"].value_counts() for s, p in (("train", train), ("val", val), ("test", test))}).reindex(ROTULOS).fillna(0).astype(int)
    split_fonte = pd.DataFrame({s: p["fonte"].value_counts() for s, p in (("train", train), ("val", val), ("test", test))}).fillna(0).astype(int)
    sens = int((df["rotulo"] == "SENSIVEL").sum())

    def md(t: pd.DataFrame) -> str:
        cab = "| | " + " | ".join(map(str, t.columns)) + " |"
        sep = "|---|" + "---:|" * len(t.columns)
        return "\n".join([cab, sep] + [f"| {i} | " + " | ".join(fmt(v) for v in r) + " |" for i, r in t.iterrows()])

    falhas = st["falhas"]
    txt = f"""# Relatório — dataset de moderação PT-BR

Gerado por `scripts/build_moderacao.py` (seed {SEED}). Total final (antes do oversampling): **{fmt(n)}** exemplos.
"""
    txt += """
## Fontes

| fonte | linhas brutas | no dataset final | licença |
|---|---:|---:|---|
""" + "\n".join(
        f"| {f} | {fmt(st['por_fonte_bruto'].get(f, 0))} | {fmt(int((df['fonte'] == f).sum()))} | {LICENCAS[f]} |"
        for f in ["olidbr", "tupye", "fortuna2019", "offcombr3", "toxsyn", "manual"]
    )
    txt += """

**Datasets que falharam ou foram pulados:**
- Toxic-Text (`nicholasKluge/toxic-text`): o repositório não existe mais no HF; virou `nicholasKluge/harmful-text`.
  **Não incluído de propósito**: são pares de respostas de chatbot (inofensiva x nociva). As "nocivas" são
  textos longos de ódio/conselhos perigosos, não insultos — mapear para OFENSIVO ensinaria a coisa errada.
- OffComBR: o loader do HF (`offcombr`) não funciona mais; o arquivo `OffComBR3.arff` foi baixado direto do GitHub.
""" + ("".join(f"- {k}: {v}\n" for k, v in falhas.items()) if falhas else "- Nenhuma outra falha.\n")

    txt += f"""
## Distribuição por rótulo

{_tab(df['rotulo'].value_counts().reindex(ROTULOS).fillna(0).astype(int), n)}

### Rótulo por fonte

{md(fonte_rot)}

## Distribuição por categoria (top 25; um texto pode ter mais de uma)

{_tab(cat.head(25), int(cat.sum()))}

## Limpeza e deduplicação

- Textos com menos de 3 caracteres removidos: **{st['removidos_curtos']}**
- Duplicatas removidas (mesmo texto em minúsculas/sem espaços extras): **{fmt(st['duplicatas_removidas'])}**
- Textos com rótulos conflitantes: **{fmt(st['conflitos_total'])}** — mantido o mais grave
  (DISCURSO_ODIO > OFENSIVO > SENSIVEL > NAO_OFENSIVO), exceto **{st['conflitos_resolvidos_pelo_manual']}**
  em que havia frase manual (a manual sempre vence: é o gabarito dos casos ambíguos)
- Conflitos por par de rótulos: {'; '.join(f'{k}: {fmt(v)}' for k, v in st['conflitos_por_par'].items())}
- TuPyE: **{st.get('tupye_mojibake_corrigido', 0)}** textos com acentuação corrompida ("n茫o" → "não") corrigidos
- ToxSyn (sintético): {fmt(st.get('toxsyn_disponivel', 0))} disponíveis, **{fmt(st.get('toxsyn_usado', 0))}** usados (teto de {int(MAX_SINTETICO*100)}% do total)
- URLs → `<URL>`, menções → `@user`. Palavrões, emojis e gírias preservados.
- OLID-BR: marcadores `USER`/`HASHTAG`/`URL` padronizados para `@user`/`#hashtag`/`<URL>` (sem isso o
  modelo aprendia o atalho "USER = ofensivo", já que 85% do OLID-BR é ofensivo/ódio)
- Atenção ao ToxSyn: parte dos rótulos é contraditória (ex.: texto pseudocientífico racista marcado
  como não tóxico) — aparece na análise de erros; não foi corrigido aqui.
"""

    txt += f"""
## Revisão manual (data/revisao/*.xlsx)

{_txt_revisao(st) if st.get("revisao", {}).get("decisoes") else "Nenhuma planilha de revisão preenchida ainda."}
{_txt_reclass(st)}{_txt_correcoes(st)}

## Splits

Estratificado por rótulo + fonte (garante todas as fontes reais em val/test). Frases manuais repetidas
{OVERSAMPLE_MANUAL}x **só no treino**; val/test têm cada frase uma única vez.

{md(split_rot)}

{md(split_fonte)}

## Decisões de mapeamento

- **OLID-BR**: NOT → NAO_OFENSIVO. OFF com racismo, LGBTfobia, xenofobia, intolerância religiosa ou sexismo →
  DISCURSO_ODIO. OFF só com insulto/obsceno/saúde/aparência/ideologia/estilo de vida → OFENSIVO
  (ex.: "retardado" para uma pessoa é insulto, igual às frases manuais).
- **TuPyE**: hate=1 → DISCURSO_ODIO com as categorias; agressivo sem ódio → OFENSIVO; resto → NAO_OFENSIVO.
  Ódio **apenas político** → OFENSIVO (partido/ideologia não é grupo protegido no esquema;
  `POLITICO_COMO_ODIO` no script muda isso).
- **ToxSyn**: tóxico → DISCURSO_ODIO com o grupo como categoria; não tóxico → NAO_OFENSIVO. Os não tóxicos
  falam bem de minorias — ótimos contraexemplos ("falar de grupo" ≠ "atacar grupo").
- **Fortuna 2019**: contém português de Portugal; mantido com fonte=fortuna2019.

## ⚠️ Sobreposição com HateBR e ToLD-Br

O TuPyE já inclui os textos do HateBR (Vargas et al.) e do ToLD-Br (Leite et al.), relabelados para
agressivo/ódio: {'; '.join(f'{k}: {fmt(v)}' for k, v in st.get('tupye_por_origem', {}).items())}.
**Não treine com este dataset e com HateBR/ToLD-Br separados ao mesmo tempo**: o mesmo texto cairia
em treino de um e teste do outro (vazamento). Este dataset já substitui os dois, com rótulos de 4 classes.
"""

    alerta = "🚨 **ALERTA: poucos exemplos**" if sens < 500 else "ok"
    txt += f"""
## SENSIVEL — {sens} exemplos ({alerta})

Só as frases manuais têm SENSIVEL; nenhum dataset público em PT cobre a classe. Com ~{sens} exemplos
(≈{int(round(sens*0.8))} no treino), o modelo vai decorar frases em vez de aprender o conceito. Como ampliar:

1. **Tradução com revisão humana** de datasets em inglês:
   - autolesão/suicídio: *Reddit C-SSRS Suicide Dataset*, *UMD Reddit Suicidality*
   - violência/gore e conteúdo sexual: subconjuntos de *Jigsaw Unintended Bias* (`sexual_explicit`, `threat`)
   - mensagens de moderação: *OpenAI Moderation API eval set* (categorias sexual, self-harm, violence)
   Traduzir com um LLM e revisar uma amostra à mão (gírias PT-BR não saem na tradução literal).
2. **Notícias policiais e obituários** em PT-BR (morte, sangue, violência descritiva sem ofensa):
   manchetes de portais são fartas e fáceis de rotular.
3. **Geração assistida**: pedir a um LLM variações das frases manuais (mudando contexto, gírias,
   erros de digitação) e revisar tudo — marcar `sintetico=1`.
4. **Fila de revisão do sistema real**: tudo que a política mandar para `review` vira candidato a rótulo.

Meta razoável: **1.000–2.000** exemplos de SENSIVEL, com pelo menos 150 por subcategoria
(morte, sangue, violência, autolesão, sexual).

## Citações

- Trajano, D. et al. (2023). OLID-BR: offensive language identification dataset for Brazilian Portuguese.
- Oliveira, F. et al. (2023). TuPy-E: detecting hate speech in Brazilian Portuguese social media.
- Fortuna, P. et al. (2019). A Hierarchically-Labeled Portuguese Hate Speech Dataset. ALW3@ACL.
- Pelle, R. & Moreira, V. (2017). Offensive Comments in the Brazilian Web. BraSNAM.
- ToxSyn-PT (AKCIT). Synthetic hate speech dataset for Brazilian Portuguese.
"""
    (OUT / "RELATORIO.md").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
