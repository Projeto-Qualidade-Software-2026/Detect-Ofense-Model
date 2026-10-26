"""Professor (BERTimbau) para DESTILAÇÃO: o BERTimbau só é usado no TREINO; o modelo que vai para
produção continua sendo o nosso (neural / transformer feitos do zero).

Fluxo (tudo com um comando):
  1. ajuste fino do BERTimbau (neuralmind/bert-base-portuguese-cased, MIT) nos nossos dados;
     a melhor época é escolhida pela VALIDAÇÃO LIMPA (macro-F1);
  2. mede o professor no teste oficial e na régua limpa (data/avaliacao/teste_limpo_v2.csv);
  3. gera os "rótulos suaves" (probabilidade de cada classe) para:
       - todos os textos do treino            -> data/destilacao/professor_<v>.parquet
       - N tweets sem rótulo do corpus         -> data/destilacao/tweets_professor_<v>.parquet
     O aluno (configs/v5/*_destilado.yaml) aprende imitando essas probabilidades.

    pip install transformers          # uma vez
    python scripts/professor_bertimbau.py --config configs/v5/professor.yaml

GTX 1660 (6 GB): lote 16 x 128 tokens em fp32 cabe; estimativa ~10-15 min por época.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

import _bootstrap  # noqa: F401
from detect_ofense.config import load_yaml, path, seed_everything
from detect_ofense.data import load_split
from detect_ofense.models.base import compute_class_weights
from detect_ofense.text import normalize

ROT = ["NAO_OFENSIVO", "OFENSIVO", "DISCURSO_ODIO", "SENSIVEL"]


def carrega_hf():
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Falta a biblioteca transformers. Rode:  pip install transformers") from e
    return AutoTokenizer, AutoModelForSequenceClassification


class Professor:
    def __init__(self, cfg: dict, device: torch.device):
        AutoTokenizer, AutoModel = carrega_hf()
        self.cfg, self.device = cfg, device
        self.max_len = int(cfg.get("max_len", 128))
        self.tok = AutoTokenizer.from_pretrained(cfg["model_name"])
        self.net = AutoModel.from_pretrained(cfg["model_name"], num_labels=len(ROT), ignore_mismatched_sizes=True).to(device)

    def _enc(self, texts: list[str]):
        return self.tok(texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")

    @torch.no_grad()
    def proba(self, texts: list[str], bs: int = 64) -> np.ndarray:
        self.net.eval()
        out = []
        # ordena por tamanho: lotes com textos parecidos têm menos padding (bem mais rápido)
        ordem = np.argsort([len(t) for t in texts])
        t0 = time.time()
        for i in range(0, len(texts), bs):
            if len(texts) > 20000 and i and i % (bs * 200) == 0:
                print(f"    rotulando {i}/{len(texts)} | {time.time() - t0:.0f}s", flush=True)
            sel = ordem[i : i + bs]
            b = {k: v.to(self.device) for k, v in self._enc([texts[j] for j in sel]).items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda" and self.cfg.get("amp_inferencia", True)):
                lg = self.net(**b).logits
            out.append(torch.softmax(lg.float(), -1).cpu().numpy())
        p = np.concatenate(out) if out else np.zeros((0, len(ROT)), np.float32)
        res = np.empty_like(p)
        res[ordem] = p
        return res

    def fit(self, X: list[str], y: np.ndarray, Xv: list[str], yv: np.ndarray) -> dict:
        c = self.cfg
        seed_everything(int(c.get("seed", 42)))
        bs, acc = int(c.get("batch_size", 16)), int(c.get("grad_accum", 2))
        epochs, patience = int(c.get("epochs", 4)), int(c.get("patience", 2))
        cw = compute_class_weights(y, len(ROT), c.get("class_weight", "sqrt"), float(c.get("class_weight_cap", 5)))
        print("[professor] peso por classe: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(ROT, cw)))
        w = torch.tensor(cw, dtype=torch.float32, device=self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=float(c.get("lr", 2e-5)), weight_decay=float(c.get("weight_decay", 0.01)))
        passos = epochs * math.ceil(len(X) / (bs * acc))
        warm = int(passos * float(c.get("warmup_ratio", 0.1)))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (passos - s) / max(1, passos - warm)))
        use_amp = bool(c.get("amp", False)) and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rng = np.random.default_rng(int(c.get("seed", 42)))
        melhor, estado, ruim, hist = -1.0, None, 0, []
        for ep in range(1, epochs + 1):
            self.net.train()
            t0, tot, n = time.time(), 0.0, 0
            perm = rng.permutation(len(X))
            opt.zero_grad(set_to_none=True)
            for k, i in enumerate(range(0, len(X), bs)):
                sel = perm[i : i + bs]
                b = {kk: v.to(self.device) for kk, v in self._enc([X[j] for j in sel]).items()}
                yy = torch.as_tensor(y[sel], device=self.device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = self.net(**b).logits
                loss = F.cross_entropy(lg.float(), yy, weight=w) / acc
                scaler.scale(loss).backward()
                if (k + 1) % acc == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                tot += loss.item() * acc * len(sel)
                n += len(sel)
                if k % 200 == 0:
                    print(f"    lote {k}/{math.ceil(len(X) / bs)} | loss {tot / max(1, n):.4f} | {time.time() - t0:.0f}s", flush=True)
            pv = self.proba(Xv).argmax(1)
            f1 = float(f1_score(yv, pv, average="macro", labels=range(len(ROT))))
            hist.append({"epoch": ep, "loss": round(tot / n, 4), "val_macro_f1": round(f1, 4), "seg": round(time.time() - t0)})
            print(f"  época {ep} | loss {tot / n:.4f} | val macro-F1 (limpa) {f1:.4f} | {time.time() - t0:.0f}s", flush=True)
            if f1 > melhor:
                melhor, ruim = f1, 0
                estado = {k2: v.detach().cpu().clone() for k2, v in self.net.state_dict().items()}
            else:
                ruim += 1
                if ruim >= patience:
                    print(f"  early stopping (sem melhora há {patience} épocas)")
                    break
        if estado is not None:
            self.net.load_state_dict(estado)
        return {"best_val_macro_f1": round(melhor, 4), "history": hist}

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.net.save_pretrained(out)
        self.tok.save_pretrained(out)


def fora_da_dobra(pc: dict, dev: torch.device, tr, va, k: int, limite: int | None) -> None:
    """O professor normal treinou nos mesmos textos que depois rotula: dá >95% de certeza em ~90% do treino,
    e o "rótulo suave" vira cópia do rótulo humano (o aluno não aprende nada de novo com ele).
    Aqui cada dobra é rotulada por um BERTimbau treinado nas outras K-1: a opinião que sobra é a de verdade,
    inclusive quando ele discorda do rótulo ou fica em dúvida entre duas classes."""
    from sklearn.model_selection import StratifiedKFold

    X, y, Xn = tr.raw_texts, tr.labels, tr.texts
    if limite:
        X, y, Xn = X[:limite], y[:limite], Xn[:limite]
    p = np.zeros((len(X), len(ROT)), np.float32)
    hist = []
    for d, (i_tr, i_te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=42).split(X, y), 1):
        print(f"[professor] dobra {d}/{k}: treina em {len(i_tr)}, rotula {len(i_te)}", flush=True)
        prof = Professor(pc, dev)
        hist.append(prof.fit([X[i] for i in i_tr], y[i_tr], va.raw_texts, va.labels))
        p[i_te] = prof.proba([X[i] for i in i_te])
        del prof
        torch.cuda.empty_cache()
    dd = path(pc.get("soft_dir", "data/destilacao"))
    dd.mkdir(parents=True, exist_ok=True)
    tag = pc.get("tag", "v5")
    soft = pd.DataFrame(p, columns=[f"p_{r}" for r in ROT])
    soft.insert(0, "texto", Xn)
    arq = dd / f"professor_{tag}_oof.parquet"
    soft.to_parquet(arq, index=False)
    rel = {"dobras": k, "treino": hist, "concorda_com_rotulo": round(float((p.argmax(1) == y).mean()), 4),
           "certeza_media": round(float(p.max(1).mean()), 4), "macro_f1_oof": mede(y, p)["macro_f1"]}
    print(f"[ok] rótulos suaves fora-da-dobra: {len(soft)} -> {arq} | {rel}")
    (path("reports") / f"professor_bertimbau_{tag}_oof.json").write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")


def garimpo(pc: dict, dev: torch.device, n: int, parte: int = 50000) -> None:
    """Rotula tweets do corpus que o professor ainda não viu, para achar ódio/sensível/ofensivo REAIS
    (nos 60 mil sorteados vieram só 72 de ódio). Grava em partes: dá para revisar enquanto o resto roda.
    Saída: data/destilacao/garimpo_<tag>/parte_NN.parquet (texto normalizado + probabilidades)."""
    tag = pc.get("tag", "v5")
    dd = path(pc.get("soft_dir", "data/destilacao"))
    ja = set(pd.read_parquet(dd / f"tweets_professor_{tag}.parquet")["texto"]) if (dd / f"tweets_professor_{tag}.parquet").exists() else set()
    ja |= set(load_split("train", "configs/data_moderacao_v6.yaml").texts)
    vistos, linhas = set(), []
    for ln in open(path(pc["tweets"]), encoding="utf-8"):
        t = ln.strip()
        nt = normalize(t)
        if t and nt not in ja and nt not in vistos:
            vistos.add(nt)
            linhas.append(t)
    rng = np.random.default_rng(7)
    linhas = [linhas[i] for i in rng.permutation(len(linhas))[:n]]
    pasta = dd / f"garimpo_{tag}"
    pasta.mkdir(parents=True, exist_ok=True)
    prof = Professor(pc, dev)
    print(f"[garimpo] {len(linhas)} tweets novos em partes de {parte}", flush=True)
    for k, i in enumerate(range(0, len(linhas), parte), 1):
        arq = pasta / f"parte_{k:02d}.parquet"
        if arq.exists():
            continue
        t0, bloco = time.time(), linhas[i : i + parte]
        p = prof.proba(bloco, bs=128)
        d = pd.DataFrame(p, columns=[f"p_{r}" for r in ROT])
        d.insert(0, "texto", [normalize(t) for t in bloco])
        d.to_parquet(arq, index=False)
        print(f"[garimpo] {arq.name}: {len(d)} em {time.time() - t0:.0f}s | argmax "
              f"{dict(zip(ROT, np.bincount(p.argmax(1), minlength=4).tolist()))}", flush=True)


def mede(y: np.ndarray, p: np.ndarray) -> dict:
    pr = p.argmax(1)
    return {"macro_f1": round(float(f1_score(y, pr, average="macro", labels=range(len(ROT)))), 4),
            "acuracia": round(float((pr == y).mean()), 4),
            "f1_por_classe": {r: round(float(f), 4) for r, f in zip(ROT, f1_score(y, pr, average=None, labels=range(len(ROT))))},
            "problema_escapou": round(float(((y > 0) & (pr == 0)).sum() / max(1, (y > 0).sum())), 4),
            "limpo_marcado": round(float(((y == 0) & (pr > 0)).sum() / max(1, (y == 0).sum())), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--so-rotulos", action="store_true", help="pula o treino e só gera os rótulos suaves com o professor salvo")
    ap.add_argument("--limite", type=int, help="usa só N textos do treino (teste rápido)")
    ap.add_argument("--dobras", type=int, default=0,
                    help="K > 1: rótulos suaves FORA-DA-DOBRA (cada texto do treino rotulado por um professor que não o viu)")
    ap.add_argument("--garimpo", type=int, default=0,
                    help="N > 0: só rotula N tweets NOVOS do corpus com o professor salvo (em partes de 50 mil) e sai")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    pc = cfg["professor"]
    dev = torch.device("cuda" if torch.cuda.is_available() and pc.get("device", "auto") != "cpu" else "cpu")
    print(f"[professor] {pc['model_name']} | device={dev}")
    tr, va, te = (load_split(s, cfg["data"]) for s in ("train", "val", "test"))
    Xtr, ytr = tr.raw_texts, tr.labels
    if args.limite:
        Xtr, ytr = Xtr[: args.limite], ytr[: args.limite]
    out = path(pc["output"])
    rel = {"config": args.config, "model_name": pc["model_name"]}
    if args.dobras > 1:
        return fora_da_dobra(pc, dev, tr, va, args.dobras, args.limite)
    if args.garimpo:
        return garimpo(dict(pc, model_name=str(out)), dev, args.garimpo)

    if args.so_rotulos:
        pc2 = dict(pc, model_name=str(out))
        prof = Professor(pc2, dev)
    else:
        prof = Professor(pc, dev)
        rel["treino"] = prof.fit(Xtr, ytr, va.raw_texts, va.labels)
        prof.save(out)
        print(f"[ok] professor salvo em {out}")

    # ---- avaliação: teste oficial + régua limpa -------------------------------------------
    rel["teste_oficial"] = mede(te.labels, prof.proba(te.raw_texts))
    regua = path("data/avaliacao/teste_limpo_v2.csv")
    if regua.exists():
        s = pd.read_csv(regua, dtype=str, keep_default_na=False)
        s = s[s["rotulo_limpo"].isin(ROT)]
        y = s["rotulo_limpo"].map(ROT.index).to_numpy()
        p = prof.proba(s["texto"].tolist())
        rel["regua_limpa"] = mede(y, p)
        chan = (s["fonte"] == "lacafe55chan_holdout").to_numpy()
        rel["regua_limpa"]["macro_f1_tweets"] = mede(y[~chan], p[~chan])["macro_f1"]
        rel["regua_limpa"]["macro_f1_55chan"] = mede(y[chan], p[chan])["macro_f1"] if chan.any() else None
    print("[professor] teste oficial:", rel["teste_oficial"])
    print("[professor] régua limpa:", rel.get("regua_limpa"))

    # ---- rótulos suaves para o aluno ------------------------------------------------------
    dd = path(pc.get("soft_dir", "data/destilacao"))
    dd.mkdir(parents=True, exist_ok=True)
    tag = pc.get("tag", "v5")
    p = prof.proba(tr.raw_texts)
    soft = pd.DataFrame(p, columns=[f"p_{r}" for r in ROT])
    soft.insert(0, "texto", tr.texts)  # chave = texto normalizado (igual ao que o aluno vê)
    soft.to_parquet(dd / f"professor_{tag}.parquet", index=False)
    print(f"[ok] rótulos suaves do treino: {len(soft)} -> {dd / f'professor_{tag}.parquet'}")

    corpus, n_tw = pc.get("tweets"), int(pc.get("max_tweets", 0))
    if corpus and n_tw and path(corpus).exists():
        linhas = [l.strip() for l in open(path(corpus), encoding="utf-8") if l.strip()]
        rng = np.random.default_rng(42)
        linhas = [linhas[i] for i in rng.choice(len(linhas), size=min(n_tw, len(linhas)), replace=False)]
        # textos_extra: arquivos lidos INTEIROS (ex.: textos das fontes sem o rótulo cru, para o professor rotular
        # pela regra do Pedro e o aluno aprender o "jeito de escrever" deles sem herdar o rótulo errado)
        for ex in pc.get("textos_extra") or []:
            if path(ex).exists():
                extra = [l.strip() for l in open(path(ex), encoding="utf-8") if l.strip()]
                print(f"[professor] + {len(extra)} textos de {ex} para rotular")
                linhas = extra + linhas
        t0 = time.time()
        p = prof.proba(linhas, bs=128)
        tw = pd.DataFrame(p, columns=[f"p_{r}" for r in ROT])
        tw.insert(0, "texto", [normalize(t) for t in linhas])
        if pc.get("regra_sensivel"):
            # regra do Pedro por cima do professor: citou genitália/sexo e o professor disse NAO/OFENSIVO -> SENSIVEL
            from regra_sensivel import e_sensivel
            cs = [f"p_{r}" for r in ROT]
            m = np.array([e_sensivel(t) for t in linhas]) & np.isin(p.argmax(1), [ROT.index("NAO_OFENSIVO"), ROT.index("OFENSIVO")])
            tw.loc[m, f"p_SENSIVEL"] = tw.loc[m, ["p_NAO_OFENSIVO", "p_OFENSIVO", "p_SENSIVEL"]].sum(1)
            tw.loc[m, ["p_NAO_OFENSIVO", "p_OFENSIVO"]] = 0.0
            p = tw[cs].to_numpy()
            print(f"[professor] regra sensível: {int(m.sum())} textos NAO/OFENSIVO -> SENSIVEL")
        tw.to_parquet(dd / f"tweets_professor_{tag}.parquet", index=False)
        rel["tweets_rotulados"] = {"n": len(tw), "argmax": {r: int(v) for r, v in zip(ROT, np.bincount(p.argmax(1), minlength=4))},
                                   "seg": round(time.time() - t0)}
        print(f"[ok] {len(tw)} tweets rotulados pelo professor ({time.time() - t0:.0f}s): {rel['tweets_rotulados']['argmax']}")

    rp = path("reports") / f"professor_bertimbau_{tag}.json"
    rp.write_text(json.dumps(rel, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] relatório em {rp}")


if __name__ == "__main__":
    main()
