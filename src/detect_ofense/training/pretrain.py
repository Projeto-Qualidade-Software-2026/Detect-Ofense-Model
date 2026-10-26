"""Pré-treino MLM (Masked Language Modeling) do mini-transformer.

Ideia: esconde ~15% dos tokens e o modelo tenta adivinhar quais eram.
Não precisa de rótulo nenhum — qualquer texto em PT-BR serve. É assim que
BERT & cia aprendem a língua antes de aprender a tarefa.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import torch

from ..config import path, seed_everything
from ..data import load_split
from ..models.torch_common import resolve_device
from ..models.transformer import MLMHead, build_encoder
from ..text import normalize
from ..tokenization import BPETokenizer


def gather_corpus(corpus_dir: str, data_config: str | None = None) -> list[str]:
    texts = list(load_split("train", data_config).texts)  # só o treino: val/test não podem vazar
    d = path(corpus_dir)
    extra = 0
    if d.exists():
        for f in sorted(d.glob("*.txt")):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    t = normalize(line)
                    if len(t) > 3:
                        texts.append(t)
                        extra += 1
    texts = list(dict.fromkeys(texts))  # sem repetidos (o treino tem frases manuais 3x)
    print(f"[pretrain] corpus: {len(texts)} textos ({extra} vindos de {d})")
    return texts


def mask_tokens(ids: torch.Tensor, attn: torch.Tensor, tok: BPETokenizer, prob: float, gen: torch.Generator):
    labels = ids.clone()
    special = ids < 5  # [PAD] [UNK] [CLS] [SEP] [MASK] são os ids 0..4
    p = torch.full(ids.shape, prob)
    p[special | (attn == 0)] = 0.0
    chosen = torch.bernoulli(p, generator=gen).bool()
    labels[~chosen] = -100
    inp = ids.clone()
    r = torch.rand(ids.shape, generator=gen)
    inp[chosen & (r < 0.8)] = tok.mask_id                                   # 80% -> [MASK]
    rand_pos = chosen & (r >= 0.8) & (r < 0.9)                              # 10% -> token aleatório
    inp[rand_pos] = torch.randint(5, tok.vocab_size, (int(rand_pos.sum()),), generator=gen)
    return inp, labels                                                       # 10% fica igual


def run_pretrain(cfg: dict[str, Any]) -> dict[str, Any]:
    pc, tc, params = cfg["pretrain"], cfg["train"], cfg["params"]
    seed_everything(int(tc.get("seed", 42)))
    device = resolve_device(tc.get("device", "auto"))

    texts = gather_corpus(pc.get("corpus_dir", "data/corpus"), cfg.get("data"))
    t = cfg.get("tokenizer", {})
    tok = BPETokenizer.train(texts, t.get("vocab_size", 16000), t.get("min_frequency", 2), t.get("max_len", 128))
    print(f"[pretrain] tokenizer BPE: {tok.vocab_size} subpalavras")

    enc = tok.encode(texts)
    n = len(texts)
    idx = np.random.default_rng(0).permutation(n)
    n_eval = max(64, int(0.02 * n))
    eval_idx, train_idx = idx[:n_eval], idx[n_eval:]

    model = MLMHead(build_encoder(params, tok), params.get("d_model", 256)).to(device)
    print(f"[pretrain] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parâmetros | device={device}")
    epochs, bs = int(pc.get("epochs", 10)), int(pc.get("batch_size", 64))
    opt = torch.optim.AdamW(model.parameters(), lr=float(pc.get("lr", 5e-4)), weight_decay=0.01)
    total_steps = epochs * math.ceil(len(train_idx) / bs)
    warm = max(1, int(0.06 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total_steps - warm))))
    )
    gen = torch.Generator().manual_seed(int(tc.get("seed", 42)))
    prob = float(pc.get("mask_prob", 0.15))

    def batch(sel):
        ids, attn = enc["input_ids"][sel], enc["attention_mask"][sel]
        L = max(1, int(attn.sum(1).max()))
        return ids[:, :L], attn[:, :L]

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, tot, cnt = time.time(), 0.0, 0
        perm = np.random.default_rng(epoch).permutation(train_idx)
        for i in range(0, len(perm), bs):
            ids, attn = batch(torch.as_tensor(perm[i : i + bs]))
            inp, labels = mask_tokens(ids, attn, tok, prob, gen)
            loss = model(inp.to(device), attn.to(device), labels.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            cnt += 1

        model.eval()
        with torch.no_grad():
            ev, ec = 0.0, 0
            g = torch.Generator().manual_seed(123)
            for i in range(0, len(eval_idx), bs):
                ids, attn = batch(torch.as_tensor(eval_idx[i : i + bs]))
                inp, labels = mask_tokens(ids, attn, tok, prob, g)
                ev += model(inp.to(device), attn.to(device), labels.to(device)).item()
                ec += 1
        ev /= max(1, ec)
        history.append({"epoch": epoch, "train_loss": round(tot / cnt, 4), "eval_loss": round(ev, 4), "eval_ppl": round(math.exp(min(ev, 20)), 1)})
        print(f"  época {epoch:02d} | loss {tot / cnt:.4f} | eval loss {ev:.4f} (perplexidade {math.exp(min(ev, 20)):.1f}) | {time.time() - t0:.0f}s")

    out = path(pc.get("output", "artifacts/transformer/_pretrained"))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.encoder.state_dict(), out / "encoder.pt")
    tok.save(out / "tokenizer.json")
    meta = {"params": params, "corpus_size": n, "history": history}
    (out / "pretrain_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[pretrain] salvo em {out}")
    return meta
