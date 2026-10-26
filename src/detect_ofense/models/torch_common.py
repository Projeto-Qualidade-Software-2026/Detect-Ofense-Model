"""Base compartilhada dos modelos PyTorch (níveis 2 e 3): loop de treino, perda multitarefa,
early stopping, CPU/GPU e salvar/carregar.

Cada modelo concreto só precisa dizer:
  - como montar o tokenizer        -> build_tokenizer / save_tokenizer / load_tokenizer
  - como transformar texto em ids  -> encode
  - qual é a rede                  -> build_net
"""
from __future__ import annotations

import copy
import math
import time
from abc import abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from ..config import seed_everything
from ..data import LabeledData
from ..metrics import macro_f1
from .base import OffenseModel, compute_class_weights


def resolve_device(pref: str | None) -> torch.device:
    pref = (pref or "auto").lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        print("[aviso] CUDA não disponível, usando CPU")
        return torch.device("cpu")
    return torch.device(pref)


def distill_loss(label_logits, cat_logits, y_label, y_cat, cat_mask, class_weight, pos_weight_cat, cat_weight,
                 soft, has_soft, has_hard, alpha: float, T: float) -> torch.Tensor:
    """Destilação (Hinton et al., 2015): o aluno aprende o rótulo real E a "opinião" do professor.
    - rótulo real: entropia cruzada com peso por classe (só onde existe rótulo humano)
    - professor: KL entre as distribuições suavizadas pela temperatura T (multiplicada por T², padrão)
    Onde não há rótulo humano (tweets do corpus), só o professor ensina."""
    ce = F.cross_entropy(label_logits, y_label, weight=class_weight, reduction="none")
    w_ce = class_weight[y_label]
    hard = (ce * has_hard).sum() / (w_ce * has_hard).sum().clamp(min=1e-6)
    q = soft.clamp(min=1e-8) ** (1.0 / T)
    q = q / q.sum(-1, keepdim=True)
    kl = F.kl_div(F.log_softmax(label_logits / T, -1), q, reduction="none").sum(-1) * (T * T)
    soft_l = (kl * has_soft).sum() / has_soft.sum().clamp(min=1.0)
    per = F.binary_cross_entropy_with_logits(cat_logits, y_cat, pos_weight=pos_weight_cat, reduction="none")
    loss_cat = (per * cat_mask).sum() / cat_mask.sum().clamp(min=1.0)
    return alpha * hard + (1 - alpha) * soft_l + cat_weight * loss_cat


class MultiTaskHeads(nn.Module):
    """Duas saídas sobre a mesma representação do texto:
    - C logits para o rótulo (NAO_OFENSIVO / OFENSIVO / DISCURSO_ODIO / SENSIVEL) -> softmax
    - k logits, um por categoria (multi-rótulo: um texto pode ser racismo E insulto) -> sigmoid
    """

    def __init__(self, in_dim: int, n_labels: int, n_categories: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.label = nn.Linear(in_dim, n_labels)
        self.categories = nn.Linear(in_dim, n_categories)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(h)
        return self.label(h), self.categories(h)


def multitask_loss(
    label_logits: torch.Tensor,
    cat_logits: torch.Tensor,
    y_label: torch.Tensor,
    y_cat: torch.Tensor,
    cat_mask: torch.Tensor,
    class_weight: torch.Tensor,
    pos_weight_cat: torch.Tensor,
    cat_weight: float,
) -> torch.Tensor:
    # rótulo: entropia cruzada com peso por classe (classe rara pesa mais)
    loss_label = F.cross_entropy(label_logits, y_label, weight=class_weight)
    # categorias: só conta onde o rótulo existe (mask=1)
    per = F.binary_cross_entropy_with_logits(cat_logits, y_cat, pos_weight=pos_weight_cat, reduction="none")
    denom = cat_mask.sum().clamp(min=1.0)
    loss_cat = (per * cat_mask).sum() / denom
    return loss_label + cat_weight * loss_cat


def carrega_destilacao(dcfg: dict, train_texts: list[str], n_labels: int):
    """Lê os rótulos suaves do professor (scripts/professor_bertimbau.py).
    Retorna (soft_train [n,C] com NaN onde não há, textos_extra, soft_extra [m,C])."""
    import pandas as pd

    from ..config import path as _path

    cols = None
    soft = np.full((len(train_texts), n_labels), np.nan, dtype=np.float32)
    f = dcfg.get("soft_labels")
    if f and _path(f).exists():
        d = pd.read_parquet(_path(f))
        cols = [c for c in d.columns if c.startswith("p_")]
        m = dict(zip(d["texto"], d[cols].to_numpy(np.float32)))
        for i, t in enumerate(train_texts):
            v = m.get(t)
            if v is not None:
                soft[i] = v
        print(f"[destilação] rótulos suaves do professor para {int((~np.isnan(soft[:, 0])).sum())}/{len(train_texts)} textos do treino")
    elif f:
        print(f"[aviso] {f} não existe: rode antes scripts/professor_bertimbau.py (seguindo sem destilação no treino)")
    extra_t: list[str] = []
    extra_p = np.zeros((0, n_labels), np.float32)
    g, n_max = dcfg.get("unlabeled"), int(dcfg.get("max_unlabeled", 0))
    if g and n_max and _path(g).exists():
        d = pd.read_parquet(_path(g))
        cols = [c for c in d.columns if c.startswith("p_")]
        conf = float(dcfg.get("min_confidence", 0.0))
        if conf:
            d = d[d[cols].max(1) >= conf]
        ja = set(train_texts)
        d = d[~d["texto"].isin(ja)].drop_duplicates("texto").head(n_max)
        extra_t, extra_p = d["texto"].tolist(), d[cols].to_numpy(np.float32)
        print(f"[destilação] + {len(extra_t)} textos SEM rótulo (só o professor ensina): "
              f"{dict(zip(range(n_labels), np.bincount(extra_p.argmax(1), minlength=n_labels).tolist()))}")
    return soft, extra_t, extra_p


class TorchOffenseModel(OffenseModel):
    """Implementa fit/predict genéricos para redes PyTorch."""

    def __init__(self, config: dict[str, Any], label_names: list[str], category_names: list[str], device: str | None = None):
        super().__init__(config, label_names, category_names)
        self.train_cfg = config.get("train", {})
        self.device = resolve_device(device or self.train_cfg.get("device", "auto"))
        self.net: nn.Module | None = None
        self.tokenizer = None

    # ---- a implementar por cada modelo ---------------------------------------
    @abstractmethod
    def build_tokenizer(self, texts: list[str]) -> None: ...

    @abstractmethod
    def encode(self, texts: list[str]) -> dict[str, torch.Tensor]:
        """Retorna tensores na CPU com primeira dimensão = n textos (ex.: input_ids, attention_mask)."""

    @abstractmethod
    def build_net(self) -> nn.Module: ...

    @abstractmethod
    def save_tokenizer(self, out: Path) -> None: ...

    @abstractmethod
    def load_tokenizer(self, model_dir: Path) -> None: ...

    def before_fit(self, train: LabeledData) -> None:
        """Gancho: ex. carregar pesos de pré-treino. Padrão: monta tokenizer e rede do zero."""
        self.build_tokenizer(train.texts)
        self.net = self.build_net()

    # ---- utilidades ------------------------------------------------------------
    @staticmethod
    def _trim(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Corta o padding excedente do lote (acelera bastante na CPU)."""
        if "attention_mask" in batch:
            L = int(batch["attention_mask"].sum(1).max().item())
            L = max(L, 1)
            return {k: (v[:, :L] if v.dim() == 2 else v) for k, v in batch.items()}
        return batch

    def _batches(self, enc: dict[str, torch.Tensor], idx: np.ndarray, bs: int):
        for i in range(0, len(idx), bs):
            sel = torch.as_tensor(idx[i : i + bs])
            yield sel, self._trim({k: v[sel] for k, v in enc.items()})

    @torch.no_grad()
    def predict_proba(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        assert self.net is not None, "modelo não treinado/carregado"
        self.net.eval()
        if not texts:
            return np.zeros((0, len(self.label_names)), np.float32), np.zeros((0, len(self.category_names)), np.float32)
        enc = self.encode(texts)
        labs, cats = [], []
        bs = int(self.train_cfg.get("batch_size", 64)) * 2
        for _, b in self._batches(enc, np.arange(len(texts)), bs):
            b = {k: v.to(self.device) for k, v in b.items()}
            lg, c = self.net(**b)
            labs.append(torch.softmax(lg.float(), dim=-1).cpu())
            cats.append(torch.sigmoid(c.float()).cpu())
        return torch.cat(labs).numpy(), torch.cat(cats).numpy()

    # ---- treino --------------------------------------------------------------
    def fit(self, train: LabeledData, val: LabeledData) -> dict[str, Any]:
        tc = self.train_cfg
        seed_everything(int(tc.get("seed", 42)))
        self.before_fit(train)
        self.net.to(self.device)

        n_params = sum(p.numel() for p in self.net.parameters())
        print(f"[treino] {self.name}: {n_params / 1e6:.2f}M parâmetros | device={self.device}")

        dcfg = self.config.get("distill") or {}
        n_lab = len(self.label_names)
        y_np, cmask_np, ycat_np = train.labels, train.category_mask, train.categories
        textos = list(train.texts)
        soft_np = None
        if dcfg:
            soft_np, extra_t, extra_p = carrega_destilacao(dcfg, textos, n_lab)
            if extra_t:
                textos += extra_t
                y_np = np.concatenate([y_np, extra_p.argmax(1)])
                cmask_np = np.concatenate([cmask_np, np.zeros((len(extra_t), cmask_np.shape[1]), np.float32)])
                ycat_np = np.concatenate([ycat_np, np.zeros((len(extra_t), ycat_np.shape[1]), np.float32)])
                soft_np = np.concatenate([soft_np, extra_p])
            has_hard = torch.tensor(np.r_[np.ones(len(train)), np.zeros(len(textos) - len(train))], dtype=torch.float32)
            has_soft = torch.tensor(~np.isnan(soft_np[:, 0]), dtype=torch.float32)
            soft_t = torch.tensor(np.nan_to_num(soft_np, nan=1.0 / n_lab))
            d_alpha, d_T = float(dcfg.get("alpha", 0.5)), float(dcfg.get("temperature", 2.0))
            print(f"[destilação] perda = {d_alpha} x rótulo real + {1 - d_alpha:.2f} x imitar o professor (T={d_T})")
        n_total = len(textos)
        enc = self.encode(textos)
        y_lab = torch.tensor(y_np, dtype=torch.long)
        cat_mask = torch.tensor(cmask_np)
        y_cat = torch.nan_to_num(torch.tensor(ycat_np), nan=0.0)

        # pesos para classes raras (raiz quadrada do desbalanceamento, com teto, para não exagerar)
        cw = compute_class_weights(
            train.labels, len(self.label_names), tc.get("class_weight", "sqrt"), float(tc.get("class_weight_cap", 10.0))
        )
        print("[treino] peso por classe: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(self.label_names, cw)))
        class_w = torch.tensor(cw, dtype=torch.float32).to(self.device)
        cat_pos = (y_cat * cat_mask).sum(0)
        cat_neg = ((1 - y_cat) * cat_mask).sum(0)
        pw_cat = torch.sqrt(cat_neg / cat_pos.clamp(min=1)).clamp(max=10).to(self.device)

        epochs = int(tc.get("epochs", 10))
        bs = int(tc.get("batch_size", 64))
        steps_total = epochs * math.ceil(n_total / bs)
        warmup = int(steps_total * float(tc.get("warmup_ratio", 0.0)))
        opt = torch.optim.AdamW(
            self.net.parameters(), lr=float(tc.get("lr", 1e-3)), weight_decay=float(tc.get("weight_decay", 0.0))
        )

        def lr_lambda(step: int) -> float:  # warmup linear + decaimento cosseno
            if warmup and step < warmup:
                return (step + 1) / warmup
            prog = (step - warmup) / max(1, steps_total - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        use_amp = bool(tc.get("amp", False)) and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        cat_w = float(tc.get("category_loss_weight", 0.5))
        patience = int(tc.get("patience", 3))

        # a melhor época pode ser escolhida sem certas fontes da validação (ex.: ToxSyn, fácil demais: infla o F1)
        ign = list(tc.get("val_ignorar_fontes") or [])
        keep = ~np.isin(val.sources, ign)
        val_texts, val_y = [t for t, k in zip(val.texts, keep) if k], val.labels[keep]
        if ign:
            print(f"[treino] validação sem {ign}: {len(val_texts)}/{len(val)} textos")

        best_f1, best_state, bad, history = -1.0, None, 0, []
        rng = np.random.default_rng(int(tc.get("seed", 42)))
        # amostra fixa do treino para medir desempenho "em casa" a cada época
        probe = rng.choice(len(train), size=min(3000, len(train)), replace=False)
        train_probe = [train.texts[i] for i in probe]
        y_probe = train.labels[probe]
        for epoch in range(1, epochs + 1):
            self.net.train()
            t0, total, n = time.time(), 0.0, 0
            for sel, b in self._batches(enc, rng.permutation(n_total), bs):
                b = {k: v.to(self.device) for k, v in b.items()}
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                    lg, c = self.net(**b)
                    if not dcfg:
                        loss = multitask_loss(
                            lg.float(), c.float(),
                            y_lab[sel].to(self.device), y_cat[sel].to(self.device), cat_mask[sel].to(self.device),
                            class_w, pw_cat, cat_w,
                        )
                    else:
                        loss = distill_loss(
                            lg.float(), c.float(), y_lab[sel].to(self.device), y_cat[sel].to(self.device),
                            cat_mask[sel].to(self.device), class_w, pw_cat, cat_w,
                            soft_t[sel].to(self.device), has_soft[sel].to(self.device), has_hard[sel].to(self.device),
                            d_alpha, d_T,
                        )
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item() * len(sel)
                n += len(sel)

            # Mede treino E validação do mesmo jeito (modo avaliação, sem dropout).
            # A DIFERENÇA entre os dois é o termômetro de overfitting.
            tr = self._epoch_metrics(train_probe, y_probe)
            va = self._epoch_metrics(val_texts, val_y)
            f1 = va["f1"]
            history.append({
                "epoch": epoch, "lr": round(sched.get_last_lr()[0], 6), "loss_batches": round(total / n, 4),
                "train_loss": tr["loss"], "train_f1": tr["f1"],
                "val_loss": va["loss"], "val_f1": va["f1"], "val_f1_ofensivo": va["f1_binario"],
            })
            print(
                f"  época {epoch:02d} | treino: loss {tr['loss']:.4f} F1 {tr['f1']:.4f} | "
                f"validação: loss {va['loss']:.4f} F1 {va['f1']:.4f} (problema sim/não {va['f1_binario']:.4f}) | "
                f"{time.time() - t0:.0f}s"
            )

            if f1 > best_f1:
                best_f1, best_state, bad = f1, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    print(f"  early stopping (sem melhora há {patience} épocas)")
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        best_epoch = max(history, key=lambda h: h["val_f1"])["epoch"]
        return {
            "params": n_params, "best_val_f1": round(best_f1, 4), "best_epoch": best_epoch,
            "history": history, "device": str(self.device),
        }

    def _epoch_metrics(self, texts: list[str], y: np.ndarray) -> dict[str, float]:
        """F1 = macro-F1 entre os rótulos (ver macro_f1). Loss = entropia cruzada sem pesos."""
        p, _ = self.predict_proba(texts)
        p = np.clip(p, 1e-7, 1.0)
        loss = float(-np.mean(np.log(p[np.arange(len(y)), y])))
        pred = p.argmax(1)
        return {
            "loss": round(loss, 4),
            "f1": round(macro_f1(y, pred, len(self.label_names)), 4),
            "f1_binario": round(float(f1_score(y != 0, pred != 0, zero_division=0)), 4),
        }

    # ---- persistência --------------------------------------------------------
    def _save_weights(self, out: Path) -> None:
        self.save_tokenizer(out)
        torch.save(self.net.state_dict(), out / "weights.pt")

    @classmethod
    def _load_weights(cls, model_dir: Path, meta: dict[str, Any], device: str) -> "TorchOffenseModel":
        m = cls(meta["config"], meta["label_names"], meta["category_names"], device=device)
        m.load_tokenizer(model_dir)
        m.net = m.build_net()
        state = torch.load(model_dir / "weights.pt", map_location=m.device, weights_only=True)
        m.net.load_state_dict(state)
        m.net.to(m.device).eval()
        return m
