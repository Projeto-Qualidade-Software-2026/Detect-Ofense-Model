"""Diagnóstico de underfitting / overfitting a partir das curvas de treino.

Regras práticas (heurísticas, não leis):
- UNDERFITTING: o modelo vai mal até nos dados que ele mesmo viu (F1 de treino baixo)
  e treino ≈ validação. Ele não tem capacidade ou não treinou o suficiente.
- OVERFITTING: o F1 de treino sobe, o de validação para/piora e a loss de validação
  volta a subir. Ele está decorando o treino em vez de aprender padrões gerais.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def diagnose(history: list[dict[str, Any]]) -> dict[str, Any]:
    if not history or "train_f1" not in history[0]:
        return {"verdict": "sem histórico"}
    best = max(history, key=lambda h: h["val_f1"])
    last = history[-1]
    min_val_loss = min(history, key=lambda h: h["val_loss"])
    gap_best = round(best["train_f1"] - best["val_f1"], 4)
    gap_last = round(last["train_f1"] - last["val_f1"], 4)
    val_loss_rise = round(last["val_loss"] - min_val_loss["val_loss"], 4)

    notes = []
    if best["train_f1"] < 0.75 and gap_best < 0.05:
        verdict = "underfitting"
        notes.append("F1 de treino baixo e parecido com o de validação: falta capacidade ou épocas.")
    elif gap_last > 0.15 or val_loss_rise > 0.05:
        verdict = "overfitting (os pesos salvos são os da melhor época)" if best["epoch"] < last["epoch"] else "overfitting"
        notes.append(
            f"Treino muito acima da validação (gap {gap_last}) e/ou loss de validação subiu {val_loss_rise} "
            f"desde a época {min_val_loss['epoch']}."
        )
    else:
        verdict = "equilibrado"
        notes.append("Treino e validação andando juntos.")
    return {
        "verdict": verdict,
        "best_epoch": best["epoch"],
        "gap_train_val_f1_at_best": gap_best,
        "gap_train_val_f1_at_last": gap_last,
        "val_loss_min_epoch": min_val_loss["epoch"],
        "val_loss_rise_after_min": val_loss_rise,
        "notes": notes,
    }


def plot_curves(history: list[dict[str, Any]], out: Path, title: str) -> Path | None:
    """Gera PNG com loss e F1 de treino x validação por época (precisa de matplotlib)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if not history or "train_f1" not in history[0]:
        return None
    ep = [h["epoch"] for h in history]
    best = max(history, key=lambda h: h["val_f1"])["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, label in ((axes[0], "loss", "Loss (menor = melhor)"), (axes[1], "f1", "F1 (maior = melhor)")):
        ax.plot(ep, [h[f"train_{key}"] for h in history], marker="o", ms=3, color="#2a6fdb", label="treino")
        ax.plot(ep, [h[f"val_{key}"] for h in history], marker="o", ms=3, color="#d9480f", label="validação")
        ax.axvline(best, color="#888", ls="--", lw=1, label=f"melhor época ({best})")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("época")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
