"""Caminhos do projeto e leitura de configs YAML."""
from __future__ import annotations

import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

# raiz do repositório (…/detect-ofense-model)
ROOT = Path(os.environ.get("DETECT_ROOT", Path(__file__).resolve().parents[2]))
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"


def path(p: str | Path) -> Path:
    """Resolve um caminho relativo à raiz do projeto."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_yaml(p: str | Path) -> dict[str, Any]:
    with open(path(p), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_env_file(p: str | Path = ".env") -> None:
    """Carrega um .env simples (CHAVE=valor) sem sobrescrever variáveis já definidas."""
    f = path(p)
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def new_version() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def model_dir(model: str, version: str | None = "latest") -> Path:
    """artifacts/<modelo>/<versao>. 'latest' pega a versão mais recente."""
    base = ARTIFACTS / model
    if version in (None, "", "latest"):
        # "latest" = treino mais recente, ignorando pré-treino (_*) e experimentos didáticos (exp-*)
        versions = sorted(
            (d for d in base.glob("*") if (d / "meta.json").exists() and not d.name.startswith(("_", "exp-"))),
            key=lambda d: (d / "meta.json").stat().st_mtime,
        )
        if not versions:
            raise FileNotFoundError(
                f"Nenhum modelo '{model}' treinado em {base}. Rode: python scripts/train.py --config configs/{model}.yaml"
            )
        return versions[-1]
    return base / version


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
