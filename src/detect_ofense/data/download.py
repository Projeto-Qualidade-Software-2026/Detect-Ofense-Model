"""Baixa os datasets brutos (HateBR e ToLD-Br) para data/raw/."""
from __future__ import annotations

import urllib.request

from ..config import load_yaml, path


def download_all(config: str = "configs/data.yaml", force: bool = False) -> None:
    cfg = load_yaml(config)
    for name, src in cfg["sources"].items():
        dest = path(src["file"])
        if dest.exists() and not force:
            print(f"[ok] {name}: já existe em {dest}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[..] baixando {name} de {src['url']}")
        try:
            urllib.request.urlretrieve(src["url"], dest)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(
                f"Falha ao baixar {name}: {e}\n"
                f"Baixe manualmente de {src['url']} e salve em {dest}"
            ) from e
        print(f"[ok] {name}: {dest.stat().st_size / 1024:.0f} KB")
