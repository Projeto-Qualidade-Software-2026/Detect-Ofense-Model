"""Predictor: o que a API usa. Carrega modelo + política e devolve decisões prontas."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import model_dir
from ..models import load_model
from ..text import normalize
from .ameacas import e_ameaca
from .regras_campus import categorias as regras_campus
from .regras_extra import categorias as regras_extra
from .policy import DecisionPolicy


class Predictor:
    def __init__(self, model_name: str, version: str = "latest", policy_path: str = "configs/policy.yaml", device: str = "cpu"):
        if model_name == "ensemble":  # média de vários modelos: configs/ensemble_producao.yaml (ou DETECT_MODEL_VERSION=<yaml>)
            from ..models.ensemble import EnsembleModel

            self.model = EnsembleModel.from_yaml("configs/ensemble_producao.yaml" if version == "latest" else version, device)
            self.dir = self.model.dirs[0]
            self.meta = self.model.info_meta()
        else:
            self.dir: Path = model_dir(model_name, version)
            self.model = load_model(self.dir, device=device)
            self.meta = self.model.read_meta(self.dir)
        self.policy = DecisionPolicy.from_yaml(policy_path)
        self.policy_path = policy_path

    @property
    def info(self) -> dict[str, Any]:
        return {
            "name": self.meta["model"],
            "version": self.meta.get("version", self.dir.name),
            "created_at": self.meta.get("created_at"),
            "labels": self.model.label_names,
            "categories": self.model.category_names,
            "test_metrics": self.meta.get("test_metrics"),
        }

    def reload_policy(self) -> None:
        self.policy = DecisionPolicy.from_yaml(self.policy_path)

    def analyze(self, texts: list[str]) -> list[dict[str, Any]]:
        norm = [normalize(t) for t in texts]
        filled = [i for i, t in enumerate(norm) if t]
        results: list[dict[str, Any] | None] = [None] * len(texts)

        if filled:
            p_lab, p_cat = self.model.predict_proba([norm[i] for i in filled])
            names = self.model.label_names
            for k, i in enumerate(filled):
                labs = {n: round(float(p_lab[k, j]), 4) for j, n in enumerate(names)}
                cats = {c: round(float(p_cat[k, j]), 4) for j, c in enumerate(self.model.category_names)}
                score = round(1.0 - float(p_lab[k, 0]), 4)  # P(tem algum problema)
                status, reasons = self.policy.decide(score, cats, labs)
                # Regras de segurança da rede universitária (por cima do modelo e da política): ameaça, assédio, perseguição,
                # exposição, trote, discriminação por cota/bolsa, incentivo à autodestruição, menores, apologia -> SEMPRE bloqueado
                regras = (["ameaca"] if e_ameaca(norm[i]) else []) + regras_campus(norm[i])
                regras += [r for r in regras_extra(norm[i]) if r not in regras]
                if regras:
                    status = "blocked"
                    reasons = [{"rule": f"regra:{r}", "score": 1.0, "threshold": None, "action": "blocked"} for r in regras] + reasons
                results[i] = {
                    "status": status, "label": names[int(p_lab[k].argmax())], "label_scores": labs,
                    "offensive_score": score, "categories": cats, "reasons": reasons,
                }

        for i, r in enumerate(results):
            if r is None:  # texto vazio
                results[i] = {
                    "status": self.policy.empty_text_status,
                    "label": self.model.label_names[0],
                    "label_scores": {n: float(j == 0) for j, n in enumerate(self.model.label_names)},
                    "offensive_score": 0.0,
                    "categories": {c: 0.0 for c in self.model.category_names},
                    "reasons": [],
                }
        return results  # type: ignore[return-value]
