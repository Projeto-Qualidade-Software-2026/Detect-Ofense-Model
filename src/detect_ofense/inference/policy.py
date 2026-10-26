"""Camada de decisão: probabilidades do modelo -> status para o sistema PHP.

Fica separada do modelo de propósito: dá para mudar a regra de negócio
(ficar mais rígido ou mais tolerante) editando configs/policy.yaml, sem retreinar nada.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import load_yaml

SEVERITY = {"approved": 0, "review": 1, "blocked": 2}


@dataclass
class Rule:
    review_at: float | None = None
    block_at: float | None = None

    def action(self, score: float) -> str:
        if self.block_at is not None and score >= self.block_at:
            return "blocked"
        if self.review_at is not None and score >= self.review_at:
            return "review"
        return "approved"


@dataclass
class DecisionPolicy:
    offensive: Rule
    labels: dict[str, Rule] = field(default_factory=dict)
    categories: dict[str, Rule] = field(default_factory=dict)
    empty_text_status: str = "approved"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DecisionPolicy":
        return cls(
            offensive=Rule(**(d.get("offensive") or {})),
            labels={k: Rule(**v) for k, v in (d.get("labels") or {}).items()},
            categories={k: Rule(**v) for k, v in (d.get("categories") or {}).items()},
            empty_text_status=d.get("empty_text_status", "approved"),
        )

    @classmethod
    def from_yaml(cls, p: str) -> "DecisionPolicy":
        return cls.from_dict(load_yaml(p))

    def decide(
        self,
        offensive_score: float,
        category_scores: dict[str, float],
        label_scores: dict[str, float] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Retorna (status, motivos). O status final é o mais severo entre todas as regras.

        offensive_score = P(tem algum problema) = 1 - P(NAO_OFENSIVO)
        label_scores    = P de cada rótulo (OFENSIVO, DISCURSO_ODIO, SENSIVEL...)
        category_scores = P de cada categoria (racismo, insulto...)
        """
        reasons: list[dict[str, Any]] = []
        status = "approved"

        def apply(rule_name: str, rule: Rule, score: float) -> None:
            nonlocal status
            act = rule.action(score)
            if act != "approved":
                thr = rule.block_at if act == "blocked" else rule.review_at
                reasons.append({"rule": rule_name, "score": round(score, 4), "threshold": thr, "action": act})
                if SEVERITY[act] > SEVERITY[status]:
                    status = act

        apply("offensive", self.offensive, offensive_score)
        for lab, rule in self.labels.items():
            if label_scores and lab in label_scores:
                apply(f"label:{lab}", rule, label_scores[lab])
        for cat, rule in self.categories.items():
            if cat in category_scores:
                apply(f"category:{cat}", rule, category_scores[cat])
        reasons.sort(key=lambda r: (-SEVERITY[r["action"]], -r["score"]))
        return status, reasons
