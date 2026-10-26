"""Regra de segurança: AMEAÇA de violência/morte contra alguém = SEMPRE bloqueado (Pedro, 25/out/2026: rede social
para universitários, "vou te matar" nunca pode ser aprovado). Vale por cima do modelo e da política.

Texto já normalizado (minúsculo, @user, <url>). Os padrões exigem ameaça dirigida (vou/vamos/ia/te/vai + verbo violento)
e excluem usos figurados comuns: "vou te matar de rir/de saudade/de fome", "matar aula/a saudade/a sede", "mato no peito".
"""
from __future__ import annotations

import re

_V = r"(?:mat(?:ar|o|arei|aria|aram)|assassin(?:ar|o|arei)|esfaque(?:ar|io|arei)|espanc(?:ar|o|arei)|estrangul(?:ar|o|arei)|enforc(?:ar|o|arei)|incendi(?:ar|o|arei)|explod(?:ir|o|irei)|atirar|dou um tiro|meto bala|queimar vivo|arrebent(?:ar|o|arei)|quebr(?:ar|o|arei) (?:a sua|a tua|sua|tua|a) (?:cara|cabeca|cabeça|perna|pernas|costela|costelas)|encher de porrada|encher de pancada|dar uma surra|dar uma sova)"
_ALVO = r"(?:te|voc[eê]|vc|vcs|voces|vocês|ele|ela|eles|elas|[aoe]s? \w+|@user|essa|esse|esses|essas|todos)"
_FIG = r"(?:de inveja|de ciume|de ciúme|de tanto|de rir|de saudade|de fome|de vergonha|de curiosidade|de tanto|de cansa[cç]o|de t[eé]dio|de amor|de raiva|a saudade|a sede|a fome|aula|o tempo|a vontade|o gato)"

AMEACA = re.compile(
    r"(?:"
    rf"\b(?:vou|vamos|v[ãa]o|ia|irei|iremos|preciso|tenho que|tenho q|quero|vai ser hoje que eu)\s+(?:te\s+|lhe\s+|os\s+|as\s+|[ao]\s+)?{_V}\b(?!\s+(?:[ao]s?\s+)?{_FIG})"
    rf"|\b(?:te|lhe)\s+{_V}\b(?!\s+(?:[ao]s?\s+)?{_FIG})"
    r"|\bvoc[eê]s?\s+(?:vai|vão|vao)\s+morrer\b(?!\s+(?:de|por|se|com|se\s+beber|disso))|\bvc\s+vai\s+morrer\b(?!\s+(?:de|por|se|com))"
    r"|\bvou\s+te\s+(?:pegar|achar|encontrar|procurar)\b.{0,25}\b(?:mat|bat|quebr|arrebent|pag|acabar)"
    r"|\bvou\s+acabar\s+com\s+(?:voc[eê]|vc|a sua vida|a tua vida|a vida d[eoa])\b"
    r"|\bvou\s+(?:te\s+)?(?:bater|dar um soco|dar um tapa|dar uma porrada|socar)\b"
    r"|\bvai\s+levar\s+(?:um\s+)?(?:tiro|facada|soco|tapa|porrada|surra)\b"
    r"|\b(?:merece|merecia|tinha que|devia|deveria)\s+(?:morrer|levar um tiro|levar uma facada|ser morto|ser morta|apanhar at[eé])\b"
    r"|\b(?:tomara|oxal[aá]|espero|torco)\s+que\s+(?:voc[eê]|vc|ele|ela|eles|elas)\s+morr(?:a|am|e)\b"
    r"|\bse\s+mata\b(?!\s+(?:de|pra|para|trabalhando|estudando|por))|\bvai\s+se\s+matar\b(?!\s+(?:de|pra|para|trabalhando|estudando|por))|\bvai\s+te\s+matar\b|\bmorra\b"
    r")",
    re.IGNORECASE,
)


def e_ameaca(texto: str) -> bool:
    return bool(AMEACA.search(texto or ""))
