"""Regra do Pedro (23/out/2026): mencionar genitália ou ato sexual = SENSIVEL, mesmo em piada ou pergunta
("eu amo xota", "em chuva de piroca...", "se eu mandar foto da rola aqui no grupo").

Prioridade: DISCURSO_ODIO continua ódio (ódio com termo sexual é ódio).
NÃO conta: palavrão de xingamento ("vai tomar no cu", "pau no cu", "caralho", "porra", "fudendo com"),
"é pica" (= é foda) e "gozar com a cara" (= zoar).

Usado por scripts/build_moderacao.py --regra-sensivel (treino + validação) e para atualizar a régua limpa.
"""
from __future__ import annotations

import re

TERMOS = [
    r"x+o+x?o*t+a+", r"xoxota\w*", r"bu?o?cet\w*", r"bct", r"piroc\w*", r"pirok\w*", r"piroq\w*", r"p[êe]nis",
    r"vagina\w*", r"clit[óo]ris", r"grelo", r"perereca", r"pepeka", r"ppk", r"priquito", r"periquita", r"xereca",
    r"xana", r"piru\b", r"pinto (duro|grande|pequeno|mole)", r"rol[aã]o", r"rolas\b",
    r"rola (dura|grande|grossa|pequena|na boca|no cu)",
    r"(da|na|uma|minha|sua|tua|essa|toma|tomar|chupa|chupar|senta na|sentar na|mamar|mama|foto da) rola\b",
    r"(meu|seu|teu|chupa|chupar|mamar|mama|senta no|sentar no|foto do) pau\b(?! no cu)", r"pau duro", r"pauzudo",
    r"pauz[ãa]o", r"punhet\w*", r"siriric\w*", r"boquete", r"gozar (na|no|dentro|gostoso|muito)", r"gozei",
    r"gozou (na|no|dentro)", r"anal\b", r"cuzinho", r"dar o cu", r"d[áa] o cu", r"comer (o|seu|teu|meu) cu",
    r"foto d[oa] (seu|teu|meu|minha|sua|tua) (cu|bunda|peito|peitos|bct)", r"tes[ãa]o", r"transar", r"transando", r"transei", r"foder (ela|ele|gostoso)",
    r"(fa[zç]\w*|fez|fizeram|fazer) sexo", r"sexo (com|anal|oral|gostoso)", r"comedor de mulher", r"comem mulher",
    r"boa de cama", r"nudes?\b", r"peitos? de fora", r"chupar? (meu|minha|seu|sua)", r"meter (nela|nele|gostoso|com força)",
]
RX = re.compile(r"\b(?:" + "|".join(TERMOS) + r")", re.IGNORECASE)


def e_sensivel(texto: str) -> bool:
    return bool(RX.search(texto or ""))


def aplica(rotulos, textos):
    """Retorna os rótulos com a regra aplicada: NAO_OFENSIVO/OFENSIVO que citam genitália/sexo viram SENSIVEL."""
    return [("SENSIVEL" if r in ("NAO_OFENSIVO", "OFENSIVO") and e_sensivel(t) else r) for r, t in zip(rotulos, textos)]
