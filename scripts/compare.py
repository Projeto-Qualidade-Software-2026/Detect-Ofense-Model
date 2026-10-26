"""Compara os modelos treinados (lê os relatórios em reports/).

    python scripts/compare.py

Colunas:
  macro-F1 real   rótulo certo entre os 4, só em dados reais (sem ToxSyn) — O NÚMERO PRINCIPAL
  macro-F1        idem, com sintéticos
  AUC / F1 s/n    visão "tem problema sim/não" (comparável com os modelos binários antigos)
  ofens. aprov.   problemático que a política aprovou (escapou)
  limpo bloq.     limpo que a política bloqueou (injusto)
"""
import json

import _bootstrap  # noqa: F401
from detect_ofense.config import REPORTS

if __name__ == "__main__":
    rows = []
    for f in sorted(REPORTS.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "test" not in r or "policy_on_test" not in r:
            continue  # sweep, etc.
        t = r["test"]
        o, pol = t["offensive"], r["policy_on_test"]
        lab = t.get("labels")
        real = t.get("labels_sem_sinteticos")
        rows.append((
            r["model"], r["version"],
            ("v2 " if "v2" in r.get("data_config", "") else "") + ("4 rótulos" if lab else "binário (antigo)"),
            real["macro_f1"] if real else "-", lab["macro_f1"] if lab else "-",
            o["roc_auc"], o["at_0.5"]["f1"],
            pol["offensive_escaped_as_approved"], pol["clean_wrongly_blocked"], r["inference_ms_per_text"],
        ))
    if not rows:
        raise SystemExit("Nenhum relatório em reports/. Treine algum modelo primeiro.")
    head = ("modelo", "versão", "esquema", "macro-F1 real", "macro-F1", "AUC s/n", "F1 s/n",
            "ofens. aprov.", "limpo bloq.", "ms/texto")
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*head))
    print(fmt.format(*["-" * w for w in widths]))
    for row in rows:
        print(fmt.format(*map(str, row)))
    print("\nCompare só dentro do mesmo esquema: binário, 4 rótulos (v1) e v2 têm rótulos de teste diferentes.")
    print("v2 = regra do palavrão sem alvo = NAO_OFENSIVO aplicada no dataset (data/moderacao_v2).")
