"""Testa um modelo direto no terminal, sem subir a API.

    python scripts/predict.py --model neural "você é um lixo"
    python scripts/predict.py --model baseline        (modo interativo)
"""
import argparse
import json

import _bootstrap  # noqa: F401
from detect_ofense.inference import Predictor

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="baseline")
    ap.add_argument("--version", default="latest")
    ap.add_argument("--policy", default="configs/policy.yaml")
    ap.add_argument("text", nargs="*")
    args = ap.parse_args()

    p = Predictor(args.model, args.version, args.policy)
    print(f"modelo: {p.info['name']} {p.info['version']}")
    texts = [" ".join(args.text)] if args.text else None
    while True:
        if texts is None:
            try:
                t = input("\ntexto> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not t:
                continue
            batch = [t]
        else:
            batch = texts
        for r in p.analyze(batch):
            print(json.dumps(r, indent=2, ensure_ascii=False))
        if texts is not None:
            break
