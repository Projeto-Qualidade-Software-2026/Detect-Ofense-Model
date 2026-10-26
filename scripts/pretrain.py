"""Passo 2b (opcional, só nível 3): pré-treino MLM do mini-transformer.

Coloque arquivos .txt com texto em português (uma frase por linha) em data/corpus/
para o modelo aprender mais da língua. Sem corpus extra, usa só os textos de treino.

    python scripts/pretrain.py --device cuda
    python scripts/train.py --config configs/transformer.yaml --device cuda
"""
import argparse

import _bootstrap  # noqa: F401
from detect_ofense.config import load_yaml
from detect_ofense.training.pretrain import run_pretrain

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/transformer.yaml")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    if args.device:
        cfg["train"]["device"] = args.device
    if args.epochs:
        cfg["pretrain"]["epochs"] = args.epochs
    run_pretrain(cfg)
