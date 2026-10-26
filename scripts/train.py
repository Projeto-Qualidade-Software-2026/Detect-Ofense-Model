"""Passo 2: treina um modelo, avalia no teste e salva em artifacts/<modelo>/<versao>/

    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/neural.yaml --device cuda
    python scripts/train.py --config configs/transformer.yaml
"""
import argparse

import _bootstrap  # noqa: F401
from detect_ofense.training.train import run_training

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--policy", default="configs/policy.yaml")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], help="sobrescreve o device do config")
    ap.add_argument("--epochs", type=int, help="sobrescreve o número de épocas do config")
    args = ap.parse_args()
    run_training(args.config, args.policy, args.device, args.epochs)
