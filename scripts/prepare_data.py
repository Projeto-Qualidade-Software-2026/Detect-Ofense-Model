"""Passo 1: baixa HateBR + ToLD-Br e gera data/processed/{train,val,test}.csv

    python scripts/prepare_data.py
"""
import argparse
import json

import _bootstrap  # noqa: F401
from detect_ofense.data.build import build_dataset
from detect_ofense.data.download import download_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--force-download", action="store_true")
    args = ap.parse_args()

    download_all(args.config, force=args.force_download)
    stats = build_dataset(args.config)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
