"""Sobe a API para o PHP consumir.

    python scripts/serve.py                     # usa o .env
    python scripts/serve.py --model baseline --port 8000
"""
import argparse
import logging
import os

import _bootstrap  # noqa: F401

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", help="sobrescreve DETECT_MODEL")
    ap.add_argument("--version", help="sobrescreve DETECT_MODEL_VERSION")
    args = ap.parse_args()
    if args.model:
        os.environ["DETECT_MODEL"] = args.model
    if args.version:
        os.environ["DETECT_MODEL_VERSION"] = args.version

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    import uvicorn

    from detect_ofense.api.app import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port)
