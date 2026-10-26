"""API HTTP que o projeto PHP consome.

Rodar:  python scripts/serve.py            (ou: uvicorn detect_ofense.api.app:app --port 8000)
Docs:   http://localhost:8000/docs          (Swagger gerado automaticamente)
"""
from __future__ import annotations

import logging
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status

from ..config import load_env_file
from ..inference import Predictor
from .schemas import AnalyzeRequest, AnalyzeResponse, BatchRequest, BatchResponse, ModelInfo

log = logging.getLogger("detect_ofense.api")


def _settings() -> dict:
    load_env_file()
    return {
        "api_key": os.environ.get("DETECT_API_KEY", ""),
        "model": os.environ.get("DETECT_MODEL", "baseline"),
        "version": os.environ.get("DETECT_MODEL_VERSION", "latest"),
        "policy": os.environ.get("DETECT_POLICY", "configs/policy.yaml"),
        "max_chars": int(os.environ.get("DETECT_MAX_CHARS", "5000")),
        "device": os.environ.get("DETECT_DEVICE", "cpu"),
    }


def create_app(predictor: Predictor | None = None, settings: dict | None = None) -> FastAPI:
    cfg = settings or _settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.predictor is None:
            app.state.predictor = Predictor(cfg["model"], cfg["version"], cfg["policy"], cfg["device"])
        info = app.state.predictor.info
        log.info("modelo carregado: %s %s", info["name"], info["version"])
        # Aquece o modelo e as regras: a 1ª análise leva ~5 s (o cliente PHP espera 2 s e liberaria o texto).
        # Como isto roda antes do servidor aceitar conexões, o healthcheck só fica ok depois do aquecimento.
        t0 = time.perf_counter()
        app.state.predictor.analyze(["aquecimento do modelo", "vou te matar", "bom dia, turma"])
        log.info("modelo aquecido em %.0f ms", (time.perf_counter() - t0) * 1000)
        if not cfg["api_key"]:
            log.warning("DETECT_API_KEY vazio: API SEM autenticação (ok só em desenvolvimento)")
        yield

    app = FastAPI(title="Detect Ofense API", version="1.0", lifespan=lifespan)
    app.state.predictor = predictor

    def require_key(x_api_key: str | None = Header(default=None)) -> None:
        if cfg["api_key"] and not (x_api_key and secrets.compare_digest(x_api_key, cfg["api_key"])):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "X-API-Key inválida ou ausente")

    def get_predictor(request: Request) -> Predictor:
        p = request.app.state.predictor
        if p is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "modelo ainda não carregado")
        return p

    def check_len(text: str) -> None:
        if len(text) > cfg["max_chars"]:
            raise HTTPException(413, f"texto acima de {cfg['max_chars']} caracteres")

    def to_response(raw: dict, pred: Predictor, req_id: str, ext_id, ms: float, metadata=None) -> AnalyzeResponse:
        info = pred.info
        return AnalyzeResponse(
            request_id=req_id, id=ext_id, model=ModelInfo(name=info["name"], version=info["version"]),
            latency_ms=round(ms, 2), metadata=metadata, **raw,
        )

    @app.get("/health")
    def health(request: Request):
        p = request.app.state.predictor
        return {"status": "ok" if p else "loading", "model": p.info if p else None}

    @app.post("/v1/analyze", response_model=AnalyzeResponse, dependencies=[Depends(require_key)])
    def analyze(body: AnalyzeRequest, pred: Predictor = Depends(get_predictor)):
        check_len(body.text)
        t0 = time.perf_counter()
        raw = pred.analyze([body.text])[0]
        ms = (time.perf_counter() - t0) * 1000
        req_id = uuid.uuid4().hex
        # loga só metadados — nunca o texto do usuário
        log.info(
            "req=%s id=%s status=%s label=%s score=%.3f %.1fms",
            req_id, body.id, raw["status"], raw.get("label"), raw["offensive_score"], ms,
        )
        return to_response(raw, pred, req_id, body.id, ms, body.metadata)

    @app.post("/v1/analyze/batch", response_model=BatchResponse, dependencies=[Depends(require_key)])
    def analyze_batch(body: BatchRequest, pred: Predictor = Depends(get_predictor)):
        for it in body.items:
            check_len(it.text)
        t0 = time.perf_counter()
        raws = pred.analyze([it.text for it in body.items])
        ms = (time.perf_counter() - t0) * 1000
        req_id = uuid.uuid4().hex
        results = [to_response(r, pred, f"{req_id}-{i}", it.id, ms / len(raws)) for i, (r, it) in enumerate(zip(raws, body.items))]
        log.info("req=%s batch=%d %.1fms", req_id, len(raws), ms)
        return BatchResponse(request_id=req_id, results=results, latency_ms=round(ms, 2))

    @app.post("/v1/admin/reload-policy", dependencies=[Depends(require_key)])
    def reload_policy(pred: Predictor = Depends(get_predictor)):
        """Relê configs/policy.yaml sem reiniciar a API."""
        pred.reload_policy()
        return {"status": "ok"}

    return app


# instância usada pelo uvicorn: `uvicorn detect_ofense.api.app:app`
app = create_app()
