"""Contrato da API (o que o PHP envia e recebe)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Status = Literal["approved", "review", "blocked"]


class AnalyzeRequest(BaseModel):
    text: str = Field(..., description="Texto a analisar")
    id: str | None = Field(None, description="ID do lado do PHP (post, comentário...). Volta igual na resposta.")
    metadata: dict[str, Any] | None = Field(None, description="Livre: devolvido como veio, não é usado pelo modelo.")


class BatchItem(BaseModel):
    text: str
    id: str | None = None


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=100)


class Reason(BaseModel):
    rule: str
    score: float
    threshold: float | None
    action: Status


class ModelInfo(BaseModel):
    name: str
    version: str


class AnalyzeResponse(BaseModel):
    request_id: str
    id: str | None = None
    status: Status
    label: str = Field("NAO_OFENSIVO", description="Rótulo mais provável: NAO_OFENSIVO | OFENSIVO | DISCURSO_ODIO | SENSIVEL")
    label_scores: dict[str, float] = Field(default_factory=dict, description="Probabilidade (0-1) de cada rótulo; somam 1")
    offensive_score: float = Field(..., description="Probabilidade (0-1) de ter algum problema = 1 - P(NAO_OFENSIVO)")
    categories: dict[str, float] = Field(..., description="Probabilidade (0-1) por categoria sensível")
    reasons: list[Reason] = Field(default_factory=list, description="Regras que dispararam, da mais grave para a menos")
    model: ModelInfo
    latency_ms: float
    metadata: dict[str, Any] | None = None


class BatchResponse(BaseModel):
    request_id: str
    results: list[AnalyzeResponse]
    latency_ms: float
