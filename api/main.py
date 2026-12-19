"""FastAPI backend.  Run: uvicorn api.main:app --reload"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from handbook_rag.config import ROOT
from handbook_rag.pipeline import RAGPipeline

app = FastAPI(title="DLSU Handbook Assistant", version="0.1.0")

# Browser front ends (e.g. Animo Planner) call /ask directly, so allow their origins.
# Comma-separated list; defaults cover local Vite dev and preview servers.
load_dotenv(ROOT / ".env")
_origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:4173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@lru_cache
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class Source(BaseModel):
    citation: str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[str]
    grounded: bool
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    ans = get_pipeline().answer(req.question)
    return AskResponse(
        answer=ans.answer,
        citations=ans.citations,
        grounded=ans.grounded,
        sources=[
            Source(citation=r.chunk.citation, text=r.chunk.text, score=r.score)
            for r in ans.contexts
        ],
    )
