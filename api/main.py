"""FastAPI backend.  Run: uvicorn api.main:app --reload"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from handbook_rag.pipeline import RAGPipeline

app = FastAPI(title="DLSU Handbook Assistant", version="0.1.0")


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
