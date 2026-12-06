"""Cross-encoder reranking: slower but much more precise than bi-encoder similarity."""

from __future__ import annotations

from handbook_rag.schema import RetrievedChunk


class Reranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda x: x[1], reverse=True)
        return [
            RetrievedChunk(chunk=c.chunk, score=float(s), source="rerank")
            for c, s in ranked[:top_k]
        ]
