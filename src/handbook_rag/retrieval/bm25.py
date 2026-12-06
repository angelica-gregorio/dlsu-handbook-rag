"""Keyword retrieval. Catches exact terms (e.g. "Major Offense", "LOA") that embeddings can miss."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from handbook_rag.schema import Chunk, RetrievedChunk

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        # Index the breadcrumb too so section titles are searchable
        self.bm25 = BM25Okapi([tokenize(f"{c.breadcrumb} {c.text}") for c in chunks])

    def search(self, query: str, k: int = 20) -> list[RetrievedChunk]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), source="bm25")
            for i in ranked
        ]
