"""Fuse ranked lists with Reciprocal Rank Fusion (Cormack et al., 2009)."""

from __future__ import annotations

from handbook_rag.schema import RetrievedChunk


def reciprocal_rank_fusion(
    result_lists: list[list[RetrievedChunk]], k: int = 60, top_n: int | None = None
) -> list[RetrievedChunk]:
    scores: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    for results in result_lists:
        for rank, r in enumerate(results, start=1):
            cid = r.chunk.id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(cid, r)
    ranked = sorted(scores, key=scores.get, reverse=True)[:top_n]
    return [RetrievedChunk(chunk=by_id[c].chunk, score=scores[c], source="hybrid") for c in ranked]
