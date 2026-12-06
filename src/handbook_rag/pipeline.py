"""End-to-end RAG pipeline: retrieve -> (fuse) -> (rerank) -> generate with citations."""

from __future__ import annotations

import re
from typing import Any

from handbook_rag.config import load_config, resolve
from handbook_rag.generation.prompts import NOT_FOUND, build_messages
from handbook_rag.ingest.parse import load_chunks
from handbook_rag.retrieval.bm25 import BM25Retriever
from handbook_rag.retrieval.hybrid import reciprocal_rank_fusion
from handbook_rag.schema import Answer, RetrievedChunk

_CITE = re.compile(r"\[(\d+)\]")


class RAGPipeline:
    def __init__(self, cfg: dict[str, Any] | None = None, load_llm: bool = True):
        self.cfg = cfg or load_config()
        r = self.cfg["retrieval"]
        self.mode = r["mode"]
        chunks = load_chunks(resolve(self.cfg["handbook"]["chunks_path"]))

        self.bm25 = BM25Retriever(chunks) if self.mode in ("bm25", "hybrid") else None
        self.vector = None
        if self.mode in ("vector", "hybrid"):
            from handbook_rag.retrieval.vector import VectorRetriever

            e, vs = self.cfg["embedding"], self.cfg["vector_store"]
            self.vector = VectorRetriever(
                e["model"], resolve(vs["persist_dir"]), vs["collection"], e.get("query_prefix", "")
            )

        self.reranker = None
        if r.get("rerank", {}).get("enabled"):
            from handbook_rag.retrieval.rerank import Reranker

            self.reranker = Reranker(r["rerank"]["model"])

        self.llm = None
        if load_llm:
            from handbook_rag.generation.llm import LLM

            g = self.cfg["generation"]
            self.llm = LLM(
                g["base_url"], g["api_key"], g["model"], g["temperature"], g["max_tokens"]
            )

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        r = self.cfg["retrieval"]
        lists = []
        if self.vector:
            lists.append(self.vector.search(question, r["top_k_vector"]))
        if self.bm25:
            lists.append(self.bm25.search(question, r["top_k_bm25"]))

        if len(lists) == 1:
            candidates = lists[0]
        else:
            candidates = reciprocal_rank_fusion(lists, k=r["rrf_k"])

        if self.reranker:
            pool = candidates[: r["rerank"]["top_n"]]
            return self.reranker.rerank(question, pool, r["final_k"])
        return candidates[: r["final_k"]]

    def answer(self, question: str) -> Answer:
        contexts = self.retrieve(question)
        if not contexts:
            return Answer(
                question=question, answer=NOT_FOUND, citations=[], contexts=[], grounded=False
            )
        if self.llm is None:
            raise RuntimeError("Pipeline was created with load_llm=False")

        text = self.llm.chat(build_messages(question, contexts))
        grounded = NOT_FOUND.lower() not in text.lower()
        cited = sorted({int(n) for n in _CITE.findall(text) if 0 < int(n) <= len(contexts)})
        citations = [contexts[i - 1].chunk.citation for i in cited] if grounded else []
        return Answer(
            question=question,
            answer=text,
            citations=citations,
            contexts=contexts,
            grounded=grounded,
        )
