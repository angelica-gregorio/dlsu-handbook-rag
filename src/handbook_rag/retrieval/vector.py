"""Dense retrieval with sentence-transformers + Chroma."""

from __future__ import annotations

from pathlib import Path

from handbook_rag.schema import Chunk, RetrievedChunk


class VectorRetriever:
    def __init__(self, model_name: str, persist_dir: Path, collection: str, query_prefix: str = ""):
        import chromadb
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def index(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        existing = self.collection.get()["ids"]
        if existing:
            self.collection.delete(ids=existing)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.add(
                ids=[c.id for c in batch],
                # Prepend the breadcrumb so the embedding knows which section a chunk is from
                embeddings=self._embed([f"{c.breadcrumb}\n{c.text}" for c in batch]),
                documents=[c.text for c in batch],
                metadatas=[{"chunk": c.model_dump_json()} for c in batch],
            )

    def search(self, query: str, k: int = 20) -> list[RetrievedChunk]:
        res = self.collection.query(
            query_embeddings=self._embed([self.query_prefix + query]), n_results=k
        )
        out = []
        for meta, dist in zip(res["metadatas"][0], res["distances"][0], strict=True):
            chunk = Chunk.model_validate_json(meta["chunk"])
            out.append(RetrievedChunk(chunk=chunk, score=1.0 - float(dist), source="vector"))
        return out
