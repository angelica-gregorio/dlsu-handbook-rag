"""Embed chunks and write them to the Chroma collection."""

from handbook_rag.config import load_config, resolve
from handbook_rag.ingest.parse import load_chunks
from handbook_rag.retrieval.vector import VectorRetriever

if __name__ == "__main__":
    cfg = load_config()
    chunks = load_chunks(resolve(cfg["handbook"]["chunks_path"]))
    e, vs = cfg["embedding"], cfg["vector_store"]
    retriever = VectorRetriever(e["model"], resolve(vs["persist_dir"]), vs["collection"])
    retriever.index(chunks)
    print(f"Indexed {len(chunks)} chunks into '{vs['collection']}' at {vs['persist_dir']}/")
