from handbook_rag.retrieval.bm25 import BM25Retriever
from handbook_rag.retrieval.hybrid import reciprocal_rank_fusion
from handbook_rag.schema import Chunk, RetrievedChunk


def make(cid: str, text: str) -> Chunk:
    return Chunk(id=cid, text=text, page_start=1, page_end=1)


CHUNKS = [
    make("a", "Students may incur absences up to 20 percent of class hours."),
    make("b", "Cheating during examinations is a major offense."),
    make("c", "Leave of absence forms are filed at the Office of the Registrar."),
]


def test_bm25_finds_keyword_match():
    res = BM25Retriever(CHUNKS).search("major offense cheating", k=2)
    assert res[0].chunk.id == "b"


def test_rrf_rewards_agreement():
    def rc(cid):
        return RetrievedChunk(chunk=make(cid, cid), score=0, source="x")

    fused = reciprocal_rank_fusion([[rc("a"), rc("b"), rc("c")], [rc("b"), rc("c"), rc("a")]])
    assert fused[0].chunk.id == "b"
    assert len(fused) == 3
