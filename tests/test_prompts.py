from handbook_rag.generation.prompts import NOT_FOUND, build_messages
from handbook_rag.schema import Chunk, RetrievedChunk


def test_prompt_includes_labeled_context_and_refusal_rule():
    c = Chunk(
        id="x",
        text="IDs must be worn.",
        section_id="7.1",
        section_title="ID Policy",
        page_start=4,
        page_end=4,
    )
    msgs = build_messages("Do I need an ID?", [RetrievedChunk(chunk=c, score=1, source="bm25")])
    assert NOT_FOUND in msgs[0]["content"]
    assert "[1] 7.1 ID Policy (p. 4)" in msgs[1]["content"]
