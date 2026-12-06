from __future__ import annotations

from handbook_rag.schema import RetrievedChunk

NOT_FOUND = "I couldn't find this in the DLSU student handbook."

SYSTEM_PROMPT = f"""You answer questions from De La Salle University students using ONLY the \
handbook excerpts provided.

Rules:
- Use only facts stated in the excerpts. Do not use outside knowledge.
- Cite every claim with the excerpt label in square brackets, e.g. [1] or [2][3].
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be concise: a direct answer first, then supporting detail if needed.
- Quote exact numbers, deadlines and penalties as written."""


def format_context(contexts: list[RetrievedChunk]) -> str:
    blocks = []
    for i, r in enumerate(contexts, start=1):
        blocks.append(f"[{i}] {r.chunk.citation}\n{r.chunk.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, contexts: list[RetrievedChunk]) -> list[dict]:
    user = f"Handbook excerpts:\n\n{format_context(contexts)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
