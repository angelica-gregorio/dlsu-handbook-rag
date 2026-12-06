from __future__ import annotations

from pydantic import BaseModel


class Chunk(BaseModel):
    id: str
    text: str
    section_id: str | None = None  # e.g. "5.3.2"
    section_title: str | None = None  # e.g. "Attendance"
    breadcrumb: str = ""  # e.g. "Section 5 > 5.3 Academic Policies > 5.3.2 Attendance"
    page_start: int
    page_end: int

    @property
    def citation(self) -> str:
        label = self.section_id or self.section_title or "Handbook"
        if self.section_id and self.section_title:
            label = f"{self.section_id} {self.section_title}"
        pages = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"pp. {self.page_start}-{self.page_end}"
        )
        return f"{label} ({pages})"


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    source: str  # "vector" | "bm25" | "hybrid" | "rerank"


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[str]
    contexts: list[RetrievedChunk]
    grounded: bool  # False when the model said the answer is not in the handbook
