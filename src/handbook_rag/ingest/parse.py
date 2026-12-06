"""Parse the handbook PDF into section-aware chunks.

Strategy: read text line by line with PyMuPDF, detect headings
(numbered like "5.3.2 Attendance", "SECTION 5", or ALL-CAPS lines),
keep a heading stack so every chunk carries its section number,
title, breadcrumb and page range for citation.

Tune HEADING_PATTERNS after looking at the real PDF: handbook
layouts vary by edition, and this is the step that most affects
retrieval quality.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from handbook_rag.schema import Chunk

# (pattern, level-from-match) — order matters
NUMBERED = re.compile(r"^(?P<num>\d{1,2}(?:\.\d{1,2}){0,4})\.?\s+(?P<title>[A-Z][^\n]{2,120})$")
SECTION_WORD = re.compile(
    r"^(?:SECTION|ARTICLE|CHAPTER)\s+(?P<num>[0-9IVXLC]+)[.:\-\s]*(?P<title>.*)$", re.I
)
ALL_CAPS = re.compile(r"^[A-Z][A-Z0-9 ,&'()/\-]{4,80}$")


@dataclass
class Heading:
    level: int
    num: str | None
    title: str


def detect_heading(line: str) -> Heading | None:
    line = line.strip()
    if not line or len(line) > 130:
        return None
    if m := SECTION_WORD.match(line):
        return Heading(level=1, num=m["num"], title=m["title"].strip() or line)
    if m := NUMBERED.match(line):
        num = m["num"]
        # Skip things that look like list items with sentences ("1. Students must ...")
        title = m["title"].strip()
        if title.endswith(".") and len(title.split()) > 8:
            return None
        return Heading(level=num.count(".") + 1, num=num, title=title)
    if ALL_CAPS.match(line) and len(line.split()) <= 10:
        return Heading(level=1, num=None, title=line.title())
    return None


@dataclass
class _Section:
    stack: list[Heading]
    lines: list[str] = field(default_factory=list)
    page_start: int = 1
    page_end: int = 1


def iter_pages(pdf_path: Path) -> Iterator[tuple[int, str]]:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            yield i, page.get_text("text")


def sections_from_pages(pages: Iterable[tuple[int, str]]) -> list[_Section]:
    stack: list[Heading] = []
    current = _Section(stack=[])
    out: list[_Section] = []
    for page_no, text in pages:
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.isdigit():  # drop blank lines and bare page numbers
                continue
            h = detect_heading(line)
            if h:
                if current.lines:
                    out.append(current)
                stack = [s for s in stack if s.level < h.level] + [h]
                current = _Section(stack=list(stack), page_start=page_no, page_end=page_no)
                continue
            if not current.lines:
                current.page_start = page_no
            current.lines.append(line)
            current.page_end = page_no
    if current.lines:
        out.append(current)
    return out


def _windows(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):  # try to break on a sentence boundary
            cut = text.rfind(". ", start + max_chars // 2, end)
            end = cut + 1 if cut != -1 else end
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return parts


def chunk_sections(
    sections: list[_Section], max_chars: int = 1800, overlap_chars: int = 200, min_chars: int = 80
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s in sections:
        body = " ".join(s.lines)
        body = re.sub(r"\s+", " ", body).strip()
        if len(body) < min_chars:
            continue
        leaf = s.stack[-1] if s.stack else None
        breadcrumb = " > ".join(f"{h.num} {h.title}".strip() if h.num else h.title for h in s.stack)
        for piece in _windows(body, max_chars, overlap_chars):
            chunks.append(
                Chunk(
                    id=f"c{len(chunks):05d}",
                    text=piece,
                    section_id=leaf.num if leaf else None,
                    section_title=leaf.title if leaf else None,
                    breadcrumb=breadcrumb,
                    page_start=s.page_start,
                    page_end=s.page_end,
                )
            )
    return chunks


def parse_pdf(pdf_path: Path, **chunk_kwargs) -> list[Chunk]:
    return chunk_sections(sections_from_pages(iter_pages(pdf_path)), **chunk_kwargs)


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
