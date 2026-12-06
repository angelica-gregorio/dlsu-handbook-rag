"""Parse the handbook PDF into section-aware chunks (JSONL)."""

from collections import Counter

from handbook_rag.config import load_config, resolve
from handbook_rag.ingest.parse import parse_pdf, save_chunks

if __name__ == "__main__":
    cfg = load_config()
    pdf = resolve(cfg["handbook"]["pdf_path"])
    if not pdf.exists():
        raise SystemExit(f"{pdf} not found. Run `make download` first.")
    chunks = parse_pdf(pdf, **cfg["chunking"])
    out = resolve(cfg["handbook"]["chunks_path"])
    save_chunks(chunks, out)

    lengths = [len(c.text) for c in chunks]
    with_id = sum(c.section_id is not None for c in chunks)
    print(f"{len(chunks)} chunks -> {out}")
    print(f"avg {sum(lengths) / len(lengths):.0f} chars, max {max(lengths)}")
    print(f"{with_id}/{len(chunks)} chunks have a numbered section id")
    print("Top sections:", Counter(c.breadcrumb.split(" > ")[0] for c in chunks).most_common(8))
