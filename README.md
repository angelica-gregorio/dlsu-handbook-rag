# DLSU Handbook Assistant

A retrieval-augmented question-answering assistant for the **De La Salle University student handbook**.
Ask about attendance, grading, leaves of absence, or discipline, and get an answer grounded in the
handbook text, with the section and page it came from. If the handbook doesn't cover it, the
assistant says so instead of guessing.

> Unofficial student project. Not affiliated with or endorsed by De La Salle University.
> Always confirm with the official handbook.

![status](https://img.shields.io/badge/status-in%20progress-yellow) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

## Why this project

Student handbooks are long, dense PDFs, and the questions students actually ask ("how many
absences before I fail?") are buried across several sections. This project explores how far a
carefully built and **measured** RAG pipeline can go on a real document, and which design choices
actually matter.

## Architecture

```mermaid
flowchart LR
    A[Handbook PDF] -->|PyMuPDF| B[Section-aware parser]
    B --> C[(Chunks + section ids, pages)]
    C -->|bge-small| D[(Chroma vector index)]
    C --> E[(BM25 index)]
    Q[Question] --> D & E
    D --> F[Reciprocal Rank Fusion]
    E --> F
    F --> G[Cross-encoder reranker]
    G --> H[LLM: answer only from excerpts, cite sections]
    H --> I[Answer + citations]
    I --> J[FastAPI / Streamlit]
```

| Stage | Choice | Why |
|---|---|---|
| Parsing | PyMuPDF + heading detection | Chunks follow the handbook's own sections, so every answer can cite e.g. *5.3 Attendance (p. 41)* |
| Embeddings | `BAAI/bge-small-en-v1.5` | Free, runs on CPU, strong on retrieval benchmarks |
| Vector store | Chroma | Zero-ops, persists to disk |
| Keyword search | BM25 | Catches exact policy terms ("major offense", "LOA") embeddings can miss |
| Fusion | Reciprocal Rank Fusion | Simple, parameter-light way to combine rankers |
| Reranking | `BAAI/bge-reranker-base` | Cross-encoder precision on the top 20 candidates |
| Generation | Any OpenAI-compatible LLM | Swap Ollama / Groq / OpenAI through `.env` |

Every knob lives in [`configs/default.yaml`](configs/default.yaml), so evaluation can compare variants.

## Evaluation

The eval set ([`eval/questions.jsonl`](eval/questions.jsonl)) contains real student questions with
reference answers and the handbook section that answers them, plus out-of-scope questions to test
refusal.

| Metric | What it measures |
|---|---|
| Hit@k | Does the right section appear in the top *k* retrieved chunks? |
| MRR | How high does it rank? |
| Faithfulness (RAGAS) | Is every claim in the answer supported by retrieved text? |
| Answer relevancy (RAGAS) | Does the answer address the question? |
| Refusal accuracy | Does it say "not in the handbook" for out-of-scope questions? |

### Results

_Coming soon._ Comparison of `bm25`, `vector`, `hybrid`, and `hybrid+rerank`:

| Config | Hit@5 | MRR | Faithfulness | Refusal acc. |
|---|---|---|---|---|
| bm25 | – | – | – | – |
| vector | – | – | – | – |
| hybrid | – | – | – | – |
| hybrid + rerank | – | – | – | – |

## Quickstart

```bash
git clone https://github.com/angelica-gregorio/dlsu-handbook-rag.git
cd dlsu-handbook-rag
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env          # pick an LLM provider (Ollama works offline and free)

make download                 # fetch the handbook PDF into data/raw/ (not committed)
make ingest                   # parse into section-aware chunks
make index                    # embed into Chroma

make ask Q="How many absences are allowed before I fail a course?"
make app                      # Streamlit demo at http://localhost:8501
make api                      # FastAPI at http://localhost:8000/docs
# Set CORS_ORIGINS in .env so browser apps such as Animo Planner can call /ask
make eval                     # retrieval metrics across configs
```

If the download URL changes, place the PDF at `data/raw/student-handbook.pdf` manually.

## Project structure

```
configs/            pipeline configuration (YAML)
src/handbook_rag/
  ingest/           download + section-aware PDF parsing
  retrieval/        BM25, vector (Chroma), RRF fusion, reranker
  generation/       grounded prompt + OpenAI-compatible LLM client
  pipeline.py       retrieve -> fuse -> rerank -> generate
api/                FastAPI backend
app/                Streamlit demo
eval/               question set + evaluation runner
scripts/            CLI entry points
tests/              unit tests (run without models or network)
```

## Roadmap

- [x] Project scaffold, section-aware parser, hybrid retrieval, grounded generation
- [ ] Inspect the real PDF and tune heading detection
- [ ] Write 50 to 100 evaluation questions with reference answers
- [ ] Run the config comparison and fill in the results table
- [ ] Deploy the Streamlit demo to Hugging Face Spaces
- [ ] Stretch: query rewriting, Filipino/Taglish questions, answer streaming

## Lessons learned

_To be written as the project progresses._

## License

Code is MIT licensed. The handbook itself belongs to De La Salle University and is not
redistributed in this repository.
