"""Evaluate retrieval (hit@k, MRR) and generation (RAGAS) across pipeline configs.

  python eval/run_eval.py                    # retrieval metrics for all configs
  python eval/run_eval.py --generate --ragas # also generate answers and score with RAGAS

Writes eval/results/<timestamp>.md with a comparison table.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from handbook_rag.config import load_config
from handbook_rag.pipeline import RAGPipeline

HERE = Path(__file__).parent

# Configurations to compare. Each is a patch over configs/default.yaml.
VARIANTS = {
    "bm25": {"retrieval": {"mode": "bm25", "rerank": {"enabled": False}}},
    "vector": {"retrieval": {"mode": "vector", "rerank": {"enabled": False}}},
    "hybrid": {"retrieval": {"mode": "hybrid", "rerank": {"enabled": False}}},
    "hybrid+rerank": {"retrieval": {"mode": "hybrid", "rerank": {"enabled": True}}},
}


def deep_update(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        out[k] = deep_update(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def load_questions(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if not str(r["ground_truth"]).startswith("TODO")]


def section_match(retrieved_id: str | None, gold: str) -> bool:
    return bool(retrieved_id) and (retrieved_id == gold or retrieved_id.startswith(gold + "."))


def retrieval_metrics(pipe: RAGPipeline, questions: list[dict]) -> dict:
    answerable = [q for q in questions if q.get("answerable", True) and q.get("section_id")]
    hits, rr = 0, 0.0
    for q in answerable:
        ids = [r.chunk.section_id for r in pipe.retrieve(q["question"])]
        rank = next((i for i, s in enumerate(ids, 1) if section_match(s, q["section_id"])), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
    n = max(len(answerable), 1)
    return {"n": len(answerable), "hit@k": hits / n, "mrr": rr / n}


def generation_metrics(pipe: RAGPipeline, questions: list[dict], use_ragas: bool) -> dict:
    rows, refusals_ok = [], 0
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    for q in questions:
        ans = pipe.answer(q["question"])
        if not q.get("answerable", True):
            refusals_ok += not ans.grounded
        rows.append(
            {
                "user_input": q["question"],
                "response": ans.answer,
                "retrieved_contexts": [r.chunk.text for r in ans.contexts],
                "reference": q["ground_truth"],
            }
        )
    out = {"refusal_acc": refusals_ok / max(len(unanswerable), 1)}
    if use_ragas:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy

        # RAGAS needs a judge LLM; by default it uses OPENAI_API_KEY. See ragas docs to swap.
        res = evaluate(
            EvaluationDataset.from_list(rows),
            metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall()],
        )
        out.update({k: float(v) for k, v in res._repr_dict.items()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=HERE / "questions.jsonl", type=Path)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--generate", action="store_true", help="also generate answers")
    ap.add_argument("--ragas", action="store_true", help="score answers with RAGAS")
    args = ap.parse_args()

    questions = load_questions(args.questions)
    if not questions:
        raise SystemExit("No filled-in questions yet. Replace the TODO ground truths first.")

    base = load_config()
    table = []
    for name in args.variants:
        pipe = RAGPipeline(deep_update(base, VARIANTS[name]), load_llm=args.generate)
        row = {"config": name, **retrieval_metrics(pipe, questions)}
        if args.generate:
            row.update(generation_metrics(pipe, questions, args.ragas))
        table.append(row)
        print(row)

    cols = list(dict.fromkeys(k for r in table for k in r))
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table:
        cells = [f"{v:.3f}" if isinstance(v := r.get(c, ""), float) else str(v) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nSaved to {out}")


if __name__ == "__main__":
    main()
