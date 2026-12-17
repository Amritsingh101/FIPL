"""Look at retrieval score distributions using ONLY the knowledge base (no practice tickets).

Positive probes: a past ticket's own text (should find itself), a note bullet's problem phrase
(should find that bullet).
Negative probes: the same queries with the source they came from removed. The best remaining
source is usually a neighbour on a different problem, which is what "no good answer in the
data" looks like. The printed percentiles justify the thresholds in solution/pipeline/evidence.py.

Run: python scripts/calibrate_retrieval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solution.config import Settings, resolve  # noqa: E402
from solution.retrieval import Embedder, HybridRetriever, Reranker, build_index  # noqa: E402


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def summary(name: str, rows: list[tuple[float, float, bool]]) -> None:
    lg = [r[0] for r in rows]
    cv = [r[1] for r in rows]
    print(f"{name:34} n={len(rows):3} logit p10/p50/p90 = {pct(lg, .1):6.2f} {pct(lg, .5):6.2f} {pct(lg, .9):6.2f}"
          f" | coverage p10/p50/p90 = {pct(cv, .1):.2f} {pct(cv, .5):.2f} {pct(cv, .9):.2f}")


def main() -> None:
    s = Settings()
    s.index_dir = "storage/calibration_tmp"
    emb, rer = Embedder(s.embedding_model), Reranker(s.rerank_model)
    index = build_index(s, emb, save=False)
    retr = HybridRetriever(index, emb, rer, s)
    raw = {r["ticket_id"]: r for r in json.loads(resolve("data/tickets/past_tickets.json").read_text(encoding="utf-8"))}

    pos_t, neg_t, pos_n, neg_n = [], [], [], []
    for tid, r in raw.items():
        q = f"{r['subject']}. {r['description']}"
        top = retr.search(q)
        if top and top[0].source.id == tid:
            pos_t.append((top[0].rerank_logit, top[0].coverage, top[0].code_match))
        other = retr.search(q, exclude_ids={tid})
        if other:
            neg_t.append((other[0].rerank_logit, other[0].coverage, other[0].code_match))
    for src in index.sources:
        if src.source_type != "module_note" or ":" not in src.symptom_text:
            continue
        q = src.symptom_text.split(":", 1)[0]
        top = retr.search(q)
        if top and top[0].source.id == src.id:
            pos_n.append((top[0].rerank_logit, top[0].coverage, top[0].code_match))
        other = retr.search(q, exclude_ids={src.id})
        if other:
            neg_n.append((other[0].rerank_logit, other[0].coverage, other[0].code_match))

    summary("positive: ticket finds itself", pos_t)
    summary("negative: ticket, itself removed", neg_t)
    summary("positive: note bullet finds itself", pos_n)
    summary("negative: bullet, itself removed", neg_n)
    unrelated = ["what is the weather like in paris today", "recipe for chocolate cake with eggs",
                 "football match result yesterday evening"]
    rows = []
    for q in unrelated:
        c = retr.search(q)
        rows.append((c[0].rerank_logit, c[0].coverage, False))
    summary("negative: unrelated text", rows)


if __name__ == "__main__":
    main()
