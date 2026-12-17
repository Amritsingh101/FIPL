"""Hybrid retrieval: BM25 + dense vectors -> Reciprocal Rank Fusion -> cross-encoder rerank.

Flow for one query:
  1. BM25 top-K (keywords and exact error codes).
  2. FAISS top-K over bge embeddings (meaning, different wording).
  3. Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (rrf_k + rank). Duplicates merge.
  4. The merged candidates (at most K + K) are reranked by the cross-encoder; the best N are returned.

A ticket is searched as a whole, and also sentence by sentence (bounded), because a ticket
can describe two problems and each problem should be able to find its own source.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Settings
from ..ingestion.loader import Source
from ..utils.text import extract_codes, split_sentences, tokenize
from .embeddings import Embedder
from .indexer import KnowledgeIndex
from .reranker import Reranker

MIN_SEGMENT_TOKENS = 4


@dataclass
class Candidate:
    source: Source
    rrf: float
    bm25_rank: int | None = None
    bm25_score: float = 0.0
    vector_rank: int | None = None
    vector_score: float = 0.0
    rerank_logit: float = 0.0
    coverage: float = 0.0           # idf-weighted share of the query this source explains
    mass: float = 0.0
    matched: list[str] = field(default_factory=list)
    code_match: bool = False
    query_label: str = "full"

    def debug(self) -> dict:
        return {"id": self.source.id, "kind": self.source.kind, "rrf": round(self.rrf, 5),
                "bm25_rank": self.bm25_rank, "vector_rank": self.vector_rank,
                "vector_score": round(self.vector_score, 4), "rerank_logit": round(self.rerank_logit, 3),
                "coverage": round(self.coverage, 3), "code_match": self.code_match, "query": self.query_label[:60]}


@dataclass
class TicketRetrieval:
    full: list[Candidate] = field(default_factory=list)
    segments: list[tuple[str, list[Candidate]]] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    error: str | None = None


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion over several ranked lists of document indexes (rank starts at 1)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
    return fused


class HybridRetriever:
    def __init__(self, index: KnowledgeIndex, embedder: Embedder, reranker: Reranker, settings: Settings):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.settings = settings

    def search(self, query: str, query_vec=None, exclude_ids: set[str] | None = None,
               label: str = "full", top_k: int | None = None) -> list[Candidate]:
        s = self.settings
        idx = self.index
        exclude = {i for i, src in enumerate(idx.sources) if exclude_ids and src.id in exclude_ids} or None
        bm25_hits = idx.bm25.search(query, s.bm25_top_k, exclude)
        if query_vec is None:
            query_vec = self.embedder.encode_queries([query])[0]
        vec_hits = [(i, sc) for i, sc in idx.vector_search(query_vec, s.vector_top_k + len(exclude or ()))
                    if not exclude or i not in exclude][: s.vector_top_k]
        fused = rrf_fuse([[i for i, _ in bm25_hits], [i for i, _ in vec_hits]], s.rrf_k)
        if not fused:
            return []
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25_hits, 1)}
        bm25_score = dict(bm25_hits)
        vec_rank = {i: r for r, (i, _) in enumerate(vec_hits, 1)}
        vec_score = dict(vec_hits)
        q_codes = {"code:" + c.lower() for c in extract_codes(query)}
        cands: list[Candidate] = []
        for i, score in fused.items():
            cov, mass, matched = idx.bm25.coverage(query, i)
            cands.append(Candidate(
                source=idx.sources[i], rrf=score, bm25_rank=bm25_rank.get(i), bm25_score=bm25_score.get(i, 0.0),
                vector_rank=vec_rank.get(i), vector_score=vec_score.get(i, 0.0), coverage=cov, mass=mass,
                matched=matched, code_match=bool(q_codes & set(matched)), query_label=label))
        logits = self.reranker.score(query, [c.source.dense_text for c in cands])
        for c, lg in zip(cands, logits):
            c.rerank_logit = lg
        cands.sort(key=lambda c: (-c.rerank_logit, -c.rrf, c.source.id))
        return cands[: top_k or s.final_top_k]

    def retrieve_ticket(self, subject: str, description: str, attachments: str | None = None,
                        exclude_ids: set[str] | None = None) -> TicketRetrieval:
        body = " ".join(x for x in (description, attachments or "") if x)
        full_query = f"{subject}. {body}".strip()
        result = TicketRetrieval(codes=extract_codes(full_query))
        sentences = [s for s in split_sentences(full_query) if len(tokenize(s)) >= MIN_SEGMENT_TOKENS]
        sentences = sentences[: self.settings.max_segments] if len(sentences) > 1 else []
        queries = [full_query] + sentences
        vecs = self.embedder.encode_queries(queries)       # one batch for the whole ticket
        result.full = self.search(full_query, vecs[0], exclude_ids, "full")
        for sent, vec in zip(sentences, vecs[1:]):
            result.segments.append((sent, self.search(sent, vec, exclude_ids, sent)))
        return result
