"""Keyword search with rank-bm25.

Error codes (FIN-AP-217), versions (9.2.6) and hotfix ids survive tokenisation as single
tokens, so a code in a ticket matches the same code in a past ticket exactly.
The index also provides `coverage`, the idf-weighted share of a query that one source
explains. It is used as the "evidence coverage" input of the confidence score, because
raw BM25 scores cannot be compared between queries of different length.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from rank_bm25 import BM25Okapi

from ..ingestion.loader import Source
from ..utils.text import tokenize

COVERAGE_PRIOR = 4.0          # fixed idf mass added to the denominator so very short queries cannot "explain everything"
ANSWER_MEMBERSHIP = 0.6       # a query word found only in the cause/solution text explains 60% of its idf


def source_tokens(src: Source) -> list[str]:
    """Search tokens of a source: symptom words twice (what the client would write), answer words once."""
    symptom = tokenize(src.symptom_text + " " + " ".join(src.error_codes))
    return symptom + symptom + tokenize(src.answer_text)


class BM25Index:
    def __init__(self, corpus_tokens: list[list[str]], symptom_sets: list[set[str]] | None = None):
        self.corpus_tokens = corpus_tokens
        self.symptom_sets = symptom_sets or [set(t) for t in corpus_tokens]
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
        n = len(corpus_tokens)
        df: Counter = Counter()
        for toks in corpus_tokens:
            df.update(set(toks))
        self.n_docs = n
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.max_idf = max(self.idf.values()) if self.idf else 1.0

    @classmethod
    def from_sources(cls, sources: list[Source]) -> "BM25Index":
        corpus = [source_tokens(s) for s in sources]
        symptoms = [set(tokenize(s.symptom_text + " " + " ".join(s.error_codes))) for s in sources]
        return cls(corpus, symptoms)

    def idf_of(self, term: str) -> float:
        # A word that nothing in the knowledge base contains is treated as fairly informative.
        return self.idf.get(term, 0.6 * self.max_idf)

    def search(self, query: str, k: int, exclude: set[int] | None = None) -> list[tuple[int, float]]:
        """Return (doc index, score) for the best k documents with a positive score."""
        q = list(dict.fromkeys(tokenize(query)))
        if not q or self._bm25 is None:
            return []
        scores = np.asarray(self._bm25.get_scores(q))
        order = np.argsort(-scores, kind="stable")
        out: list[tuple[int, float]] = []
        for i in order:
            if exclude and int(i) in exclude:
                continue
            if scores[i] <= 0:
                break
            out.append((int(i), float(scores[i])))
            if len(out) >= k:
                break
        return out

    def coverage(self, query: str, doc_index: int) -> tuple[float, float, list[str]]:
        """(coverage 0..1, explained idf mass, matched terms) of one document for one query."""
        q = list(dict.fromkeys(tokenize(query)))
        if not q:
            return 0.0, 0.0, []
        doc_terms = set(self.corpus_tokens[doc_index])
        sym = self.symptom_sets[doc_index]
        total = sum(self.idf_of(t) for t in q)
        explained = 0.0
        matched: list[str] = []
        for t in q:
            if t in doc_terms:
                explained += self.idf_of(t) * (1.0 if t in sym else ANSWER_MEMBERSHIP)
                matched.append(t)
        return explained / (total + COVERAGE_PRIOR), explained, matched
