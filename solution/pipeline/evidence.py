"""Turn retrieval candidates into evidence: which sources may be used, and how strong are they.

Thresholds (derived from knowledge-base-only probes, see scripts/calibrate_retrieval.py):
  * A source finding itself scores a cross-encoder logit of about 9 to 10.
  * The best *other* source for a past ticket (its own record removed) has a median logit of about -3 to 0;
    its 90th percentile (5 to 7) is made of genuine sibling tickets about the same fault.
  * Unrelated text scores about -11.
  RELEVANT_LOGIT = 2 sits above the median of "best other source" and below the genuine siblings.
  These are starting values that are used and reported honestly, not claimed to be calibrated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..retrieval.hybrid import Candidate, TicketRetrieval
from ..retrieval.indexer import KnowledgeIndex
from ..utils.text import tokenize

RELEVANT_LOGIT = 2.0          # cross-encoder logit needed for a source to count as relevant
RELEVANT_COVERAGE = 0.25      # share of the ticket's (idf-weighted) words the source must explain
SEGMENT_COVERAGE = 0.40       # a single sentence explains "everything" more easily, so it needs more
CODE_MATCH_MIN_LOGIT = -1.0   # an exact error-code match is strong evidence unless the cross-encoder strongly disagrees
LOGIT_FLOOR, LOGIT_CEIL = -2.0, 9.0     # mapping of a logit to 0..1 relevance (negative-median .. exact match)
EXPLAINED_SHARE = 0.5         # a sentence is "already explained" if half its words occur in the primary source


def relevance_from_logit(logit: float) -> float:
    return max(0.0, min(1.0, (logit - LOGIT_FLOOR) / (LOGIT_CEIL - LOGIT_FLOOR)))


@dataclass
class Evidence:
    primary: Candidate | None = None
    secondary: list[Candidate] = field(default_factory=list)
    pool: list[Candidate] = field(default_factory=list)          # every distinct candidate, best first
    answer_found: bool = False
    relevance: float = 0.0                                       # 0..1 strength of the primary source
    union_coverage: float = 0.0                                  # share of ticket words explained by used sources
    kb_out_of_scope: bool = False
    known_code: bool = False
    contradiction: bool = False

    @property
    def used(self) -> list[Candidate]:
        return ([self.primary] if self.primary else []) + self.secondary

    @property
    def dev_used(self) -> list[Candidate]:
        return [c for c in self.used if c.source.kind == "developer"]


def _is_relevant(c: Candidate, segment: bool) -> bool:
    if c.code_match and c.rerank_logit >= CODE_MATCH_MIN_LOGIT and c.coverage >= RELEVANT_COVERAGE:
        return True
    cov_min = SEGMENT_COVERAGE if segment else RELEVANT_COVERAGE
    return c.rerank_logit >= RELEVANT_LOGIT and c.coverage >= cov_min


def _merge_pool(retrieval: TicketRetrieval) -> tuple[list[Candidate], dict[str, bool]]:
    """Best candidate per source over the whole-ticket and sentence searches."""
    best: dict[str, Candidate] = {}
    is_segment: dict[str, bool] = {}
    code_hit: dict[str, bool] = {}
    for c in retrieval.full:
        best[c.source.id] = c
        is_segment[c.source.id] = False
        code_hit[c.source.id] = c.code_match
    for _, cands in retrieval.segments:
        for c in cands:
            code_hit[c.source.id] = code_hit.get(c.source.id, False) or c.code_match
            prev = best.get(c.source.id)
            seg_ok = _is_relevant(c, True)
            prev_ok = prev is not None and _is_relevant(prev, is_segment[c.source.id])
            if prev is None or (seg_ok and not prev_ok) or (seg_ok == prev_ok and c.rerank_logit > prev.rerank_logit):
                best[c.source.id] = c
                is_segment[c.source.id] = True
    for sid, c in best.items():
        c.code_match = code_hit.get(sid, False)
    pool = sorted(best.values(), key=lambda c: (-c.rerank_logit, c.source.id))
    return pool, is_segment


def select_evidence(retrieval: TicketRetrieval, index: KnowledgeIndex, ticket_text: str) -> Evidence:
    ev = Evidence()
    pool, is_segment = _merge_pool(retrieval)
    ev.pool = pool
    ev.known_code = any(code in s.error_codes for code in retrieval.codes for s in index.sources)
    relevant = [c for c in pool if _is_relevant(c, is_segment[c.source.id])]
    answer_pool = [c for c in relevant if c.source.kind != "out_of_scope"]
    oos = [c for c in relevant if c.source.kind == "out_of_scope"]
    ev.kb_out_of_scope = bool(oos) and (not answer_pool or oos[0].rerank_logit > answer_pool[0].rerank_logit)

    if not answer_pool:
        return ev
    full_ids = {c.source.id for c in retrieval.full}
    primary_choices = [c for c in answer_pool if c.source.id in full_ids] or answer_pool
    ev.primary = primary_choices[0]
    ev.answer_found = True
    ev.relevance = relevance_from_logit(ev.primary.rerank_logit)
    ev.secondary = _secondary_sources(ev.primary, answer_pool, retrieval, index)
    ev.union_coverage = _union_coverage(ticket_text, ev.used, index)
    ev.contradiction = _contradiction(ev.used)
    return ev


def _secondary_sources(primary: Candidate, answer_pool: list[Candidate], retrieval: TicketRetrieval,
                       index: KnowledgeIndex) -> list[Candidate]:
    """Extra sources for parts of the ticket that the primary source does not explain."""
    primary_terms = set(tokenize(primary.source.dense_text + " " + primary.source.answer_text))
    out: list[Candidate] = []
    for sent, cands in retrieval.segments:
        stems = {t for t in tokenize(sent) if not t.startswith(("code:", "ver:", "hf:"))}
        if not stems:
            continue
        explained = len(stems & primary_terms) / len(stems)
        if explained >= EXPLAINED_SHARE:
            continue
        for c in cands:
            if c.source.id == primary.source.id or c in out:
                continue
            if c.source.kind != "out_of_scope" and _is_relevant(c, True) and c.source.id in {a.source.id for a in answer_pool}:
                out.append(c)
                break                       # one source per unexplained sentence
    # Another source with the same exact error code can matter too (kept even if the sentence is explained).
    for c in answer_pool:
        if c.code_match and c.source.id != primary.source.id and c not in out and len(out) < 2:
            out.append(c)
    return out[:2]


def _union_coverage(ticket_text: str, used: list[Candidate], index: KnowledgeIndex) -> float:
    q = list(dict.fromkeys(tokenize(ticket_text)))
    if not q or not used:
        return 0.0
    total = sum(index.bm25.idf_of(t) for t in q)
    explained = 0.0
    docs = [set(index.bm25.corpus_tokens[index.position[c.source.id]]) for c in used]
    for t in q:
        if any(t in d for d in docs):
            explained += index.bm25.idf_of(t)
    from ..retrieval.bm25 import COVERAGE_PRIOR

    return min(1.0, explained / (total + COVERAGE_PRIOR))


def _contradiction(used: list[Candidate]) -> bool:
    """Two used tickets with the same error code but a different kind of fix (developer vs not)."""
    tickets = [c.source for c in used if c.source.source_type == "ticket"]
    for i, a in enumerate(tickets):
        for b in tickets[i + 1:]:
            if set(a.error_codes) & set(b.error_codes) and (a.kind == "developer") != (b.kind == "developer"):
                return True
    return False


def pick_background_note(ev: Evidence, module: str) -> Candidate | None:
    """A module note of the chosen module that plausibly relates to the ticket, cited as background."""
    if not ev.answer_found:
        return None
    used_ids = {c.source.parent_id for c in ev.used}
    for c in ev.pool:
        if (c.source.source_type == "module_note" and c.source.module == module and c.source.parent_id not in used_ids
                and c.rerank_logit >= 0.0 and c.coverage >= 0.2):
            return c
    return None


def neighbour_resolution_steps(ev: Evidence) -> list[str]:
    steps: list[str] = []
    for c in ev.pool[:4]:
        if c.source.source_type == "ticket" and c.rerank_logit >= 0.0 and c.source.kind != "developer":
            steps.extend(c.source.record.get("resolution_steps") or [])
    return steps


def similar_ticket_ids(ev: Evidence, limit: int) -> list[str]:
    out = []
    for c in ev.pool:
        if c.source.source_type == "ticket" and c.rerank_logit >= 0.0 and c.source.id not in out:
            out.append(c.source.id)
        if len(out) >= limit:
            break
    return out
