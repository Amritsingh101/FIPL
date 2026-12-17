"""Evidence-based confidence (R7). The LLM's own confidence is never used.

confidence = w1 * retrieval_relevance + w2 * evidence_coverage + w3 * clarity + w4 * source_consistency
with the default weights 0.40 / 0.30 / 0.20 / 0.10 from ConfidenceWeights. The weights are design
assumptions. They have NOT been fitted or calibrated; `evaluate` reports how confidence relates to
correctness so that this can be checked.

Components, all in 0..1:
  retrieval_relevance  strength of the best source: its cross-encoder logit mapped linearly from
                       [-2, 9] to [0, 1] (-2 is the median of "best other source" in knowledge-base
                       probes, 9 is what a source scores for its own text). An exact error-code match
                       sets a floor of 0.8, because an identical code is strong evidence.
  evidence_coverage    idf-weighted share of the ticket's words explained by the sources actually used.
  clarity              1.0 for a clear ticket, 0.6 minus 0.1 per missing item (min 0.25) for an unclear one.
  source_consistency   1.0 when the used sources agree on the module; reduced when they disagree, and
                       reduced to 0.4 when two used tickets with the same error code needed different
                       kinds of fix (developer vs not).

Safeguards:
  * No relevant source: no verified solution, confidence is capped at NO_EVIDENCE_CAP.
  * Citations removed because they were not in the retrieved evidence: confidence x 0.9.
  * Unsupported technical routing is not possible: `requires_technical_team` needs a developer source.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import ConfidenceWeights
from .evidence import Evidence, relevance_from_logit

NO_EVIDENCE_CAP = 0.2
CODE_MATCH_RELEVANCE_FLOOR = 0.8
INVALID_CITATION_FACTOR = 0.9


@dataclass
class ConfidenceBreakdown:
    retrieval_relevance: float = 0.0
    evidence_coverage: float = 0.0
    clarity: float = 0.0
    source_consistency: float = 0.0
    confidence: float = 0.0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"retrieval_relevance": round(self.retrieval_relevance, 3), "evidence_coverage": round(self.evidence_coverage, 3),
                "clarity": round(self.clarity, 3), "source_consistency": round(self.source_consistency, 3),
                "confidence": self.confidence, "notes": self.notes}


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def compute_confidence(weights: ConfidenceWeights, ev: Evidence, clarity_score: float, final_module: str,
                       invalid_citations_removed: int = 0) -> ConfidenceBreakdown:
    b = ConfidenceBreakdown(clarity=_clip(clarity_score))
    if not ev.answer_found or ev.primary is None:
        b.notes.append("no relevant source: no verified solution")
        b.confidence = round(min(NO_EVIDENCE_CAP, 0.5 * b.clarity * NO_EVIDENCE_CAP + 0.05), 3)
        return b
    rel = relevance_from_logit(ev.primary.rerank_logit)
    if any(c.code_match for c in ev.used):
        rel = max(rel, CODE_MATCH_RELEVANCE_FLOOR)
        b.notes.append("exact error code match")
    b.retrieval_relevance = _clip(rel)
    b.evidence_coverage = _clip(ev.union_coverage)

    consistency = 1.0
    modules = [c.source.module for c in ev.used if c.source.module]
    if modules:
        mismatch = sum(1 for m in modules if m != final_module) / len(modules)
        consistency -= 0.3 * mismatch
        if mismatch:
            b.notes.append("used sources come from different modules")
    if ev.contradiction:
        consistency = min(consistency, 0.4)
        b.notes.append("contradictory evidence (same error code, different kind of fix)")
    b.source_consistency = _clip(consistency)

    total = (weights.retrieval_relevance * b.retrieval_relevance + weights.evidence_coverage * b.evidence_coverage
             + weights.clarity * b.clarity + weights.source_consistency * b.source_consistency)
    if invalid_citations_removed:
        total *= INVALID_CITATION_FACTOR
        b.notes.append(f"{invalid_citations_removed} unsupported citation(s) removed")
    b.confidence = round(_clip(total), 3)
    return b
