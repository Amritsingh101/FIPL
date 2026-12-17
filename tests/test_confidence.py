import pytest

from solution.config import ConfidenceWeights
from solution.pipeline.confidence import NO_EVIDENCE_CAP, compute_confidence
from solution.pipeline.evidence import Evidence
from solution.retrieval.hybrid import Candidate
from solution.ingestion.loader import Source


def _cand(kind="standard", logit=9.0, module="finance", codes=None, code_match=False, sid="T-1"):
    src = Source(id=sid, source_type="ticket", symptom_text="x", answer_text="y", kind=kind, module=module,
                 error_codes=codes or [])
    return Candidate(source=src, rrf=0.03, rerank_logit=logit, coverage=0.8, code_match=code_match)


def _ev(cands, coverage=0.8, contradiction=False):
    ev = Evidence(primary=cands[0], secondary=cands[1:], pool=cands, answer_found=True, union_coverage=coverage,
                  contradiction=contradiction)
    return ev


def test_normal_solution_never_uses_developer_ticket_text(knowledge_index):
    """If routing is downgraded, a developer ticket must still not feed the client-safe solution."""
    from solution.pipeline.solution_builder import build_public_solution

    src = knowledge_index.by_id["T-10043"]            # developer ticket; its public follow-up sentence is technical
    assert src.kind == "developer"
    cand = Candidate(source=src, rrf=0.03, rerank_logit=9.0, coverage=0.8)
    sol = build_public_solution(_ev([cand]), "sales", requires_technical=False, unclear=False)
    text = " ".join([sol["summary"]] + sol["steps"]).lower()
    assert "duplicate" not in text and "so-save-handler" not in text and "hf-" not in text
    assert sol["steps"]


def test_formula_uses_the_documented_weights():
    ev = _ev([_cand(logit=9.0)], coverage=0.5)
    b = compute_confidence(ConfidenceWeights(), ev, clarity_score=1.0, final_module="finance")
    assert b.retrieval_relevance == 1.0 and b.evidence_coverage == 0.5
    assert b.confidence == pytest.approx(0.40 * 1.0 + 0.30 * 0.5 + 0.20 * 1.0 + 0.10 * 1.0, abs=1e-3)


def test_weights_are_configurable():
    ev = _ev([_cand()], coverage=0.0)
    w = ConfidenceWeights(retrieval_relevance=1.0, evidence_coverage=0.0, clarity=0.0, source_consistency=0.0)
    assert compute_confidence(w, ev, 0.0, "finance").confidence == 1.0


def test_no_relevant_source_means_no_verified_solution_and_low_confidence():
    b = compute_confidence(ConfidenceWeights(), Evidence(), 1.0, "finance")
    assert b.confidence <= NO_EVIDENCE_CAP and "no verified solution" in " ".join(b.notes)


def test_contradictory_evidence_reduces_confidence():
    base = compute_confidence(ConfidenceWeights(), _ev([_cand()]), 1.0, "finance").confidence
    contra = compute_confidence(ConfidenceWeights(), _ev([_cand()], contradiction=True), 1.0, "finance").confidence
    assert contra < base


def test_unclear_ticket_reduces_confidence():
    ev = _ev([_cand()])
    assert compute_confidence(ConfidenceWeights(), ev, 0.3, "finance").confidence < compute_confidence(ConfidenceWeights(), ev, 1.0, "finance").confidence


def test_removed_invalid_citations_reduce_confidence():
    ev = _ev([_cand()])
    assert compute_confidence(ConfidenceWeights(), ev, 1.0, "finance", invalid_citations_removed=2).confidence < \
        compute_confidence(ConfidenceWeights(), ev, 1.0, "finance").confidence


def test_exact_code_match_gives_a_relevance_floor():
    b = compute_confidence(ConfidenceWeights(), _ev([_cand(logit=1.0, code_match=True)]), 1.0, "finance")
    assert b.retrieval_relevance >= 0.8


def test_module_mismatch_between_sources_lowers_consistency():
    ev = _ev([_cand(module="finance"), _cand(module="sales", sid="T-2")])
    assert compute_confidence(ConfidenceWeights(), ev, 1.0, "finance").source_consistency < 1.0


def test_confidence_stays_in_range():
    b = compute_confidence(ConfidenceWeights(), _ev([_cand(logit=50.0)], coverage=5.0), 5.0, "finance")
    assert 0.0 <= b.confidence <= 1.0
