import json

from solution.config import resolve
from solution.pipeline.clarity import (ClarityResult, assess_clarity, enrich_with_neighbour_questions,
                                       lack_phrases, neighbour_questions)
from solution.pipeline.preprocessing import TicketInput, preprocess


def _clarity(subject, description):
    return assess_clarity(preprocess(TicketInput(ticket_id="T-99001", subject=subject, description=description)))


def test_client_saying_they_lack_information_makes_the_ticket_unclear():
    c = _clarity("Upload fails", "The bank upload fails with an error on the first row, but I don't have a sample file with me.")
    assert c.is_clear is False
    assert c.suggested_rewrite and c.missing_information


def test_vague_ticket_is_unclear_and_gets_a_rewrite_suggestion():
    c = _clarity("not working", "pls help urgent")
    assert not c.is_clear and c.suggested_rewrite
    assert any("error" in m.lower() for m in c.missing_information)


def test_error_code_alone_does_not_make_a_ticket_clear():
    assert _clarity("upload wrong", "FIN-BANK-014 upload stuck pls help").is_clear is False


def test_short_but_specific_ticket_is_clear():
    c = _clarity("Closing the month", "What order should we follow for normal month close?")
    assert c.is_clear and c.missing_information == [] and c.suggested_rewrite is None


def test_the_word_unknown_alone_does_not_make_a_ticket_unclear():
    c = _clarity("Supplier shows as unknown", "The supplier appears as unknown on the old month bill when I post it, FIN-AP-217 on screen")
    assert c.is_clear and c.lack_phrases == []


def test_clear_ticket_with_details_is_clear():
    c = _clarity("Receiving blocked", "PRC-GR-055 when receiving 108 against an order for 100, buyer confirms all 108 should be accepted")
    assert c.is_clear


def test_lack_phrase_extraction_is_bounded():
    phrases = lack_phrases("I don't have the clock file or pay status. No sample with me.")
    assert phrases and all(len(p) <= 60 for p in phrases)


def test_knowledge_base_vague_tickets_are_detected():
    """Past tickets that support had to ask questions about ('after asking, ...') vs the rest.
    The word-count threshold was chosen from this same set, so this checks consistency, not generalisation."""
    rows = json.loads(resolve("data/tickets/past_tickets.json").read_text(encoding="utf-8"))
    tp = fp = fn = 0
    for r in rows:
        unclear_true = r["solution"].lower().startswith("after asking")
        unclear_pred = not _clarity(r["subject"], r["description"]).is_clear
        tp += unclear_true and unclear_pred
        fp += (not unclear_true) and unclear_pred
        fn += unclear_true and (not unclear_pred)
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if tp + fp else 0
    assert recall >= 0.9 and precision >= 0.8, (precision, recall)


def test_questions_support_asked_in_similar_tickets_are_reused():
    qs = neighbour_questions(["Ask for the customer and order", "Check the unpaid amount", "Ask whether the password changed"])
    assert qs == ["customer and order", "password changed"]
    res = ClarityResult(False, ["exact error message or screenshot"], "x")
    enrich_with_neighbour_questions(res, qs)
    assert res.missing_information[0].endswith("customer and order")
    clear = ClarityResult(True)
    enrich_with_neighbour_questions(clear, qs)
    assert clear.missing_information == []
