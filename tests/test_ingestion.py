import json

from solution.config import resolve
from solution.ingestion.loader import (
    clean_sentence, is_technical_text, load_knowledge_base, load_module_notes, split_solution,
)

TICKETS = resolve("data/tickets/past_tickets.json")
MODULES = resolve("data/modules")


def test_loads_all_historical_tickets_and_notes():
    sources, hashes = load_knowledge_base(TICKETS, MODULES)
    tickets = [s for s in sources if s.source_type == "ticket"]
    notes = [s for s in sources if s.source_type == "module_note"]
    assert len(tickets) == 60
    assert {s.parent_id for s in notes} == {"MOD-FINANCE", "MOD-INVENTORY", "MOD-SALES", "MOD-PROCUREMENT", "MOD-HR_PAYROLL"}
    assert len(hashes) == 6


def test_ticket_ids_are_preserved_for_citation():
    raw = {r["ticket_id"] for r in json.loads(TICKETS.read_text(encoding="utf-8"))}
    sources, _ = load_knowledge_base(TICKETS, MODULES)
    assert {s.id for s in sources if s.source_type == "ticket"} == raw


def test_note_chunks_keep_module_file_and_chunk_id():
    notes = load_module_notes(MODULES)
    assert notes
    for n in notes:
        assert n.id.startswith("MOD-") and "#" in n.id
        assert n.module and n.source_file.endswith(".txt") and n.chunk_id == n.id
    assert any("Show cancelled" in n.symptom_text for n in notes)


def test_developer_part_is_split_from_public_solution():
    sol = ("The run was blocked. Assigned developer only: clear VAL_LOCK and restart valuation-worker. "
           "Ask stores to pause stock entries.")
    public, dev = split_solution(sol)
    assert dev == ["clear VAL_LOCK and restart valuation-worker."]
    assert all("VAL_LOCK" not in p for p in public)


def test_developer_tickets_expose_fix_only_through_technical_property():
    sources, _ = load_knowledge_base(TICKETS, MODULES)
    dev = [s for s in sources if s.kind == "developer"]
    assert len(dev) == 10
    for s in dev:
        assert s.technical and s.technical["fix_sentences"]
        # nothing the search engines see may contain the developer-only sentences
        for d in s.dev_sentences:
            assert d not in s.dense_text and d not in s.answer_text
    non_dev = [s for s in sources if s.kind in ("standard", "out_of_scope")]
    assert all(s.technical is None for s in non_dev)


def test_out_of_scope_tickets_are_recognised_from_resolution_text():
    sources, _ = load_knowledge_base(TICKETS, MODULES)
    oos = {s.id for s in sources if s.kind == "out_of_scope"}
    assert {"T-10008", "T-10023", "T-10025", "T-10026", "T-10027", "T-10028"} <= oos


def test_module_comes_from_error_code_prefix_not_portal_label():
    sources, _ = load_knowledge_base(TICKETS, MODULES)
    by_id = {s.id: s for s in sources}
    # T-10003 was filed under 'finance' in the portal but carries a SAL- code
    assert by_id["T-10003"].module == "sales"


def test_clean_sentence_and_technical_text_detection():
    assert clean_sentence("after asking, the bill was late") == "The bill was late."
    assert is_technical_text("Apply HF-9.2.6-044 to so-save-handler")
    assert not is_technical_text("Ask the finance controller to approve the date.")
