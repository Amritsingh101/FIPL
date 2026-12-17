import pytest

from solution.pipeline.classification import ModuleClassifier, assess_ai_handling
from solution.pipeline.preprocessing import TicketInput, preprocess


def _pre(subject, description, module=None):
    return preprocess(TicketInput(ticket_id="T-99001", subject=subject, description=description, module=module))


@pytest.fixture(scope="module")
def classifier(knowledge_index):
    return ModuleClassifier(knowledge_index.sources, knowledge_index.bm25)


def test_error_code_prefix_beats_the_portal_module(classifier):
    res = classifier.classify(_pre("Cannot post", "FIN-AP-217 shows when posting the bill", module="sales"))
    assert res.module == "finance" and res.basis == "error_code"


def test_portal_module_is_only_a_tie_break(classifier):
    res = classifier.classify(_pre("Payslip not visible", "employee cannot find the published payslip for last December", module="finance"))
    assert res.module == "hr_payroll"


def test_text_without_erp_words_is_other(classifier):
    assert classifier.classify(_pre("hello", "good morning, thank you")).module == "other"


def test_uncoded_past_tickets_get_a_module_from_their_words(classifier, knowledge_index):
    t = knowledge_index.by_id["T-10010"]        # 'cant open / SEC-403 on my page': payslip menu
    assert t.module in (None, "hr_payroll")


@pytest.mark.parametrize("text,category", [
    ("We need a workshop for new staff next month", "training"),
    ("Please build a new dashboard showing profit by region", "new_feature"),
    ("Our VPN does not connect from home", "client_it"),
    ("What will next year's licence for 30 users cost?", "commercial"),
    ("Bring five years of records from our old system into this one", "migration"),
])
def test_requests_outside_ordinary_support_are_not_for_the_ai(text, category):
    res = assess_ai_handling(_pre("Request", text), known_code=False, kb_out_of_scope=False, answer_found=False, relevance=0.0)
    assert res.solvable is False and res.category == category


def test_genuine_problem_without_answer_is_still_a_support_problem():
    res = assess_ai_handling(_pre("Totals differ", "Store total is 63 but the shelf totals add to 59"),
                             known_code=False, kb_out_of_scope=False, answer_found=False, relevance=0.0)
    assert res.solvable is True and res.confidence < 0.5


def test_known_error_code_is_a_real_fault_even_with_request_wording():
    res = assess_ai_handling(_pre("Screen", "We want a new screen but first INV-VAL-900 appears"), known_code=True,
                             kb_out_of_scope=False, answer_found=True, relevance=0.8)
    assert res.solvable is True
