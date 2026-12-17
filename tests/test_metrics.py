import pytest

from solution.evaluation.metrics import compute_metrics, f1_score


def _pred(solvable=True, clear=True, tech=False, cites=(), cost=0.0):
    return {"solvable_by_ai": {"value": solvable}, "clarity": {"is_clear": clear}, "requires_technical_team": tech,
            "citations": [{"id": c} for c in cites], "telemetry": {"cost_usd": cost}}


def _gold(solvable=True, clear=True, tech=False, ids=()):
    return {"solvable_by_ai": solvable, "is_clear": clear, "requires_technical_team": tech, "relevant_source_ids": list(ids)}


def test_f1_formula_and_special_cases():
    assert f1_score(2, 1, 1) == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert f1_score(0, 0, 0) == 1.0           # no predicted and no gold positives
    assert f1_score(0, 0, 3) == 0.0           # no predicted positives but gold has some
    assert f1_score(0, 2, 0) == 0.0


def test_solvability_accuracy():
    m = compute_metrics([_pred(True), _pred(False), _pred(True), _pred(True)],
                        [_gold(True), _gold(False), _gold(False), _gold(True)])
    assert m["solvability_accuracy"] == 0.75


def test_clarity_f1_positive_class_is_unclear():
    preds = [_pred(clear=False), _pred(clear=False), _pred(clear=True), _pred(clear=True)]
    golds = [_gold(clear=False), _gold(clear=True), _gold(clear=False), _gold(clear=True)]
    assert compute_metrics(preds, golds)["clarity_f1"] == 0.5      # tp=1 fp=1 fn=1


def test_clarity_f1_when_nobody_is_unclear():
    assert compute_metrics([_pred()], [_gold()])["clarity_f1"] == 1.0
    assert compute_metrics([_pred()], [_gold(clear=False)])["clarity_f1"] == 0.0


def test_technical_routing_f1():
    preds = [_pred(tech=True), _pred(tech=True), _pred(tech=False)]
    golds = [_gold(tech=True), _gold(tech=False), _gold(tech=True)]
    assert compute_metrics(preds, golds)["technical_routing_f1"] == 0.5


def test_citation_hit_rate_ignores_tickets_without_gold_sources():
    preds = [_pred(cites=["T-1"]), _pred(cites=["X"]), _pred(cites=["T-9"]), _pred(cites=[])]
    golds = [_gold(ids=["T-1", "MOD-A"]), _gold(ids=["T-2"]), _gold(ids=[]), _gold(ids=["MOD-B"])]
    assert compute_metrics(preds, golds)["citation_hit_rate"] == pytest.approx(round(1 / 3, 4))


def test_citation_hit_rate_is_zero_without_eligible_tickets():
    assert compute_metrics([_pred(cites=["T-1"])], [_gold(ids=[])])["citation_hit_rate"] == 0.0


def test_average_cost_and_rounding():
    m = compute_metrics([_pred(cost=0.01234567), _pred(cost=0.0)], [_gold(), _gold()])
    assert m["avg_cost_usd_per_ticket"] == 0.0062


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError):
        compute_metrics([_pred()], [_gold(), _gold()])
