"""The five metrics exactly as defined in validation/VALIDATION.md. Pure functions, no I/O.

solvability_accuracy     share of tickets where solvable_by_ai.value == gold.solvable_by_ai
clarity_f1               F1, positive = UNCLEAR (gold.is_clear false / predicted clarity.is_clear false)
technical_routing_f1     F1, positive = needs a developer (requires_technical_team true)
citation_hit_rate        over tickets whose gold relevant_source_ids is non-empty: share with >= 1 predicted
                         citation id in that list (0 if there are no such tickets)
avg_cost_usd_per_ticket  mean of telemetry.cost_usd over all tickets
All values are rounded to 4 decimals.
F1 special cases: no predicted positives and no gold positives -> 1.0; no predicted positives but gold positives -> 0.0.
"""
from __future__ import annotations


def f1_score(tp: int, fp: int, fn: int) -> float:
    if tp + fp == 0:
        return 1.0 if tp + fn == 0 else 0.0
    if tp == 0:
        return 0.0
    return 2 * tp / (2 * tp + fp + fn)


def _confusion(pred_pos: list[bool], gold_pos: list[bool]) -> tuple[int, int, int]:
    tp = sum(1 for p, g in zip(pred_pos, gold_pos) if p and g)
    fp = sum(1 for p, g in zip(pred_pos, gold_pos) if p and not g)
    fn = sum(1 for p, g in zip(pred_pos, gold_pos) if not p and g)
    return tp, fp, fn


def compute_metrics(predictions: list[dict], golds: list[dict]) -> dict[str, float]:
    if len(predictions) != len(golds):
        raise ValueError("need exactly one prediction per gold item")
    n = len(golds)
    if n == 0:
        raise ValueError("no tickets to evaluate")

    solv = sum(1 for p, g in zip(predictions, golds) if bool(p["solvable_by_ai"]["value"]) == bool(g["solvable_by_ai"])) / n

    clarity = f1_score(*_confusion([not p["clarity"]["is_clear"] for p in predictions], [not g["is_clear"] for g in golds]))
    tech = f1_score(*_confusion([bool(p["requires_technical_team"]) for p in predictions],
                                [bool(g["requires_technical_team"]) for g in golds]))

    eligible = [(p, g) for p, g in zip(predictions, golds) if g.get("relevant_source_ids")]
    if eligible:
        hits = sum(1 for p, g in eligible if {c["id"] for c in p.get("citations") or []} & set(g["relevant_source_ids"]))
        citation = hits / len(eligible)
    else:
        citation = 0.0

    cost = sum(float(p["telemetry"]["cost_usd"]) for p in predictions) / n
    return {
        "solvability_accuracy": round(solv, 4),
        "clarity_f1": round(clarity, 4),
        "technical_routing_f1": round(tech, 4),
        "citation_hit_rate": round(citation, 4),
        "avg_cost_usd_per_ticket": round(cost, 4),
    }
