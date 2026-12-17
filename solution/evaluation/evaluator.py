"""Run the real prediction pipeline on a gold file and write metrics.json plus a per-ticket details file.

Guards: the gold tickets must not be part of the knowledge base the system searches.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from ..config import Settings, resolve
from ..pipeline.predictor import TicketAssistant
from .metrics import compute_metrics


class EvaluationError(RuntimeError):
    pass


def load_gold(path: str | Path) -> list[dict]:
    items = json.loads(resolve(path).read_text(encoding="utf-8"))
    if not isinstance(items, list) or not all("input" in i and "gold" in i for i in items):
        raise EvaluationError("gold file must be a list of {'input': ..., 'gold': ...} items")
    return items


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round(p * (len(ordered) - 1)))))
    return ordered[k]


def evaluate(assistant: TicketAssistant, gold_path: str | Path, out_path: str | Path, settings: Settings,
             details_path: str | Path | None = "output/eval_details.json") -> dict:
    items = load_gold(gold_path)
    gold_ids = {i["input"]["ticket_id"] for i in items}
    leaked = gold_ids & assistant.index.ticket_ids
    if leaked:
        raise EvaluationError(f"gold tickets are inside the knowledge base index: {sorted(leaked)[:5]}")

    preds = [assistant.predict(i["input"]) for i in items]
    golds = [i["gold"] for i in items]
    metrics = compute_metrics(preds, golds)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "candidate_name": settings.candidate_name,
        "dataset": Path(str(gold_path)).name,
        "n_tickets": len(items),
        "metrics": metrics,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    latencies = [p["telemetry"]["latency_ms"] / 1000 for p in preds]
    modes = sorted({p.get("debug", {}).get("mode", "fallback") for p in preds})
    report = {
        "metrics": metrics,
        "n_tickets": len(items),
        "modes_seen": modes,
        "tickets_answered_by_llm": sum(1 for p in preds if p.get("debug", {}).get("mode") == "llm"),
        "llm_error_samples": sorted({str(p.get("debug", {}).get("llm", {}).get("error")) for p in preds if p.get("debug", {}).get("llm", {}).get("error")})[:3],
        "latency_seconds": {"mean": round(statistics.mean(latencies), 3), "p50": round(percentile(latencies, .5), 3),
                            "p95": round(percentile(latencies, .95), 3), "max": round(max(latencies), 3),
                            "share_under_target": round(sum(1 for x in latencies if x <= settings.latency_target_s) / len(latencies), 3)},
        "module_accuracy": round(sum(1 for p, g in zip(preds, golds) if p["classification"]["module"] == g["module"]) / len(items), 4),
        "per_ticket": [_row(i["input"]["ticket_id"], p, g) for i, p, g in zip(items, preds, golds)],
    }
    report["confidence_vs_correctness"] = _calibration(report["per_ticket"])
    if details_path:
        dp = Path(details_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _row(ticket_id: str, p: dict, g: dict) -> dict:
    cited = {c["id"] for c in p.get("citations") or []}
    return {
        "ticket_id": ticket_id,
        "solvable_ok": bool(p["solvable_by_ai"]["value"]) == bool(g["solvable_by_ai"]),
        "clear_ok": p["clarity"]["is_clear"] == g["is_clear"],
        "module_ok": p["classification"]["module"] == g["module"],
        "tech_ok": bool(p["requires_technical_team"]) == bool(g["requires_technical_team"]),
        "citation_hit": bool(cited & set(g["relevant_source_ids"])) if g["relevant_source_ids"] else None,
        "pred_module": p["classification"]["module"], "gold_module": g["module"],
        "cited": sorted(cited), "gold_sources": g["relevant_source_ids"],
        "confidence": p["confidence"], "visibility": p["visibility"],
        "latency_s": round(p["telemetry"]["latency_ms"] / 1000, 3),
    }


def _calibration(rows: list[dict]) -> dict:
    """Does confidence track correctness? Mean confidence of fully-correct vs not fully-correct tickets."""
    def ok(r):
        return r["solvable_ok"] and r["clear_ok"] and r["tech_ok"] and r["citation_hit"] is not False
    good = [r["confidence"] for r in rows if ok(r)]
    bad = [r["confidence"] for r in rows if not ok(r)]
    return {"n_correct": len(good), "n_incorrect": len(bad),
            "mean_confidence_correct": round(statistics.mean(good), 3) if good else None,
            "mean_confidence_incorrect": round(statistics.mean(bad), 3) if bad else None}
