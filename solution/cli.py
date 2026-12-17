"""Command line interface: index, predict, evaluate, view (docs/BUILD.md section 3)."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .config import DEFAULT_TICKETS, Settings, get_settings, resolve


def _settings(args) -> Settings:
    s = get_settings()
    if getattr(args, "no_llm", False):
        s.llm_enabled = "false"
    return s


def _assistant(args, settings: Settings):
    from .pipeline.predictor import TicketAssistant

    return TicketAssistant(settings, tickets_path=getattr(args, "tickets", None) or None)


# ---- index ----------------------------------------------------------------------------------------
def cmd_index(args) -> int:
    from .retrieval import Embedder, build_index

    s = _settings(args)
    index = build_index(s, Embedder(s.embedding_model), args.tickets, args.modules, save=True)
    n_t = len(index.ticket_ids)
    print(f"Indexed {n_t} tickets and {len(index.sources) - n_t} module-note chunks "
          f"({len(index.note_ids)} notes) with {index.embedding_model}. Saved to {s.index_path}")
    return 0


# ---- predict --------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[object]:
    """One entry per non-empty line. A line that is not valid JSON becomes a marker so it still gets an output line."""
    items: list[object] = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            m = re.search(r'"ticket_id"\s*:\s*"([^"]+)"', line)
            items.append({"ticket_id": m.group(1) if m else f"UNKNOWN-line{n}", "_invalid_json": True})
    return items


def cmd_predict(args) -> int:
    s = _settings(args)
    src = resolve(args.input)
    if not src.exists():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2
    raws = read_jsonl(src)
    assistant = _assistant(args, s)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    latencies: list[float] = []
    with out.open("w", encoding="utf-8") as fh:
        for raw in raws:
            if isinstance(raw, dict) and raw.get("_invalid_json"):
                from .pipeline.predictor import fallback_prediction

                pred = fallback_prediction(raw["ticket_id"], "input line is not valid JSON")
            else:
                pred = assistant.predict(raw)
            latencies.append(pred["telemetry"]["latency_ms"] / 1000)
            fh.write(json.dumps(pred, ensure_ascii=False) + "\n")
    from .evaluation.evaluator import percentile

    print(f"Wrote {len(raws)} predictions to {out}. Latency p50 {percentile(latencies, .5):.2f}s, "
          f"p95 {percentile(latencies, .95):.2f}s, max {max(latencies, default=0):.2f}s")
    return 0


# ---- evaluate -------------------------------------------------------------------------------------
def cmd_evaluate(args) -> int:
    from .evaluation.evaluator import EvaluationError, evaluate

    s = _settings(args)
    try:
        assistant = _assistant(args, s)
        report = evaluate(assistant, args.gold, args.out, s, args.details)
    except EvaluationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("metrics", "n_tickets", "modes_seen", "tickets_answered_by_llm", "latency_seconds", "module_accuracy",
                                              "confidence_vs_correctness", "llm_error_samples")}, indent=2))
    print(f"Wrote {args.out}" + (f" and details to {args.details}" if args.details else ""))
    return 0


# ---- view -----------------------------------------------------------------------------------------
def cmd_view(args) -> int:
    from .security.access_control import AccessControlError, parse_viewer, render_for_viewer

    try:
        viewer = parse_viewer(args.role, args.user, args.assigned_to)
    except AccessControlError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    path = resolve(args.predictions)
    if not path.exists():
        print(f"error: predictions file not found: {args.predictions}", file=sys.stderr)
        return 2
    found = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("ticket_id") == args.ticket_id:
                found = rec
                break
    if found is None:
        print(f"error: ticket {args.ticket_id} not found in {args.predictions}", file=sys.stderr)
        return 1
    print(json.dumps(render_for_viewer(found, viewer), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m solution", description="AI support ticket assistant")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("index", help="build the search index from the past tickets and module notes")
    a.add_argument("--tickets", default=DEFAULT_TICKETS)
    a.add_argument("--modules", default=None, help="folder with module notes (default: ../modules next to the tickets)")
    a.set_defaults(func=cmd_index)

    a = sub.add_parser("predict", help="analyse tickets from a JSONL file")
    a.add_argument("--input", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--tickets", default=None, help="knowledge base tickets file (default: data/tickets/past_tickets.json)")
    a.add_argument("--no-llm", action="store_true", help="use the deterministic pipeline only")
    a.set_defaults(func=cmd_predict)

    a = sub.add_parser("evaluate", help="run the pipeline on a gold file and write metrics.json")
    a.add_argument("--gold", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--details", default="output/eval_details.json", help="per-ticket details (not part of the submission)")
    a.add_argument("--tickets", default=None)
    a.add_argument("--no-llm", action="store_true")
    a.set_defaults(func=cmd_evaluate)

    a = sub.add_parser("view", help="show one prediction as a given viewer may see it")
    a.add_argument("--predictions", required=True)
    a.add_argument("--ticket-id", required=True)
    a.add_argument("--role", required=True, choices=["client", "support", "functional", "developer"])
    a.add_argument("--user", default=None)
    a.add_argument("--assigned-to", default=None)
    a.set_defaults(func=cmd_view)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)
