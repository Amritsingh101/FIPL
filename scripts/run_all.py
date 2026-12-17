"""Run and check the whole project in one command.

    python scripts/run_all.py                    # everything, using the LLM from .env if configured
    python scripts/run_all.py --no-llm           # deterministic pipeline only (no API calls, fully reproducible)
    python scripts/run_all.py --skip-tests       # skip pytest (it takes about a minute)
    python scripts/run_all.py --write-submission # also write submission/metrics.json (the official file)

Steps: index -> predict on the practice inputs -> access-control check on every technical ticket
-> evaluate -> pytest -> official validator. Results are written to output/run/ and summarised at the end.
The practice *answers* are used only by the evaluate step, never by retrieval.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "output" / "run"
results: list[tuple[str, bool, str]] = []


def step(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def record(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def run(args: list[str], log: Path | None = None, show_tail: int = 0) -> tuple[int, str]:
    t = time.perf_counter()
    proc = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    if log:
        log.write_text(out, encoding="utf-8")
    if show_tail:
        print("\n".join(out.strip().splitlines()[-show_tail:]))
    print(f"    ({time.perf_counter() - t:.1f}s)", flush=True)
    return proc.returncode, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-llm", action="store_true", help="deterministic pipeline only")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--write-submission", action="store_true", help="write submission/metrics.json instead of output/run/metrics.json")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    llm_flag = ["--no-llm"] if args.no_llm else []

    # 1. index ------------------------------------------------------------------------------------
    step("1/6 Build the index (past tickets + module notes)")
    code, out = run([py, "-m", "solution", "index", "--tickets", "data/tickets/past_tickets.json"], OUT / "index.log", 3)
    record("index", code == 0 and "Indexed 60 tickets" in out)

    # 2. predict ------------------------------------------------------------------------------------
    step("2/6 Predict on the practice ticket inputs")
    gold = json.loads((ROOT / "data/tickets/practice_tickets.json").read_text(encoding="utf-8"))
    inputs = OUT / "my_tickets.jsonl"
    inputs.write_text("\n".join(json.dumps(i["input"]) for i in gold) + "\n", encoding="utf-8")
    preds_path = OUT / "predictions.jsonl"
    code, out = run([py, "-m", "solution", "predict", "--input", str(inputs), "--output", str(preds_path), *llm_flag],
                    OUT / "predict.log", 2)
    preds = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip()] if preds_path.exists() else []
    same_ids = [p["ticket_id"] for p in preds] == [i["input"]["ticket_id"] for i in gold]
    record("predict: one output line per input, same order", code == 0 and same_ids, f"{len(preds)} predictions")
    from solution.utils.schema_check import prediction_errors

    bad = [p["ticket_id"] for p in preds if prediction_errors(p)]
    record("predict: every prediction follows prediction.schema.json", not bad, f"invalid: {bad}" if bad else "")
    modes = {p.get("debug", {}).get("mode", "fallback") for p in preds}
    llm_n = sum(1 for p in preds if p.get("debug", {}).get("mode") == "llm")
    print(f"    modes: {sorted(modes)}; answered by the LLM: {llm_n}/{len(preds)}")
    lat = sorted(p["telemetry"]["latency_ms"] / 1000 for p in preds) or [0]
    p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
    record("latency: p95 within 15 s", p95 <= 15, f"p95 {p95:.2f}s, max {lat[-1]:.2f}s")

    # 3. access control -----------------------------------------------------------------------------
    step("3/6 Access control: who can see the developer fix")
    from solution.security.access_control import parse_viewer, render_for_viewer

    tech = [p for p in preds if p.get("requires_technical_team") and p.get("technical_solution")]
    views_dir = OUT / "views"
    views_dir.mkdir(exist_ok=True)
    leaks, missing = [], []
    for p in tech:
        secrets = [s.lower() for s in p["technical_solution"]["fix_steps"] if len(s) > 12]
        for label, viewer in (("client", parse_viewer("client")), ("support", parse_viewer("support")),
                              ("functional", parse_viewer("functional")),
                              ("dev_unassigned", parse_viewer("developer", "dev_17", "dev_99")),
                              ("dev_assigned", parse_viewer("developer", "dev_17", "dev_17"))):
            view = render_for_viewer(p, viewer)
            (views_dir / f"{p['ticket_id']}_{label}.json").write_text(json.dumps(view, indent=2), encoding="utf-8")
            text = json.dumps(view).lower()
            if label == "dev_assigned":
                if "technical_solution" not in view:
                    missing.append(p["ticket_id"])
            elif "technical_solution" in view or any(s in text for s in secrets):
                leaks.append(f"{p['ticket_id']}/{label}")
    record("technical tickets found", bool(tech), ", ".join(p["ticket_id"] for p in tech))
    record("client/support/functional/unassigned developer never see the fix", not leaks, f"LEAKS: {leaks}" if leaks else f"{len(tech)} tickets x 4 viewers checked")
    record("assigned developer sees the fix", not missing, f"missing for {missing}" if missing else "")
    public = [json.dumps(p["solution"]).lower() for p in tech]
    record("public solution text contains no developer-fix text",
           not any(s in pub for p, pub in zip(tech, public) for s in (x.lower() for x in p["technical_solution"]["fix_steps"] if len(x) > 12)))
    if tech:
        code, out = run([py, "-m", "solution", "view", "--predictions", str(preds_path), "--ticket-id", tech[0]["ticket_id"],
                         "--role", "client"])
        record("view command (CLI) works for a client", code == 0 and "technical_solution" not in out)
    print(f"    example views saved in {views_dir}")

    # 4. evaluate -------------------------------------------------------------------------------------
    step("4/6 Evaluate against the practice gold answers")
    metrics_path = ROOT / "submission" / "metrics.json" if args.write_submission else OUT / "metrics.json"
    details = OUT / "eval_details.json"
    code, out = run([py, "-m", "solution", "evaluate", "--gold", "data/tickets/practice_tickets.json", "--out", str(metrics_path),
                     "--details", str(details), *llm_flag], OUT / "evaluate.log")
    record("evaluate", code == 0 and metrics_path.exists(), f"wrote {metrics_path.relative_to(ROOT)}")
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
        print("    " + "  ".join(f"{k}={v}" for k, v in m.items()))
    if details.exists():
        d = json.loads(details.read_text(encoding="utf-8"))
        print(f"    tickets answered by the LLM: {d.get('tickets_answered_by_llm')}/{d['n_tickets']}; latency p95 {d['latency_seconds']['p95']}s; "
              f"module accuracy {d['module_accuracy']}")
        wrong = [r for r in d["per_ticket"] if not (r["solvable_ok"] and r["clear_ok"] and r["tech_ok"]) or r["citation_hit"] is False]
        if wrong:
            print("    tickets with a wrong decision or citation miss:")
            for r in wrong:
                flags = [k for k in ("solvable_ok", "clear_ok", "tech_ok") if not r[k]] + (["citation_miss"] if r["citation_hit"] is False else [])
                print(f"      {r['ticket_id']}: {', '.join(flags)} | cited {r['cited']} vs gold {r['gold_sources']}")

    # 5. tests ------------------------------------------------------------------------------------------
    step("5/6 Automated tests")
    if args.skip_tests:
        print("    skipped")
    else:
        code, out = run([py, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-W", "ignore", "--tb=short"], OUT / "pytest.log", 3)
        record("pytest tests/", code == 0, next((ln for ln in reversed(out.strip().splitlines()) if "passed" in ln or "failed" in ln), ""))

    # 6. validator -----------------------------------------------------------------------------------------
    step("6/6 Official submission validator")
    code, out = run([py, "validation/validate_submission.py", "--submission", "submission/", "--predictions", str(preds_path)], OUT / "validate.log")
    problems = [ln.strip()[1:].strip() for ln in out.splitlines() if ln.strip().startswith("-")]
    if code == 0:
        record("validate_submission.py", True, out.strip().splitlines()[0])
    elif problems == ["submission\\report.md not found"] or problems == ["submission/report.md not found"]:
        record("validate_submission.py", False, "report.md has not been written yet (metrics.json and predictions are fine)")
    else:
        record("validate_submission.py", False, f"{len(problems)} problem(s), see output/run/validate.log")
        for p in problems[:20]:
            print(f"      - {p}")

    # summary --------------------------------------------------------------------------------------------------
    print("\n================ SUMMARY ================")
    for name, ok, detail in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = [n for n, ok, _ in results if not ok]
    print(f"\nOutputs and logs: {OUT.relative_to(ROOT)}\\")
    print("ALL CHECKS PASSED" if not failed else f"{len(failed)} CHECK(S) FAILED: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
