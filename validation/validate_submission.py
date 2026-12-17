"""Format check for the two submission files. It says nothing about quality.

    python validation/validate_submission.py --submission submission/
    python validation/validate_submission.py --submission submission/ --predictions preds.jsonl   # optional: also check prediction records
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_HEADINGS = [
    "## 1. Summary", "## 2. Architecture", "## 3. How it decides", "## 4. Finding the right sources",
    "## 5. Techniques and why", "## 6. Results", "## 7. Limitations and next steps",
]
SECTION_WORD_LIMITS = {"## 1. Summary": 80, "## 2. Architecture": 150, "## 3. How it decides": 250,
                       "## 4. Finding the right sources": 150, "## 6. Results": 200,
                       "## 7. Limitations and next steps": 150}
MAX_TECHNIQUE_ROWS = 5
FRONT_MATTER_KEYS = ["candidate_name", "github_repo", "llm_models", "embedding_model", "retrieval",
                     "storage", "extensions_built", "avg_cost_usd_per_ticket", "p95_latency_seconds"]
METRIC_KEYS = ["solvability_accuracy", "clarity_f1", "technical_routing_f1", "citation_hit_rate", "avg_cost_usd_per_ticket"]
MAX_WORDS = 1200
_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _type_ok(v, t):
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def validate(obj, schema, path="$"):
    """Minimal JSON-schema check (type, required, enum, min/max, properties, items, additionalProperties=false)."""
    t = schema.get("type")
    if t and not any(_type_ok(obj, x) for x in (t if isinstance(t, list) else [t])):
        return [f"{path}: expected {t}, got {type(obj).__name__}"]
    if obj is None:
        return []
    errs = []
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} not in {schema['enum']}")
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if "minimum" in schema and obj < schema["minimum"]:
            errs.append(f"{path}: {obj} < {schema['minimum']}")
        if "maximum" in schema and obj > schema["maximum"]:
            errs.append(f"{path}: {obj} > {schema['maximum']}")
    if isinstance(obj, dict):
        errs += [f"{path}: missing '{k}'" for k in schema.get("required", []) if k not in obj]
        if schema.get("additionalProperties") is False:
            errs += [f"{path}: unexpected key '{k}'" for k in obj if k not in schema.get("properties", {})]
        for k, sub in schema.get("properties", {}).items():
            if k in obj:
                errs += validate(obj[k], sub, f"{path}.{k}")
    if isinstance(obj, list) and "items" in schema:
        for i, it in enumerate(obj):
            errs += validate(it, schema["items"], f"{path}[{i}]")
    return errs


def word_count(md: str) -> int:
    md = re.sub(r"```.*?```", "", md, flags=re.S)            # code blocks
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)           # comments
    md = "\n".join(l for l in md.splitlines() if not l.lstrip().startswith("|"))  # tables
    return len(re.findall(r"\b\w+\b", md))


def check_report(path: Path, metrics: dict | None):
    errs = []
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        return ["report.md: must start with the YAML front-matter block (--- ... ---)"]
    fm, body = m.groups()
    keys = dict(re.findall(r"^(\w+):\s*(.*?)\s*(?:#.*)?$", fm, re.M))
    for k in FRONT_MATTER_KEYS:
        if k not in keys:
            errs.append(f"report.md front-matter: missing '{k}'")
        elif k != "extensions_built" and keys[k] in ('""', "[]", ""):
            errs.append(f"report.md front-matter: '{k}' is empty")

    heads = [l.strip() for l in body.splitlines() if re.match(r"^## ", l)]
    if heads != REPORT_HEADINGS:
        missing = [h for h in REPORT_HEADINGS if h not in heads]
        extra = [h for h in heads if h not in REPORT_HEADINGS]
        errs.append(f"report.md: '##' headings must be exactly the 7 from the template, in order. "
                    f"missing={missing} extra={extra}")
    if re.search(r"^###\s", body, re.M):
        errs.append("report.md: do not use ### headings; keep to the 7 ## sections")
    sections = re.split(r"^(## .*)$", body, flags=re.M)
    sec = {sections[i].strip(): sections[i + 1] for i in range(1, len(sections) - 1, 2)}
    for h, limit in SECTION_WORD_LIMITS.items():
        if h in sec and (n := word_count(sec[h])) > limit:
            errs.append(f"report.md: '{h}' has {n} words (limit {limit}, not counting code blocks and tables)")
    tech_rows = [l for l in sec.get("## 5. Techniques and why", "").splitlines()
                 if l.strip().startswith("|") and not re.match(r"^\|\s*(Technique|-)", l.strip())]
    if len(tech_rows) > MAX_TECHNIQUE_ROWS:
        errs.append(f"report.md: section 5 table has {len(tech_rows)} rows (max {MAX_TECHNIQUE_ROWS})")
    if "```mermaid" not in body:
        errs.append("report.md: section 2 needs a ```mermaid diagram")
    if re.search(r"<(?!!--)[a-zA-Z][^>]*>", re.sub(r"```.*?```", "", body, flags=re.S)):
        errs.append("report.md: HTML tags are not allowed")
    if re.search(r"!\[[^\]]*\]\(", body):
        errs.append("report.md: images are not allowed")
    if "<!--" in body:
        errs.append("report.md: delete the template comments")
    if (n := word_count(body)) > MAX_WORDS:
        errs.append(f"report.md: {n} words (limit {MAX_WORDS}, not counting code blocks and tables)")

    if metrics:  # section 6 table and front-matter must agree with metrics.json
        sec8 = body.split("## 6. Results", 1)[-1].split("## 7.", 1)[0]  # section 6 table
        for k, v in metrics.items():
            row = re.search(rf"^\|\s*{k}\s*\|\s*([0-9.]+)\s*\|", sec8, re.M)
            if not row:
                errs.append(f"report.md section 6: no value for '{k}'")
            elif abs(float(row.group(1)) - v) > 1e-4:
                errs.append(f"report.md section 6: {k}={row.group(1)} but metrics.json says {v}")
        try:
            if abs(float(keys.get("avg_cost_usd_per_ticket", "nan")) - metrics["avg_cost_usd_per_ticket"]) > 1e-4:
                errs.append("report.md front-matter avg_cost_usd_per_ticket does not match metrics.json")
        except ValueError:
            errs.append("report.md front-matter avg_cost_usd_per_ticket is not a number")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", default="submission")
    ap.add_argument("--predictions", help="optional: a predictions .jsonl to check against prediction.schema.json")
    a = ap.parse_args()
    sub = Path(a.submission)
    errors, metrics = [], None

    mpath = sub / "metrics.json"
    if not mpath.exists():
        errors.append(f"{mpath} not found")
    else:
        try:
            mj = json.loads(mpath.read_text(encoding="utf-8"))
            schema = json.loads((ROOT / "data/schema/metrics.schema.json").read_text(encoding="utf-8"))
            errs = validate(mj, schema)
            errors += [f"metrics.json: {e}" for e in errs]
            if not errs:
                metrics = {k: mj["metrics"][k] for k in METRIC_KEYS}
                errors += [f"metrics.json: {k} must be rounded to 4 decimals"
                           for k, v in metrics.items() if round(v, 4) != v]
        except json.JSONDecodeError as e:
            errors.append(f"metrics.json: invalid JSON ({e})")

    rpath = sub / "report.md"
    errors += check_report(rpath, metrics) if rpath.exists() else [f"{rpath} not found"]

    extra = [p.name for p in sub.iterdir() if p.name not in ("report.md", "metrics.json")] if sub.exists() else []
    if extra:
        errors.append(f"{sub}/ must contain only report.md and metrics.json (found also: {extra})")

    if a.predictions:
        pschema = json.loads((ROOT / "data/schema/prediction.schema.json").read_text(encoding="utf-8"))
        for i, line in enumerate(open(a.predictions, encoding="utf-8")):
            if line.strip():
                p = json.loads(line)
                errors += [f"predictions line {i + 1} ({p.get('ticket_id')}): {e}" for e in validate(p, pschema)]

    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for e in errors[:50]:
            print("  -", e)
        sys.exit(1)
    print("OK: report.md and metrics.json have the right format.")


if __name__ == "__main__":
    main()
