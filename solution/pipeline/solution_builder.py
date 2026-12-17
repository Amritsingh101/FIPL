"""Deterministic construction of `solution` and `technical_solution` from retrieved sources.

Everything here is taken from the knowledge base text. Nothing is generated, so nothing can be invented.
This builder is also the safe fallback when the LLM is unavailable or returns something unusable.

Security: `build_public_solution` only reads `Source.public_sentences` and note text. For tickets that need a
developer it writes a neutral summary and keeps only follow-up sentences that name a business actor
(support, stores, finance ...) and contain no technical identifiers. The developer part
(`Source.dev_sentences`, resolution steps of developer tickets) is read only by `build_technical_solution`.
"""
from __future__ import annotations

import re

from ..ingestion.loader import Source, clean_sentence, is_technical_text
from ..retrieval.hybrid import Candidate
from .evidence import Evidence, relevance_from_logit

MAX_STEPS = 6
ACTOR_START_RE = re.compile(
    r"^(ask|support|stores|store|finance|payroll|hr|sales|buyer|admin|the (?:buyer|finance|stores|support|hr))\b", re.I)
COMPONENT_RE = re.compile(r"\b[A-Z][A-Z0-9]{2,}_[A-Z0-9_]+\b|\b[a-z]+(?:-[a-z]+)*-(?:worker|handler|renderer|spooler|refresher|"
                          r"service|queue|cache|job|daemon|scheduler)\b|\bHF-\d+(?:\.\d+)+-\d+\b")


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = re.sub(r"\W+", " ", it.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _note_parts(src: Source) -> tuple[str, list[str]]:
    """'Problem: fix; more fix' -> ('Problem', ['Fix', 'More fix'])."""
    text = src.symptom_text.strip()
    if ":" in text:
        problem, fix = text.split(":", 1)
        parts = [p.strip() for p in re.split(r";|\.\s+", fix) if p.strip()]
        return problem.strip(), [clean_sentence(p) for p in parts]
    return text, [clean_sentence(text)]


def _ticket_public_parts(src: Source) -> tuple[str, list[str]]:
    sents = [clean_sentence(s) for s in src.public_sentences]
    if not sents:
        return src.record.get("root_cause", ""), []
    summary, steps = sents[0], sents[1:]
    if not steps:
        steps = [clean_sentence(s) for s in (src.record.get("resolution_steps") or [])]
    return summary, steps


def _audience_for(src: Source) -> str:
    role = (src.record.get("resolved_by_role") or "").lower()
    return role if role in ("support", "functional") else "support"


def build_public_solution(ev: Evidence, module: str, requires_technical: bool, unclear: bool) -> dict:
    """The safe-to-show solution. Never contains developer-only content."""
    steps: list[str] = []
    if requires_technical:
        steps.append("Please wait for the technical team to confirm before repeating the action or creating duplicate entries.")
        for cand in ev.used:
            src = cand.source
            if src.kind == "developer":
                for s in (clean_sentence(x) for x in src.public_sentences[1:]):
                    if ACTOR_START_RE.match(s) and not is_technical_text(s):
                        steps.append(s)
            else:
                steps.extend(_source_steps(src))
        summary = f"This looks like a technical problem in the {module.replace('_', ' ')} module. It has been escalated to the technical team."
        audience = "client"
    else:
        # Developer tickets never feed a normal solution, even when routing was downgraded: their follow-up
        # sentences can still describe technical actions.
        summary_parts: list[str] = []
        usable = [c for c in ev.used if c.source.kind != "developer"]
        for cand in usable:
            s, st = _source_steps_with_summary(cand.source)
            summary_parts.append(s)
            steps.extend(st)
        if usable:
            summary = summary_parts[0]
            audience = _audience_for(usable[0].source)
        else:
            summary = "This problem may need the technical team. No client-safe fix is documented for it."
            steps.append("Send the ticket to functional support with the exact error message and the record reference.")
            audience = "support"
    if unclear:
        steps.insert(0, "Ask the client for the missing information listed with this ticket before acting; treat the steps below as a likely cause only.")
    steps = _dedupe(steps)[:MAX_STEPS]
    return {"summary": summary, "steps": steps, "audience": audience}


def _source_steps(src: Source) -> list[str]:
    return _source_steps_with_summary(src)[1]


def _source_steps_with_summary(src: Source) -> tuple[str, list[str]]:
    if src.source_type == "module_note":
        problem, fixes = _note_parts(src)
        return problem + ".", fixes
    summary, steps = _ticket_public_parts(src)
    return summary, steps


def build_no_evidence_solution() -> dict:
    return {
        "summary": "No documented solution was found in the knowledge base for this problem. No fix is proposed because it would be a guess.",
        "steps": [
            "Collect the exact error message or screenshot, the record reference and the dates involved.",
            "Send the ticket with that evidence to functional support for investigation. Do not change data or settings on a guess.",
        ],
        "audience": "support",
    }


def build_technical_solution(ev: Evidence) -> dict | None:
    """The developer fix, copied from the developer tickets that were used as evidence."""
    dev = [c.source for c in ev.used if c.source.kind == "developer" and c.source.technical]
    if not dev:
        return None
    root = " ".join(_dedupe([s.technical["root_cause"] for s in dev if s.technical["root_cause"]]))
    steps: list[str] = []
    components: list[str] = []
    for s in dev:
        tech = s.technical
        steps.extend(clean_sentence(x) for x in tech["fix_sentences"])
        steps.extend(clean_sentence(x) for x in tech["resolution_steps"])
        components.extend(COMPONENT_RE.findall(" ".join(tech["fix_sentences"] + tech["resolution_steps"])))
    return {
        "root_cause_hypothesis": f"{root} (hypothesis from similar past ticket(s): {', '.join(s.id for s in dev)}; confirm before changing anything.)",
        "fix_steps": _dedupe(steps),
        "affected_components": sorted(set(components)),
    }


def citation_entries(ev: Evidence, extra: Candidate | None, limit: int) -> list[dict]:
    """Citations for the sources actually used. Quotes only come from public text, never developer text."""
    out: list[dict] = []
    seen: set[str] = set()
    for cand in ev.used + ([extra] if extra else []):
        src = cand.source
        pid = src.parent_id
        if pid in seen:
            continue
        seen.add(pid)
        quote = None
        if src.source_type == "module_note":
            quote = src.symptom_text[:480]
        elif src.kind != "developer" and src.public_sentences:
            quote = " ".join(src.public_sentences)[:480]
        out.append({"source_type": src.source_type, "id": pid,
                    "relevance": round(relevance_from_logit(cand.rerank_logit), 3), "quote": quote})
        if len(out) >= limit:
            break
    return out
