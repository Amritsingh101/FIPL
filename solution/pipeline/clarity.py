"""Clarity detection (R2): does the ticket contain enough information to propose a reliable solution?

Two kinds of evidence are used:
  1. The client says what they are missing ("no sample with me", "I don't know which list"). This is
     explicit, so it makes the ticket unclear.
  2. The ticket has too little concrete detail. Detail is counted as the number of distinct content
     words after removing stop words, vague words ("help", "wrong", "pls", "check") and error codes.
     The threshold comes from the knowledge base: the past tickets that support had to ask questions
     about ("after asking, ..." in the solution) have at most 4 such words, all the others have 5 or more.

An error code alone does not make a ticket clear ("FIN-BANK-014 on upload pls check" is unclear).
A short ticket with real details is not unclear ("Closing the month. What order should we follow?").
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..utils.text import content_stems
from .preprocessing import PreprocessedTicket

MIN_CONTENT_WORDS = 5

LACK_RE = re.compile(
    r"(?:\b(?:don'?t|do not|didn'?t|dont|haven'?t|have not|cannot|can'?t|not able to)\s+"
    r"(?:have|know|remember|tell|say)\s+(?:the\s+|a\s+|an\s+|any\s+|which\s+|what\s+|our\s+|their\s+)?(?P<what>[^.;,!?\n]{3,60}))"
    r"|(?:\bno\s+(?P<what2>sample|example|screenshot|file|idea|details?|log|logs|copy)\b[^.;,!?\n]{0,30})"
    r"|(?:\b(?:not sure|unsure|unknown)\b\s*(?P<what3>[^.;,!?\n]{0,40}))"
    r"|(?:\bstill deciding\s+(?P<what4>[^.;,!?\n]{0,40}))",
    re.I,
)
ASK_PREFIX_RE = re.compile(r"^\s*ask\s+(?:for|which|whether|what|if|about)?\s*(?:the\s+)?", re.I)


@dataclass
class ClarityResult:
    is_clear: bool
    missing_information: list[str] = field(default_factory=list)
    suggested_rewrite: str | None = None
    content_words: int = 0
    lack_phrases: list[str] = field(default_factory=list)

    @property
    def score(self) -> float:
        """0..1 clarity used by the confidence formula."""
        if self.is_clear:
            return 1.0
        return max(0.25, 0.6 - 0.1 * len(self.missing_information))


def _tidy(fragment: str) -> str:
    return re.sub(r"\s+", " ", fragment).strip(" .,;:-")[:60]


def lack_phrases(text: str) -> list[str]:
    found: list[str] = []
    for m in LACK_RE.finditer(text or ""):
        what = _tidy(m.group("what") or m.group("what2") or m.group("what3") or m.group("what4") or "")
        found.append(what or "information not available to the client")
    return found


def assess_clarity(pre: PreprocessedTicket) -> ClarityResult:
    """Decide clear / unclear from the ticket text alone (retrieval is not needed for this decision)."""
    words = len(content_stems(pre.text))
    lacks = lack_phrases(pre.text)
    unclear = bool(lacks) or words < MIN_CONTENT_WORDS
    result = ClarityResult(is_clear=not unclear, content_words=words, lack_phrases=lacks)
    if unclear:
        result.missing_information = _generic_missing(pre, lacks)
        result.suggested_rewrite = _rewrite(pre, result.missing_information)
    return result


def _generic_missing(pre: PreprocessedTicket, lacks: list[str]) -> list[str]:
    missing: list[str] = [x for x in lacks if x]
    if not pre.codes and not re.search(r"\b(error|message|code)\b", pre.text, re.I):
        missing.append("exact error message or screenshot")
    if not re.search(r"\d", pre.text.replace("-", " ")):
        missing.append("document or record reference (for example order, bill or employee number)")
    if len(content_stems(pre.text)) < MIN_CONTENT_WORDS:
        missing.append("what you were doing and what you expected to happen")
        missing.append("when it started and whether it happens every time")
    return _dedupe(missing)[:5]


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        key = it.lower()
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def enrich_with_neighbour_questions(result: ClarityResult, questions: list[str]) -> None:
    """Add the questions support asked in similar past tickets (resolution steps starting with 'Ask ...')."""
    if result.is_clear:
        return
    existing = {m.lower() for m in result.missing_information}
    new = [f"Details support usually asks for in this case: {q}" for q in questions]
    new = [n for n in new if n.lower() not in existing]
    result.missing_information = (new + result.missing_information)[:5]


def neighbour_questions(resolution_steps: list[str]) -> list[str]:
    out = []
    for step in resolution_steps:
        if re.match(r"^\s*ask\b", step, re.I):
            q = ASK_PREFIX_RE.sub("", step).strip(" .")
            if q:
                out.append(q)
    return out


def _rewrite(pre: PreprocessedTicket, missing: list[str]) -> str:
    codes = ", ".join(pre.codes) if pre.codes else "[exact error message or code]"
    asks = "; ".join(m.split(": ", 1)[-1] for m in missing[:4]) or "the details above"
    return (
        f"Module or screen: [where it happens]. What I was doing: [action and the record, e.g. order/bill/employee number]. "
        f"What happened: [exact message] {codes}. What I expected: [expected result]. "
        f"Started: [date/time and whether it repeats]. Also include: {asks}."
    )
