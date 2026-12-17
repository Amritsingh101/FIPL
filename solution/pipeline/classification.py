"""Module classification (R6) and the AI-handling decision (R1).

Module: the client's portal choice is NOT trusted (it is wrong in many past tickets). The module is
chosen from, in order of strength:
  1. error-code prefix (FIN-, INV-, SAL-, PRC-, HR-);
  2. the module of the relevant sources found by retrieval;
  3. similarity of the ticket words to a word profile of each module (built from module notes and
     past tickets that carry an error code);
  4. the portal choice, only as a tie-break.

AI handling: a ticket is *not* for the AI when it is a request for training, a new feature or
project, data migration, licence/pricing, or client-side hardware. This is separate from whether
the knowledge base contains an answer: a genuine problem with no documented fix is still a support
problem (it is answered with "no verified solution" and routed to people).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from ..config import ALL_MODULES, MODULES
from ..ingestion.loader import Source
from ..retrieval.bm25 import BM25Index
from ..utils.text import code_prefix_module, tokenize
from .preprocessing import PreprocessedTicket

# ----------------------------------------------------------------------------------------------
# Module classification
# ----------------------------------------------------------------------------------------------


def _word_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if not t.startswith(("code:", "ver:", "hf:"))]


@dataclass
class ModuleResult:
    module: str
    scores: dict[str, float] = field(default_factory=dict)
    basis: str = "none"            # error_code | retrieval | profile | declared | none

    def top(self, n: int = 3) -> list[tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda kv: -kv[1])[:n]


class ModuleClassifier:
    # weights of the evidence types; design assumptions, documented in the README
    W_CODE = 1.5
    W_VOTES = 1.0
    W_PROFILE = 1.0
    W_DECLARED = 0.05
    MIN_SCORE = 0.12                 # below this nothing points to an ERP module -> "other"

    def __init__(self, sources: list[Source], bm25: BM25Index):
        self.bm25 = bm25
        self.profiles: dict[str, dict[str, float]] = {m: {} for m in MODULES}
        trusted = [s for s in sources if s.module in MODULES and (s.source_type == "module_note" or s.error_codes)]
        for s in trusted:
            text = s.symptom_text + " " + s.answer_text
            for tok, c in Counter(_word_tokens(text)).items():
                self.profiles[s.module][tok] = self.profiles[s.module].get(tok, 0.0) + (1 + math.log(c)) * bm25.idf_of(tok)
        self._norms = {m: math.sqrt(sum(v * v for v in p.values())) or 1.0 for m, p in self.profiles.items()}
        # Past tickets without an error code get a module from their words, not from the unreliable portal label.
        for s in sources:
            if s.source_type == "ticket" and s.module is None:
                res = self.profile_scores(s.symptom_text + " " + s.answer_text)
                best = max(res, key=res.get)
                s.module = best if res[best] >= self.MIN_SCORE else None

    def profile_scores(self, text: str) -> dict[str, float]:
        counts = Counter(_word_tokens(text))
        vec = {t: (1 + math.log(c)) * self.bm25.idf_of(t) for t, c in counts.items()}
        qn = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        out = {}
        for m, prof in self.profiles.items():
            dot = sum(v * prof.get(t, 0.0) for t, v in vec.items())
            out[m] = dot / (qn * self._norms[m])
        return out

    def classify(self, pre: PreprocessedTicket, votes: list[tuple[str, float]] | None = None) -> ModuleResult:
        scores = {m: 0.0 for m in MODULES}
        prefixes = {code_prefix_module(c) for c in pre.codes} - {None}
        for m in prefixes:
            scores[m] += self.W_CODE / max(1, len(prefixes))
        for m, w in (votes or []):
            if m in scores:
                scores[m] += self.W_VOTES * w
        for m, v in self.profile_scores(pre.text).items():
            scores[m] += self.W_PROFILE * v
        if pre.declared_module in scores:
            scores[pre.declared_module] += self.W_DECLARED
        best = max(scores, key=lambda m: (scores[m], m))
        if scores[best] < self.MIN_SCORE:
            return ModuleResult("other", scores, "none")
        main_basis = "error_code" if prefixes else ("retrieval" if votes else "profile")
        return ModuleResult(best, scores, main_basis)


# ----------------------------------------------------------------------------------------------
# AI handling (R1)
# ----------------------------------------------------------------------------------------------

NOT_AI_PATTERNS: dict[str, re.Pattern] = {
    "training": re.compile(r"\b(train(?:ing|ed)?|workshop|course|webinar|tutorial|orientation|teach us)\b", re.I),
    "new_feature": re.compile(
        r"\b(?:build|develop|implement|customi[sz]e|automate)\b[^.\n]{0,50}\b(?:new|feature|dashboard|screen|app|portal|module|integration|connector|coupon|workflow)\b"
        r"|\bnew\s+(?:feature|dashboard|screen|report|module|integration|connection|connector|interface|workflow|functionality|customi[sz]ation)\b"
        r"|\b(?:integrat(?:e|ion)|connect)\b[^.\n]{0,30}\b(?:webshop|web shop|website|shop|api|app)\b", re.I),
    "migration": re.compile(r"\b(?:migrat(?:e|ion)|move|bring|transfer)\b[^.\n]{0,40}\b(?:years?\b|old system|legacy|previous system|historic)", re.I),
    "commercial": re.compile(
        r"\b(?:licen[cs]es?|renewals?|subscription|pricing|annual (?:fee|cost)|amc|support contract|upgrade cost|"
        r"how much (?:does|will|would|is)|quotation for (?:the )?(?:software|licen[cs]e|users?))\b", re.I),
    "client_it": re.compile(
        r"\b(?:vpn|scanner|keyboard|mouse|laptop|wi-?fi|router|toner|ethernet|monitor|projector|antivirus|usb|"
        r"hardware|network drive|windows update|internet (?:is )?down)\b", re.I),
}
# Categories that make the module "other" (not about an ERP function at all).
NON_ERP_CATEGORIES = {"training", "commercial", "client_it", "migration"}


@dataclass
class AIHandling:
    solvable: bool
    confidence: float
    reason: str
    category: str = "support_problem"


def assess_ai_handling(pre: PreprocessedTicket, known_code: bool, kb_out_of_scope: bool,
                       answer_found: bool, relevance: float) -> AIHandling:
    """Decide whether this is an ordinary support problem the assistant should attempt.

    known_code        an error code in the ticket also appears in the knowledge base
    kb_out_of_scope   the best matching past ticket was a training/project/hardware/pricing ticket
    answer_found      retrieval found sources relevant enough to base a solution on
    relevance         0..1 strength of the best source
    """
    hits = [name for name, pat in NOT_AI_PATTERNS.items() if pat.search(pre.text)]
    if pre.codes and known_code:
        hits = [h for h in hits if h in ("training", "commercial")]      # a known error code means a real fault
    if hits:
        strong = len(hits) > 1 or kb_out_of_scope
        return AIHandling(False, 0.9 if strong else 0.8,
                          f"Request looks like {hits[0].replace('_', ' ')}, not a fault the assistant can fix.", hits[0])
    if kb_out_of_scope and not answer_found and not pre.codes:
        return AIHandling(False, 0.6, "Matches past requests that support passed to other teams.", "kb_out_of_scope")
    if answer_found:
        return AIHandling(True, round(0.6 + 0.35 * relevance, 3), "Matches documented problems in the knowledge base.")
    return AIHandling(True, 0.45, "Looks like a genuine support problem, but no documented solution was found.")


def other_module_from_category(category: str) -> bool:
    return category in NON_ERP_CATEGORIES


def valid_module(m: str | None) -> str:
    return m if m in ALL_MODULES else "other"
