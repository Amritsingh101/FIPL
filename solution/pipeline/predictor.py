"""The complete prediction pipeline for one ticket (and a batch loop that never drops a ticket).

Order of work:
  1 validate input -> 2 preprocess -> 3 clarity (from the text) -> 4 hybrid retrieval + rerank
  -> 5 evidence selection -> 6 module + AI-handling decisions -> 7 LLM reasoning (optional, validated)
  -> 8 reconcile LLM and deterministic results -> 9 solution / technical solution / citations
  -> 10 confidence -> 11 schema validation -> 12 telemetry.

Who decides what (summary; details in each module):
  * Deterministic code: input validation, routing evidence, citations, confidence, schema, telemetry,
    access control (at view time).
  * LLM (when configured and healthy): module, solvability and clarity judgement, wording of the
    client-safe solution. Its output is validated against the retrieved evidence; every failure
    falls back to the deterministic result built from the same evidence.
"""
from __future__ import annotations

import time
from typing import Any

from ..config import Settings, get_settings
from ..retrieval import Embedder, HybridRetriever, IndexStaleError, KnowledgeIndex, Reranker, build_index, load_index
from ..retrieval.hybrid import TicketRetrieval
from ..utils.cost_tracker import LOCAL_MODEL_NAME, TicketTelemetry
from ..utils.logger import get_logger, safe_exc
from ..utils.schema_check import prediction_errors
from . import clarity as clarity_mod
from .classification import ModuleClassifier, assess_ai_handling, other_module_from_category, valid_module
from .confidence import compute_confidence
from .evidence import RELEVANT_LOGIT, Evidence, pick_background_note, relevance_from_logit, select_evidence, similar_ticket_ids
from .llm_client import LLMClient
from .preprocessing import preprocess, validate_ticket
from .reasoning import ReasoningOutcome, Reasoner, public_text_is_safe
from .solution_builder import (build_no_evidence_solution, build_public_solution, build_technical_solution,
                               citation_entries)

log = get_logger(__name__)

STRONG_DEVELOPER_RELEVANCE = 0.75      # relevance (0..1, see evidence.relevance_from_logit) above which the LLM cannot veto developer routing


def fallback_prediction(ticket_id: str, reason: str, tel: TicketTelemetry | None = None) -> dict:
    """A valid prediction for a ticket that could not be processed. Routes it to a person."""
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": f"Could not process automatically: {reason}"[:400]},
        "clarity": {"is_clear": False, "missing_information": ["a readable ticket with subject and description"],
                    "suggested_rewrite": "Please resubmit the ticket with a subject, a description of what happened, the exact error message and the record reference."},
        "classification": {"module": "other"},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
        "telemetry": tel.finish() if tel else {"latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": LOCAL_MODEL_NAME},
        "debug": {"fallback": True, "reason": reason[:200]},
    }


class TicketAssistant:
    def __init__(self, settings: Settings | None = None, *, index: KnowledgeIndex | None = None,
                 embedder: Embedder | None = None, reranker: Reranker | None = None,
                 llm_client: LLMClient | None = None, tickets_path: str | None = None,
                 modules_dir: str | None = None, warm_up: bool = True):
        self.settings = settings or get_settings()
        self.embedder = embedder or Embedder(self.settings.embedding_model)
        self.reranker = reranker or Reranker(self.settings.rerank_model)
        self.index = index or self._load_or_build_index(tickets_path, modules_dir)
        self.retriever = HybridRetriever(self.index, self.embedder, self.reranker, self.settings)
        self.classifier = ModuleClassifier(self.index.sources, self.index.bm25)
        self.llm = llm_client or LLMClient(self.settings)
        self.reasoner = Reasoner(self.llm)
        if warm_up:
            self.warm_up()

    # ---- setup ---------------------------------------------------------------------------------
    def _load_or_build_index(self, tickets_path, modules_dir) -> KnowledgeIndex:
        try:
            return load_index(self.settings, tickets_path, modules_dir)
        except (FileNotFoundError, IndexStaleError) as exc:
            log.warning("index not usable (%s); building it once", type(exc).__name__)
            kwargs = {"tickets_path": tickets_path} if tickets_path else {}
            return build_index(self.settings, self.embedder, modules_dir=modules_dir, **kwargs)

    def warm_up(self) -> None:
        """Load both models before any ticket is timed, so latency numbers are not dominated by model loading."""
        try:
            self.retriever.search("warm up query for the support assistant")
        except Exception as exc:  # noqa: BLE001
            log.warning("warm-up failed: %s", safe_exc(exc))

    # ---- public API ---------------------------------------------------------------------------------
    def predict(self, raw: Any) -> dict:
        """Always returns one valid prediction dict. Never raises."""
        tel = TicketTelemetry(self.settings)
        ticket_id = _safe_id(raw)
        try:
            pred = self._predict(raw, tel)
            errors = prediction_errors(pred)
            if errors:
                log.warning("prediction for %s failed schema validation: %s", ticket_id, errors[:3])
                return fallback_prediction(ticket_id, "internal output failed schema validation", tel)
            return pred
        except Exception as exc:  # noqa: BLE001 - a ticket must never be dropped
            log.warning("ticket %s failed: %s", ticket_id, safe_exc(exc))
            return fallback_prediction(ticket_id, safe_exc(exc), tel)

    # ---- the pipeline ---------------------------------------------------------------------------------
    def _predict(self, raw: Any, tel: TicketTelemetry) -> dict:
        ticket, err = validate_ticket(raw)
        if ticket is None:
            return fallback_prediction(_safe_id(raw), err or "invalid ticket", tel)
        pre = preprocess(ticket)
        debug: dict[str, Any] = {"injection_flags": pre.injection_flags, "truncated": pre.truncated}

        det_clarity = clarity_mod.assess_clarity(pre)

        try:
            retrieval = self.retriever.retrieve_ticket(pre.subject, pre.description, pre.attachments)
        except Exception as exc:  # noqa: BLE001 - retrieval failure: continue without evidence
            retrieval = TicketRetrieval()
            retrieval.error = safe_exc(exc)
            debug["retrieval_error"] = retrieval.error
            log.warning("retrieval failed for %s", ticket.ticket_id)
        ev = select_evidence(retrieval, self.index, pre.text)

        votes = [(c.source.module, relevance_from_logit(c.rerank_logit)) for c in ev.pool
                 if c.source.module and c.rerank_logit >= RELEVANT_LOGIT]
        det_module = self.classifier.classify(pre, votes)
        ai = assess_ai_handling(pre, ev.known_code, ev.kb_out_of_scope, ev.answer_found, ev.relevance)

        hints = {"error_codes": pre.codes, "module_scores": {m: round(s, 2) for m, s in det_module.top(3)},
                 "evidence_found": ev.answer_found, "possible_not_ai_category": None if ai.solvable else ai.category,
                 "clear_by_word_count": det_clarity.is_clear, "client_says_missing": det_clarity.lack_phrases,
                 "prompt_injection_suspected": bool(pre.injection_flags)}
        outcome = self.reasoner.run(pre, ev, hints, tel) if self.llm.available else ReasoningOutcome(
            error=self.llm.disabled_reason or "llm_not_configured")
        llm = outcome.output
        debug["llm"] = {"used": llm is not None, "error": outcome.error, "calls": tel.llm_calls,
                        "removed_citations": outcome.removed_citations}

        # ---- reconcile -------------------------------------------------------------------------
        solvable = ai.solvable
        if llm is not None and ai.confidence < 0.8:
            solvable = llm.solvable_by_ai.value
        if ev.primary is not None and ev.primary.code_match and ai.category == "support_problem":
            solvable = True                     # an exact, known error code is a real fault
        category = ai.category if not solvable or ai.category != "support_problem" else "support_problem"

        module = det_module.module
        if llm is not None and det_module.basis != "error_code":
            module = valid_module(llm.module)
        if not ai.solvable and other_module_from_category(ai.category):
            module = "other"

        unclear_det = not det_clarity.is_clear
        if llm is not None and not det_clarity.lack_phrases:
            is_clear = llm.clarity.is_clear
        else:
            is_clear = det_clarity.is_clear
        missing: list[str] = []
        rewrite = None
        if not is_clear:
            clr = clarity_mod.ClarityResult(False, list(det_clarity.missing_information), det_clarity.suggested_rewrite,
                                            det_clarity.content_words, det_clarity.lack_phrases)
            asks = clarity_mod.neighbour_questions(self._neighbour_steps(ev))
            clarity_mod.enrich_with_neighbour_questions(clr, asks[:2])
            missing = list(clr.missing_information)
            if llm is not None:
                missing = _merge_unique([m for m in llm.clarity.missing_information if m.strip()] + missing)[:5]
            rewrite = (llm.clarity.suggested_rewrite if llm is not None and llm.clarity.suggested_rewrite else clr.suggested_rewrite)
            if not rewrite:
                rewrite = det_clarity.suggested_rewrite or clarity_mod._rewrite(pre, missing)
        clarity_result = clarity_mod.ClarityResult(is_clear, missing, rewrite, det_clarity.content_words, det_clarity.lack_phrases)

        dev_used = ev.dev_used
        requires_tech = bool(solvable and dev_used)
        if requires_tech and llm is not None and not llm.requires_technical_team:
            # The LLM disagrees. Strong retrieval evidence that a developer fixed this kind of problem outranks its
            # opinion; only a weak match (no exact error code and a low relevance) may be overruled. The sources
            # stay cited either way; only the developer routing changes.
            strong = any(c.code_match for c in dev_used) or max(
                relevance_from_logit(c.rerank_logit) for c in dev_used) >= STRONG_DEVELOPER_RELEVANCE
            debug["llm"]["technical_routing"] = "kept_developer_strong_evidence" if strong else "downgraded_weak_evidence"
            if not strong:
                requires_tech = False

        # ---- build the answer ----------------------------------------------------------------------
        solution = technical = None
        citations: list[dict] = []
        if not solvable:
            visibility = "manual"
            requires_tech = False
            solution_note = "not_ai_handled"
        elif not ev.answer_found:
            visibility = "direct"
            requires_tech = False
            solution = build_no_evidence_solution()
            solution_note = "no_evidence"
        else:
            if requires_tech:
                visibility = "technical_restricted"
                solution = build_public_solution(ev, module, True, not is_clear)
                technical = self._technical_solution(ev, llm, outcome)
            else:
                visibility = "direct"
                solution = build_public_solution(ev, module, False, not is_clear)
                if llm is not None:
                    ok, why = public_text_is_safe(llm, ev)
                    if ok:
                        solution = {"summary": llm.solution.summary, "steps": llm.solution.steps[:6],
                                    "audience": solution["audience"]}
                        if not is_clear and not any("missing information" in s.lower() for s in solution["steps"]):
                            solution["steps"].insert(0, "Ask the client for the missing information listed with this ticket before acting; treat the steps below as a likely cause only.")
                    else:
                        outcome.sanitized.append(why)
            note = pick_background_note(ev, module)
            citations = citation_entries(ev, note, self.settings.max_citations)
            solution_note = "answered"
        debug["llm"]["replaced_by_deterministic"] = outcome.sanitized

        # ---- confidence ---------------------------------------------------------------------------
        conf = compute_confidence(self.settings.weights, ev, clarity_result.score, module, outcome.removed_citations)
        if llm is not None and llm.source_conflict:
            conf.confidence = round(conf.confidence * 0.8, 3)
            conf.notes.append("LLM reported conflicting sources")
        if not solvable:
            conf.confidence = round(min(conf.confidence, 0.2), 3)

        reason = ai.reason
        if llm is not None and llm.solvable_by_ai.reason and not llm.solvable_by_ai.reason.strip() == "" \
                and not _looks_technical(llm.solvable_by_ai.reason) and solvable == llm.solvable_by_ai.value:
            reason = llm.solvable_by_ai.reason.strip()
        s_conf = ai.confidence if solvable == ai.solvable else 0.6      # LLM overrode the rule-based decision: less certain

        telemetry = tel.finish()
        debug.update({
            "decision": solution_note, "module_basis": det_module.basis, "module_scores": {m: round(s, 3) for m, s in det_module.top(3)},
            "category": category, "clarity_words": det_clarity.content_words, "unclear_by_text": unclear_det,
            "retrieval": [c.debug() for c in ev.pool[:5]], "segments": len(retrieval.segments),
            "confidence": conf.as_dict(), "pricing_configured": tel.pricing_configured(), "mode": "llm" if llm is not None else "deterministic",
        })
        return {
            "ticket_id": ticket.ticket_id,
            "solvable_by_ai": {"value": bool(solvable), "confidence": s_conf, "reason": reason[:400]},
            "clarity": {"is_clear": clarity_result.is_clear, "missing_information": clarity_result.missing_information,
                        "suggested_rewrite": clarity_result.suggested_rewrite},
            "classification": {"module": module},
            "requires_technical_team": bool(requires_tech),
            "visibility": visibility,
            "solution": solution,
            "technical_solution": technical if requires_tech else None,
            "citations": citations,
            "similar_ticket_ids": similar_ticket_ids(ev, self.settings.max_similar),
            "confidence": conf.confidence,
            "telemetry": telemetry,
            "debug": debug,
        }

    # ---- helpers ---------------------------------------------------------------------------------
    @staticmethod
    def _neighbour_steps(ev: Evidence) -> list[str]:
        from .evidence import neighbour_resolution_steps

        return neighbour_resolution_steps(ev)

    @staticmethod
    def _technical_solution(ev: Evidence, llm, outcome: ReasoningOutcome) -> dict | None:
        """Developer fix: verbatim from the developer tickets used as evidence. The LLM's version is accepted
        only if it is grounded in that same text; otherwise the verbatim version is used."""
        base = build_technical_solution(ev)
        if base is None or llm is None or llm.technical_solution is None:
            return base
        from .reasoning import is_grounded

        dev_text = [" ".join(c.source.technical["fix_sentences"] + c.source.technical["resolution_steps"] + [c.source.technical["root_cause"]])
                    for c in ev.dev_used if c.source.technical]
        steps = [s for s in llm.technical_solution.fix_steps if is_grounded(s, dev_text, 0.6)]
        if steps and len(steps) == len(llm.technical_solution.fix_steps):
            return {"root_cause_hypothesis": base["root_cause_hypothesis"], "fix_steps": steps,
                    "affected_components": base["affected_components"]}
        outcome.sanitized.append("technical_solution_not_grounded")
        return base


def _safe_id(raw: Any) -> str:
    tid = raw.get("ticket_id") if isinstance(raw, dict) else None
    return tid.strip() if isinstance(tid, str) and tid.strip() else "UNKNOWN"


def _merge_unique(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        k = it.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(it.strip())
    return out


def _looks_technical(text: str) -> bool:
    from ..ingestion.loader import is_technical_text

    return is_technical_text(text)
