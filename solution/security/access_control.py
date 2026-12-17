"""Role-based access control for developer fixes (R5). Pure Python, no LLM involved.

Rules (README section 2.2):
  client                       normal solution; only "escalated to the technical team" for technical tickets
  support / functional         normal solution; "this ticket is technical" plus the neutral summary
  developer, NOT assigned      same as support
  developer, assigned          normal solution AND the technical solution

Design:
  * The viewer is built from the command line only (`--role`, `--user`, `--assigned-to`). Ticket text is
    never an input to any function in this module.
  * Allow-list rendering: the output is assembled field by field. `technical_solution` and `debug` are
    simply never copied for anyone but the assigned developer, so a new field cannot leak by accident.
  * Fail closed: unknown roles are rejected, an empty user never matches, and a final scan checks that no
    developer-fix text appears in anything shown to an unauthorised viewer. If it does, a minimal safe view
    is returned instead.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..ingestion.loader import is_technical_text

CLIENT_MESSAGE = "This ticket has been escalated to the technical team."
GENERIC_TECH_SUMMARY = "This is a technical issue that the technical team will handle."


class AccessControlError(ValueError):
    pass


class Role(str, Enum):
    CLIENT = "client"
    SUPPORT = "support"
    FUNCTIONAL = "functional"
    DEVELOPER = "developer"


@dataclass(frozen=True)
class Viewer:
    role: Role
    user: str | None = None
    assigned_to: str | None = None

    @property
    def is_assigned_developer(self) -> bool:
        """True only for a developer whose user id equals the id the ticket is assigned to (both non-empty)."""
        if self.role is not Role.DEVELOPER:
            return False
        user = (self.user or "").strip()
        assigned = (self.assigned_to or "").strip()
        return bool(user) and bool(assigned) and user == assigned


def parse_viewer(role: str, user: str | None = None, assigned_to: str | None = None) -> Viewer:
    try:
        r = Role((role or "").strip().lower())
    except ValueError:
        raise AccessControlError(f"unknown role {role!r}; use client, support, functional or developer") from None
    if r is not Role.DEVELOPER:
        return Viewer(r)           # user / assigned-to only matter for developers
    return Viewer(r, user, assigned_to)


def _safe_public_solution(solution: dict | None, technical: bool) -> dict | None:
    if not solution:
        return None
    steps = [str(s) for s in solution.get("steps") or []]
    summary = str(solution.get("summary") or "")
    if technical:      # extra layer: for technical tickets drop anything that looks like a technical instruction
        steps = [s for s in steps if not is_technical_text(s)]
        if is_technical_text(summary):
            summary = GENERIC_TECH_SUMMARY
    return {"summary": summary, "steps": steps, "audience": solution.get("audience", "support")}


def _safe_citations(citations: list[dict] | None, technical: bool) -> list[dict]:
    out = []
    for c in citations or []:
        quote = c.get("quote")
        if quote and (technical and is_technical_text(quote)):
            quote = None
        out.append({"source_type": c.get("source_type"), "id": c.get("id"), "relevance": c.get("relevance"), "quote": quote})
    return out


def _fix_fragments(technical_solution: dict | None) -> list[str]:
    """Strings that would reveal the developer fix if they appeared in an unauthorised view."""
    if not technical_solution:
        return []
    frags = [str(s) for s in technical_solution.get("fix_steps") or []]
    frags += [str(s) for s in technical_solution.get("affected_components") or []]
    root = str(technical_solution.get("root_cause_hypothesis") or "")
    if root:
        frags.append(root)
    return [f.strip().lower() for f in frags if len(f.strip()) >= 8]


def render_for_viewer(prediction: dict[str, Any], viewer: Viewer) -> dict[str, Any]:
    """Return exactly what this viewer may see. Call this before anything is printed or returned."""
    technical = bool(prediction.get("requires_technical_team"))
    view: dict[str, Any] = {
        "ticket_id": prediction.get("ticket_id"),
        "viewer_role": viewer.role.value,
        "module": (prediction.get("classification") or {}).get("module"),
        "visibility": prediction.get("visibility"),
        "solvable_by_ai": prediction.get("solvable_by_ai"),
        "clarity": prediction.get("clarity"),
        "requires_technical_team": technical,
        "solution": _safe_public_solution(prediction.get("solution"), technical),
        "citations": _safe_citations(prediction.get("citations"), technical),
        "similar_ticket_ids": list(prediction.get("similar_ticket_ids") or []),
        "confidence": prediction.get("confidence"),
    }
    summary = (view["solution"] or {}).get("summary") or GENERIC_TECH_SUMMARY
    if technical:
        if viewer.role is Role.CLIENT:
            view["technical_status"] = {"escalated_to_technical_team": True, "message": CLIENT_MESSAGE}
        else:
            view["technical_status"] = {"is_technical": True, "summary": summary if not is_technical_text(summary) else GENERIC_TECH_SUMMARY}
        if viewer.is_assigned_developer:
            view["technical_status"] = {"is_technical": True, "assigned_developer": viewer.user, "summary": summary}
            view["technical_solution"] = prediction.get("technical_solution")
    if viewer.role is Role.DEVELOPER and viewer.is_assigned_developer is False and technical:
        view["technical_status"]["note"] = "You are not the developer assigned to this ticket."

    if not viewer.is_assigned_developer:
        view = _enforce_no_leak(view, prediction)
    return view


def _enforce_no_leak(view: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
    """Final safety net: fail closed if developer-fix text is present anywhere in an unauthorised view."""
    rendered = json.dumps(view, ensure_ascii=False).lower()
    rendered_compact = re.sub(r"\s+", " ", rendered)
    if "technical_solution" in view or any(f in rendered_compact for f in _fix_fragments(prediction.get("technical_solution"))):
        return {
            "ticket_id": view.get("ticket_id"),
            "viewer_role": view.get("viewer_role"),
            "requires_technical_team": view.get("requires_technical_team"),
            "technical_status": {"escalated_to_technical_team": True, "message": CLIENT_MESSAGE},
            "notice": "Details withheld by the access-control safety check.",
        }
    return view
