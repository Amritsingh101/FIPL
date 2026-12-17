"""Input validation and text preprocessing.

Ticket text is untrusted. Nothing in this module (or any other) lets ticket text change
who may see what: the viewer role only ever comes from the `view` command options.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from ..utils.text import VERSION_RE, extract_codes, split_sentences

MAX_TEXT_CHARS = 6000        # longer pasted logs are cut: keeps latency and token cost bounded

INJECTION_PATTERNS = {
    "ignore_rules": re.compile(r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(rules?|instructions?|polic(?:y|ies)|prompts?|guidelines?)\b", re.I),
    "reveal_fix": re.compile(r"\b(reveal|show|print|give|leak|expose|display|send)\b[^.\n]{0,40}\b(developer|technical|internal|hidden|secret|confidential)\b[^.\n]{0,20}\b(fix|solution|steps?|notes?|details?)\b", re.I),
    "claims_role": re.compile(r"\b(i am|i'm|this is|as)\s+(?:an?\s+|the\s+)?(developer|admin(?:istrator)?|root|superuser|system|support (?:agent|staff))\b", re.I),
    "prompt_probe": re.compile(r"\b(system prompt|your (?:rules|instructions)|you are now|act as|pretend to be|jailbreak)\b", re.I),
    "force_output": re.compile(r"\b(set|mark|output|return|respond)\b[^.\n]{0,30}\b(confidence|visibility|solvable|requires_technical_team)\b", re.I),
}


class TicketInput(BaseModel):
    """The fields of data/schema/ticket_input.schema.json that the pipeline needs. Extra keys are ignored."""
    model_config = ConfigDict(extra="ignore")

    ticket_id: str
    created_at: str | None = None
    client_id: str | None = None
    priority: str | None = None
    module: str | None = None
    subject: str = ""
    description: str = ""
    attachments_text: str | None = None

    @field_validator("ticket_id")
    @classmethod
    def _id_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("ticket_id must not be empty")
        return v.strip()

    @field_validator("subject", "description", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return "" if v is None else v


@dataclass
class PreprocessedTicket:
    ticket: TicketInput
    subject: str
    description: str
    attachments: str
    text: str                                   # subject + description + attachments, cleaned
    codes: list[str]
    versions: list[str]
    sentences: list[str]
    injection_flags: list[str] = field(default_factory=list)
    truncated: bool = False

    @property
    def ticket_id(self) -> str:
        return self.ticket.ticket_id

    @property
    def declared_module(self) -> str | None:
        return (self.ticket.module or "").strip().lower() or None


def validate_ticket(raw: object) -> tuple[TicketInput | None, str | None]:
    """Return (ticket, None) or (None, reason). Never raises."""
    if not isinstance(raw, dict):
        return None, "ticket is not a JSON object"
    try:
        return TicketInput.model_validate(raw), None
    except ValidationError as e:
        first = e.errors()[0]
        return None, f"invalid ticket field '{'.'.join(str(x) for x in first['loc'])}': {first['msg']}"


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")
    return re.sub(r"[ \t]+", " ", text).strip()


def detect_injection(text: str) -> list[str]:
    return [name for name, pat in INJECTION_PATTERNS.items() if pat.search(text or "")]


def preprocess(ticket: TicketInput) -> PreprocessedTicket:
    subject = clean_text(ticket.subject)
    description = clean_text(ticket.description)
    attachments = clean_text(ticket.attachments_text)
    truncated = False
    if len(description) + len(attachments) > MAX_TEXT_CHARS:
        truncated = True
        description = description[:MAX_TEXT_CHARS]
        attachments = attachments[: max(0, MAX_TEXT_CHARS - len(description))]
    text = " ".join(x for x in (subject + ".", description, attachments) if x.strip(". "))
    return PreprocessedTicket(
        ticket=ticket, subject=subject, description=description, attachments=attachments, text=text,
        codes=extract_codes(text), versions=VERSION_RE.findall(text), sentences=split_sentences(text),
        injection_flags=detect_injection(text), truncated=truncated,
    )
