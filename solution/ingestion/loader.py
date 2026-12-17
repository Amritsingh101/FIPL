"""Knowledge base ingestion: past tickets and module notes become `Source` objects.

Dataset facts this code relies on (checked against data/README.md and the files themselves):
  * There is no separate `technical_solution` field. The developer-only part of a fix is written
    inside `solution`, after the words "Assigned developer only:". `split_solution` separates it,
    so the rest of the system can only reach it through `Source.dev_sentences`.
  * The `module` label of a past ticket can be wrong or null, so it is not used as the module.
    A better signal is the prefix of the error code (FIN-, INV-, SAL-, PRC-, HR-).
  * Module notes are informal text: paragraphs plus "- " bullet lines. Every paragraph and bullet
    becomes one chunk with an ID like MOD-FINANCE#7, which is cited as MOD-FINANCE.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ..utils.text import code_prefix_module, extract_codes, split_sentences

DEV_MARKER_RE = re.compile(r"assigned developer only\s*:?\s*", re.I)

# Past tickets that were not product problems (training, quotes, projects, client hardware).
# They are recognised from how support closed them, not from ticket IDs.
OUT_OF_SCOPE_RE = re.compile(
    r"project team|account manager|client'?s (?:own )?(?:IT|network)|client IT|outside ERP|"
    r"no ERP document needed|not an ERP",
    re.I,
)

# Text that must never reach a non-developer: hotfix ids, config/table keys, service names, infra words.
TECHNICAL_TEXT_RE = re.compile(
    r"\bHF-\d|\b[A-Z][A-Z0-9]{2,}_[A-Z0-9_]+\b|\b[a-z]+(?:-[a-z]+)*-(?:worker|handler|renderer|spooler|refresher|"
    r"service|queue|cache|job|daemon|server|scheduler)\b|"
    r"\b(?:database|sql|server|restart(?:ed|ing)?|hotfix|patch(?:es|ed)?|trust store|cache|queue|"
    r"lock(?:ed|s)?|worker|daemon|stack ?trace|table|rows?|process(?:es)? id|kill(?:ed)?|deadlock|"
    r"blocking (?:task|session)|session|rebuild|repair|service)\b",
    re.I,
)


def is_technical_text(text: str) -> bool:
    return bool(TECHNICAL_TEXT_RE.search(text or ""))


def split_solution(solution: str) -> tuple[list[str], list[str]]:
    """Split a solution into (public sentences, developer-only sentences)."""
    public: list[str] = []
    dev: list[str] = []
    for sent in split_sentences(solution or ""):
        if DEV_MARKER_RE.search(sent):
            dev.append(DEV_MARKER_RE.sub("", sent).strip())
        else:
            public.append(sent)
    return public, dev


def clean_sentence(sent: str) -> str:
    """Remove history words such as 'after asking,' and capitalise the sentence."""
    s = re.sub(r"^\s*after asking,?\s*", "", sent.strip(), flags=re.I).strip()
    if s:
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".!?":
        s += "."
    return s


@dataclass
class Source:
    id: str                         # T-10001, or MOD-FINANCE#7 for a note chunk
    source_type: str                # "ticket" | "module_note"
    symptom_text: str               # what the problem looked like (ticket subject + description, or a note line)
    answer_text: str                # cause and PUBLIC fix text (never the developer part)
    kind: str                       # "standard" | "developer" | "out_of_scope" | "note"
    source_file: str = ""
    chunk_id: str = ""
    module: str | None = None       # best guess of the true module (not the portal label)
    error_codes: list[str] = field(default_factory=list)
    record: dict = field(default_factory=dict)
    public_sentences: list[str] = field(default_factory=list)
    dev_sentences: list[str] = field(default_factory=list)   # developer-only: only for technical_solution

    @property
    def parent_id(self) -> str:
        return self.id.split("#", 1)[0]

    @property
    def dense_text(self) -> str:
        """Text used for embeddings and for the cross-encoder. Contains no developer-only sentences."""
        if self.source_type == "module_note":
            return self.symptom_text
        return f"{self.symptom_text}\nCause: {self.record.get('root_cause', '')}\nFix: {' '.join(self.public_sentences)}"

    @property
    def technical(self) -> dict | None:
        """The developer fix as stored in the knowledge base (None for non-developer sources)."""
        if self.kind != "developer":
            return None
        return {
            "root_cause": self.record.get("root_cause", ""),
            "fix_sentences": list(self.dev_sentences),
            "resolution_steps": list(self.record.get("resolution_steps") or []),
        }

    def to_meta(self) -> dict:
        """Metadata persisted in the index (no developer text)."""
        return {"id": self.id, "source_type": self.source_type, "kind": self.kind, "module": self.module,
                "source_file": self.source_file, "chunk_id": self.chunk_id, "error_codes": self.error_codes}


def _ticket_source(rec: dict, filename: str) -> Source:
    public, dev = split_solution(rec.get("solution", ""))
    resolved_by = (rec.get("resolved_by_role") or "").lower()
    solution_text = rec.get("solution", "") or ""
    if dev or resolved_by == "developer":
        kind = "developer"
    elif OUT_OF_SCOPE_RE.search(solution_text):
        kind = "out_of_scope"
    else:
        kind = "standard"
    codes = list(rec.get("error_codes") or []) or extract_codes(
        f"{rec.get('subject', '')} {rec.get('description', '')}"
    )
    module = None
    for c in codes:
        module = code_prefix_module(c) or module
    symptom = f"{rec.get('subject', '')}. {rec.get('description', '')} {rec.get('attachments_text') or ''}".strip()
    answer_parts = [rec.get("root_cause", ""), " ".join(public)]
    if kind != "developer":      # resolution steps of developer tickets are the developer fix
        answer_parts.append(" ".join(rec.get("resolution_steps") or []))
    return Source(
        id=rec["ticket_id"], source_type="ticket", symptom_text=symptom,
        answer_text=". ".join(p for p in answer_parts if p), kind=kind,
        source_file=filename, chunk_id=rec["ticket_id"], module=module,
        error_codes=[c.upper() for c in codes],
        record=rec, public_sentences=public, dev_sentences=dev,
    )


def _note_sources(module: str, text: str, filename: str) -> list[Source]:
    """One source per paragraph and per bullet line of a module note."""
    note_id = f"MOD-{module.upper()}"
    out: list[Source] = []
    n = 0

    def add(body: str) -> None:
        nonlocal n
        n += 1
        out.append(Source(id=f"{note_id}#{n}", source_type="module_note", symptom_text=body, answer_text="",
                          kind="note", source_file=filename, chunk_id=f"{note_id}#{n}", module=module))

    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.lstrip().startswith("- ")]
        for ln in bullets:
            add(ln.lstrip()[2:].strip())
        for ln in lines:
            if ln.lstrip().startswith("- ") or (bullets and ln.rstrip().endswith(":")):
                continue
            add(ln.strip())
    return out


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tickets(tickets_path: Path) -> list[Source]:
    records = json.loads(tickets_path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"{tickets_path}: expected a JSON list of tickets")
    for r in records:
        if "ticket_id" not in r:
            raise ValueError(f"{tickets_path}: a ticket has no ticket_id")
    return [_ticket_source(r, tickets_path.name) for r in sorted(records, key=lambda r: r["ticket_id"])]


def load_module_notes(modules_dir: Path) -> list[Source]:
    out: list[Source] = []
    if modules_dir.is_dir():
        for p in sorted(modules_dir.glob("*.txt")):
            out.extend(_note_sources(p.stem, p.read_text(encoding="utf-8"), p.name))
    return out


def load_knowledge_base(tickets_path: Path, modules_dir: Path) -> tuple[list[Source], dict]:
    """Return all sources (tickets first, then note chunks) and the hashes of the files they came from."""
    sources = load_tickets(tickets_path)
    hashes = {str(tickets_path.name): file_sha256(tickets_path)}
    notes = load_module_notes(modules_dir)
    sources.extend(notes)
    if modules_dir.is_dir():
        for p in sorted(modules_dir.glob("*.txt")):
            hashes[f"modules/{p.name}"] = file_sha256(p)
    return sources, hashes
