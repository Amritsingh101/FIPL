"""Tokenisation, light stemming and synonym folding.

The same functions are used when indexing the knowledge base and when reading a new
ticket, so both sides always end up in the same vocabulary.
"""
from __future__ import annotations

import re

# Error codes such as FIN-AP-217, SAL-112, PRC-GR-055 (2-4 letters, optional middle part, 2-4 digits).
CODE_RE = re.compile(r"\b([A-Za-z]{2,4})-(?:([A-Za-z]{2,6})-)?(\d{2,4})\b")
# Hotfix identifiers such as HF-9.2.6-044.
HOTFIX_RE = re.compile(r"\bHF-\d+(?:\.\d+)+-\d+\b", re.I)
VERSION_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)+\b")
WORD_RE = re.compile(r"[a-z0-9]+")

# Prefix of an error code -> module. This is the naming convention of the code families,
# not a per-ticket rule. SEC/SYS are cross-cutting and therefore deliberately absent.
CODE_PREFIX_MODULE = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
}

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does doing done dont for from had has have having he her here
    him his how i if in into is isnt it its just me more most my no nor not of off on once only or other our out over
    own per same she should so some such than that the their them then there these they this those through to too
    under until up us very was we were what when where which while who whom why will with would you your yours also
    any all each few both being cant cannot couldnt didnt doesnt hasnt havent wont wouldnt
    pls please plz kindly thanks thank hi hello dear regards sir team
    s t ll d ve m re""".split()
)

# Words that carry no concrete detail about a problem (used for the clarity decision only).
VAGUE_WORDS = frozenset(
    """help helps urgent urgently asap check checking issue issues problem problems wrong working work works
    fix sort again still since today yesterday morning need needs want wants something anything thing things stuff
    look looks looking see seen happen happens happened happening please pls plz one now already
    error errors fail failed failing failure bad broken trouble stuck""".split()
)

# Folding of words with the same meaning in this domain (applied before stemming).
SYNONYMS = {
    "click": "press", "clicks": "press", "clicked": "press", "push": "press", "pushed": "press",
    "tap": "press", "tapped": "press", "pressed": "press",
    "void": "cancel", "voided": "cancel", "voids": "cancel", "cancelled": "cancel", "canceled": "cancel",
    "cancels": "cancel", "cancelling": "cancel", "canceling": "cancel", "reverse": "cancel", "reversed": "cancel",
    "doubled": "twice", "double": "twice", "duplicate": "twice", "duplicated": "twice", "duplicates": "twice",
    "dupes": "twice", "doubles": "twice",
    "blank": "empty", "nothing": "empty", "missing": "missing",
    "surplus": "extra", "excess": "extra", "additional": "extra", "spare": "extra",
    "box": "carton", "boxes": "carton", "cartons": "carton",
    "staff": "employee", "employees": "employee", "worker": "employee", "workers": "employee",
    "salary": "pay", "salaries": "pay", "wage": "pay", "wages": "pay", "paid": "pay", "paying": "pay",
    "payslip": "slip", "payslips": "slip", "slips": "slip",
    "rate": "price", "rates": "price", "tariff": "price", "prices": "price",
    "reject": "refuse", "rejected": "refuse", "rejects": "refuse", "refused": "refuse", "declines": "refuse",
    "declined": "refuse", "decline": "refuse", "refuses": "refuse",
    "invoice": "bill", "invoices": "bill", "bills": "bill",
    "shipping": "deliver", "shipped": "deliver", "delivery": "deliver", "deliveries": "deliver",
    "pdf": "pdf", "printout": "print", "printed": "print", "printing": "print", "prints": "print",
    "expired": "expiry", "expire": "expiry", "expires": "expiry", "useby": "expiry", "expiration": "expiry",
    "usebyday": "expiry", "beyond": "past", "overdue": "late",
    "leaves": "leave", "absent": "leave", "absence": "leave",
    "number": "code", "numbers": "code", "sku": "code", "reference": "code", "references": "code", "refs": "code",
    "product": "part", "products": "part", "component": "part",
    "import": "upload", "imports": "upload", "imported": "upload", "importing": "upload", "uploading": "upload",
    "uploaded": "upload", "uploads": "upload",
    "email": "mail", "emails": "mail", "emailed": "mail", "mails": "mail",
    "amount": "total", "amounts": "total", "totals": "total", "sum": "total",
    "day": "date", "days": "date", "dates": "date",
    "supplier": "supplier", "vendor": "supplier", "vendors": "supplier", "suppliers": "supplier",
    "buyer": "buyer", "purchaser": "buyer",
    "customer": "customer", "client": "customer", "customers": "customer",
    "login": "access", "logon": "access", "permission": "access", "permissions": "access", "rights": "access",
    "authorisation": "access", "authorization": "access", "denied": "access",
    "slow": "delay", "delayed": "delay", "lag": "delay", "laggy": "delay", "timeout": "delay", "timedout": "delay",
    "stock": "stock", "inventory": "stock", "quantity": "qty", "quantities": "qty", "pieces": "qty", "piece": "qty",
    "shelf": "shelf", "shelves": "shelf",
    "ordered": "order", "orders": "order",
    "statement": "statement", "statements": "statement",
}


# Multi-word expressions folded into one word before tokenising.
PHRASES = [
    (re.compile(r"\buse[- ]?by\b|\bbest[- ]before\b|\bshelf[- ]life\b", re.I), " expiry "),
    (re.compile(r"\btime[- ]?sheets?\b|\btime and attendance\b|\bclock(?:ing)? records?\b", re.I), " attendance "),
    (re.compile(r"\bpay[- ]slips?\b", re.I), " payslip "),
    (re.compile(r"\bcash[- ]book\b", re.I), " cashbook "),
    (re.compile(r"\bgoods? receipt\b|\breceiving\b", re.I), " receipt "),
    (re.compile(r"\bpurchase order\b|\bbuying order\b|\bPO\b"), " order "),
    (re.compile(r"\bcredit (?:note|memo)\b", re.I), " credit "),
]


def stem(word: str) -> str:
    """Very small suffix stripper. It only has to be consistent, not linguistically correct."""
    w = word
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith(("ches", "shes", "xes", "zes")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suffix in ("ing", "ed"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)]
            if len(w) >= 2 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]
            break
    if w.endswith("y") and len(w) > 4:
        w = w[:-1] + "i"
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def normalise_word(word: str) -> str:
    return stem(SYNONYMS.get(word, word))


def extract_codes(text: str) -> list[str]:
    """Error codes found in the text, upper-case, in order of appearance, without duplicates."""
    seen: list[str] = []
    for m in CODE_RE.finditer(text or ""):
        code = m.group(0).upper()
        if code.startswith("HF-"):
            continue
        if code not in seen:
            seen.append(code)
    return seen


def code_prefix_module(code: str) -> str | None:
    return CODE_PREFIX_MODULE.get(code.split("-")[0].upper())


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Return normalised tokens. Codes become `code:fin-ap-217`, versions `ver:9.2.6`."""
    if not text:
        return []
    tokens: list[str] = []
    work = text.replace("\u2019", "'").replace("'", "")
    for pattern, repl in PHRASES:
        work = pattern.sub(repl, work)
    for code in extract_codes(work):
        tokens.append("code:" + code.lower())
    for hf in HOTFIX_RE.findall(work):
        tokens.append("hf:" + hf.lower())
    for ver in VERSION_RE.findall(work):
        tokens.append("ver:" + ver)
    # remove the pieces already captured so they are not also split into noise words
    stripped = HOTFIX_RE.sub(" ", CODE_RE.sub(" ", work))
    stripped = VERSION_RE.sub(" ", stripped)
    for raw in WORD_RE.findall(stripped.lower()):
        if raw.isdigit():
            continue
        if not keep_stopwords and raw in STOPWORDS:
            continue
        if len(raw) < 2:
            continue
        tokens.append(normalise_word(raw))
    return tokens


def content_stems(text: str) -> set[str]:
    """Stems that carry real detail: no stop words, no vague words, no codes."""
    out = set()
    work = (text or "").replace("\u2019", "'").replace("'", "")
    stripped = HOTFIX_RE.sub(" ", CODE_RE.sub(" ", work))
    for raw in WORD_RE.findall(stripped.lower()):
        if raw.isdigit() or len(raw) < 3 or raw in STOPWORDS or raw in VAGUE_WORDS:
            continue
        out.add(normalise_word(raw))
    return out


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text or "")
    return [p.strip() for p in parts if p and p.strip()]
