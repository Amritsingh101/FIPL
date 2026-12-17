"""Settings in one place. Everything tunable comes from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TICKETS = "data/tickets/past_tickets.json"
DEFAULT_MODULES_DIR = "data/modules"

MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll")
ALL_MODULES = MODULES + ("other",)

try:  # .env is optional; real environment variables always win.
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except Exception:  # pragma: no cover - dotenv is optional
    pass


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None or value.strip() == "" else value.strip()


def _float(name: str, default: float | None) -> float | None:
    raw = _env(name, "")
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    raw = _env(name, "")
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def resolve(path: str | os.PathLike[str]) -> Path:
    """Resolve a path against the current directory first, then against the repository root."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    alt = ROOT / p
    return alt if alt.exists() else p


@dataclass
class ConfidenceWeights:
    """Weights of the confidence formula. They are design assumptions, not calibrated values."""
    retrieval_relevance: float = 0.40
    evidence_coverage: float = 0.30
    clarity: float = 0.20
    source_consistency: float = 0.10


@dataclass
class Settings:
    # ---- LLM ----
    llm_enabled: str = field(default_factory=lambda: _env("LLM_ENABLED", "auto").lower())
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY", _env("OPENAI_API_KEY", "")))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL", ""))
    llm_timeout_s: float = field(default_factory=lambda: _float("LLM_TIMEOUT_S", 8.0) or 8.0)
    llm_max_retries: int = field(default_factory=lambda: _int("LLM_MAX_RETRIES", 1))
    llm_max_output_tokens: int = field(default_factory=lambda: _int("LLM_MAX_OUTPUT_TOKENS", 900))
    llm_temperature: float = field(default_factory=lambda: _float("LLM_TEMPERATURE", 0.0) or 0.0)
    llm_tpm_limit: int = field(default_factory=lambda: _int("LLM_TPM_LIMIT", 0))     # tokens/minute allowed by your plan; 0 = no client-side throttle
    llm_reasoning_effort: str = field(default_factory=lambda: _env("LLM_REASONING_EFFORT", ""))   # e.g. minimal / low; empty = provider default
    llm_price_in_per_1m: float | None = field(default_factory=lambda: _float("LLM_PRICE_INPUT_PER_1M", None))
    llm_price_out_per_1m: float | None = field(default_factory=lambda: _float("LLM_PRICE_OUTPUT_PER_1M", None))

    # ---- retrieval ----
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"))
    rerank_model: str = field(default_factory=lambda: _env("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    bm25_top_k: int = field(default_factory=lambda: _int("BM25_TOP_K", 10))
    vector_top_k: int = field(default_factory=lambda: _int("VECTOR_TOP_K", 10))
    final_top_k: int = field(default_factory=lambda: _int("FINAL_TOP_K", 5))
    rrf_k: int = field(default_factory=lambda: _int("RRF_K", 60))
    index_dir: str = field(default_factory=lambda: _env("INDEX_DIR", "storage/indexes"))
    max_segments: int = 4            # sentence-level searches per ticket, on top of the whole-ticket search

    # ---- decisions (initial values, see docs in pipeline/confidence.py and pipeline/predictor.py) ----
    weights: ConfidenceWeights = field(default_factory=ConfidenceWeights)
    latency_target_s: float = 15.0
    max_citations: int = 3
    max_similar: int = 5

    candidate_name: str = field(default_factory=lambda: _env("CANDIDATE_NAME", "Your Name"))

    @property
    def index_path(self) -> Path:
        p = Path(self.index_dir)
        return p if p.is_absolute() else ROOT / p

    @property
    def llm_wanted(self) -> bool:
        """Should the pipeline try the LLM at all? 'auto' means: only when a key is configured."""
        if self.llm_enabled in ("false", "0", "no", "off"):
            return False
        if self.llm_enabled in ("true", "1", "yes", "on"):
            return True
        return bool(self.llm_api_key)


def get_settings() -> Settings:
    return Settings()
