"""Per-ticket telemetry: latency (perf_counter), token counts reported by the provider, and cost.

Prices come from settings (LLM_PRICE_INPUT_PER_1M / LLM_PRICE_OUTPUT_PER_1M); no prices are hard-coded
because provider price lists change. If prices are not configured, the cost is reported as 0 and
`pricing_configured` is false so that the number is not mistaken for a measured cost.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..config import Settings

LOCAL_MODEL_NAME = "local:bge-base-en-v1.5+ms-marco-MiniLM-L6-v2+rules"


def compute_cost(settings: Settings, input_tokens: int, output_tokens: int) -> tuple[float, bool]:
    """Return (cost in USD, pricing_configured)."""
    p_in, p_out = settings.llm_price_in_per_1m, settings.llm_price_out_per_1m
    if p_in is None or p_out is None:
        return 0.0, False
    return round(input_tokens * p_in / 1e6 + output_tokens * p_out / 1e6, 8), True


@dataclass
class TicketTelemetry:
    settings: Settings
    start: float = field(default_factory=time.perf_counter)
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    model: str = LOCAL_MODEL_NAME

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.start

    def remaining_budget_s(self, reserve_s: float = 1.0) -> float:
        return self.settings.latency_target_s - self.elapsed_s() - reserve_s

    def add_usage(self, input_tokens: int, output_tokens: int, model: str) -> None:
        self.input_tokens += int(input_tokens)
        self.output_tokens += int(output_tokens)
        self.llm_calls += 1
        self.model = model

    def finish(self) -> dict:
        cost, configured = compute_cost(self.settings, self.input_tokens, self.output_tokens)
        return {
            "latency_ms": round(self.elapsed_s() * 1000, 1),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": cost,
            "model": self.model,
        }

    def pricing_configured(self) -> bool:
        return compute_cost(self.settings, 0, 0)[1]
