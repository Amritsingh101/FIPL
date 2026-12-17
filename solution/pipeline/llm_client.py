"""A small, provider-neutral chat client (any OpenAI-compatible endpoint) with timeouts and bounded retries.

Behaviour:
  * Each attempt has a timeout of min(LLM_TIMEOUT_S, remaining latency budget of the ticket).
  * Timeouts, connection errors, rate limits and 5xx are retried up to LLM_MAX_RETRIES times if the
    ticket's latency budget still allows it.
  * Authentication / permission errors are permanent: the client disables itself for the rest of the
    process, so a wrong key costs one failed call, not one per ticket.
  * Token counts come from the provider's `usage` field; nothing is estimated.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from ..config import Settings
from ..utils.logger import get_logger, safe_exc

log = get_logger(__name__)


class LLMError(Exception):
    def __init__(self, kind: str, message: str = ""):
        super().__init__(f"{kind}: {message}" if message else kind)
        self.kind = kind


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMClient:
    PERMANENT = {"auth"}

    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self._client = client
        self.disabled_reason: str | None = None
        self._json_mode = True
        self._window: list[list] = []        # [timestamp, tokens] of calls in the last 60 s (for LLM_TPM_LIMIT)

    @property
    def available(self) -> bool:
        return self.settings.llm_wanted and self.disabled_reason is None and (
            self._client is not None or bool(self.settings.llm_api_key) or bool(self.settings.llm_base_url))

    def _sdk(self):
        if self._client is None:
            from openai import OpenAI

            kwargs = {"max_retries": 0, "timeout": self.settings.llm_timeout_s}
            if self.settings.llm_api_key:
                kwargs["api_key"] = self.settings.llm_api_key
            else:
                kwargs["api_key"] = "not-needed"        # local servers (Ollama) ignore the key
            if self.settings.llm_base_url:
                kwargs["base_url"] = self.settings.llm_base_url
            self._client = OpenAI(**kwargs)
        return self._client

    @staticmethod
    def _classify(exc: Exception) -> str:
        name = type(exc).__name__
        status = getattr(exc, "status_code", None)
        if name in ("AuthenticationError", "PermissionDeniedError") or status in (401, 403):
            return "auth"
        if name in ("APITimeoutError", "Timeout", "TimeoutError", "ReadTimeout", "ConnectTimeout"):
            return "timeout"
        if name in ("APIConnectionError", "ConnectionError"):
            return "connection"
        if name == "RateLimitError" or status == 429:
            return "rate_limit"
        if isinstance(status, int) and status >= 500:
            return "server"
        if name == "BadRequestError" or status == 400:
            return "bad_request"
        return "other"

    # ---- client-side tokens-per-minute throttle ----------------------------------------------------
    def _throttle_wait(self, estimate: int) -> float:
        """Seconds to wait before a call of `estimate` tokens fits inside the per-minute token limit."""
        limit = self.settings.llm_tpm_limit
        if limit <= 0:
            return 0.0
        now = time.monotonic()
        self._window = [w for w in self._window if now - w[0] < 60.0]
        used = sum(w[1] for w in self._window)
        if used + estimate <= limit:
            return 0.0
        freed = 0
        for ts, tokens in sorted(self._window):         # oldest first: when do enough tokens expire?
            freed += tokens
            if used - freed + estimate <= limit:
                return max(0.0, 60.0 - (now - ts)) + 0.2
        return 60.0

    @staticmethod
    def estimate_tokens(system: str, user: str, max_output: int) -> int:
        return int((len(system) + len(user)) / 3.5) + max_output

    @staticmethod
    def _retry_after(exc: Exception) -> float:
        """Seconds the provider asks us to wait (Retry-After header), 0 if unknown."""
        try:
            headers = exc.response.headers  # type: ignore[attr-defined]
            return float(headers.get("retry-after", 0) or 0)
        except Exception:  # noqa: BLE001 - header is optional
            return 0.0

    def complete(self, system: str, user: str, budget_s: float) -> LLMResponse:
        if not self.available:
            raise LLMError("unavailable", self.disabled_reason or "LLM disabled or not configured")
        s = self.settings
        attempts = 1 + max(0, s.llm_max_retries)
        last: LLMError | None = None
        estimate = self.estimate_tokens(system, user, s.llm_max_output_tokens)
        wait = self._throttle_wait(estimate)
        if wait > 0:
            if wait > budget_s - 3.0:        # waiting would use up the ticket's latency budget: skip the LLM for this ticket
                raise LLMError("throttled", f"token limit of {s.llm_tpm_limit}/min: would need to wait {wait:.0f}s")
            time.sleep(wait)
            budget_s -= wait
        entry = [time.monotonic(), estimate]
        self._window.append(entry)
        for attempt in range(attempts):
            timeout = min(s.llm_timeout_s, budget_s)
            if timeout < 1.0:
                if attempt == 0 and entry in self._window:
                    self._window.remove(entry)       # no call was made, so it must not count against the token limit
                raise LLMError("budget", "not enough latency budget left for an LLM call")
            started = time.perf_counter()
            try:
                kwargs = dict(model=s.llm_model, temperature=s.llm_temperature, max_tokens=s.llm_max_output_tokens,
                              messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                if self._json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
                if s.llm_reasoning_effort:
                    kwargs["reasoning_effort"] = s.llm_reasoning_effort
                sdk = self._sdk()
                if hasattr(sdk, "with_options"):
                    sdk = sdk.with_options(timeout=timeout)
                resp = sdk.chat.completions.create(**kwargs)
                text = (resp.choices[0].message.content or "") if resp.choices else ""
                usage = getattr(resp, "usage", None)
                entry[1] = int(getattr(usage, "prompt_tokens", 0) or 0) + int(getattr(usage, "completion_tokens", 0) or 0) or entry[1]
                return LLMResponse(text, int(getattr(usage, "prompt_tokens", 0) or 0),
                                   int(getattr(usage, "completion_tokens", 0) or 0), getattr(resp, "model", s.llm_model) or s.llm_model)
            except Exception as exc:  # noqa: BLE001 - classified below
                kind = self._classify(exc)
                if kind == "bad_request" and self._json_mode and "response_format" in str(exc):
                    self._json_mode = False          # provider has no JSON mode: rely on strict parsing instead
                    last = LLMError(kind, safe_exc(exc))
                    continue
                last = LLMError(kind, safe_exc(exc))
                log.warning("LLM call failed (%s)", kind)
                if kind in self.PERMANENT:
                    self.disabled_reason = f"{kind} (check LLM_API_KEY / LLM_MODEL); LLM disabled for this run"
                    break
                if kind == "bad_request":
                    break
                wait = 0.5
                if kind == "rate_limit":          # honour the provider's Retry-After hint if the ticket can afford it
                    wait = max(wait, self._retry_after(exc))
                budget_s -= time.perf_counter() - started + wait
                if budget_s < 1.0:
                    break                          # waiting would blow the latency budget: fall back instead
                time.sleep(wait)
        raise last or LLMError("other")
