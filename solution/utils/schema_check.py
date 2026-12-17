"""Validation of predictions against data/schema/prediction.schema.json (the contract)."""
from __future__ import annotations

import json
from functools import lru_cache

from jsonschema import Draft202012Validator

from ..config import resolve


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    schema = json.loads(resolve("data/schema/prediction.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def prediction_errors(prediction: dict) -> list[str]:
    errors = []
    for e in sorted(_validator().iter_errors(prediction), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in e.path) or "$"
        errors.append(f"{loc}: {e.message[:120]}")
    # rules written in the schema descriptions that JSON Schema alone does not enforce
    vis = prediction.get("visibility")
    if vis != "manual" and prediction.get("solution") is None:
        errors.append("solution may be null only when visibility is manual")
    clarity = prediction.get("clarity") or {}
    if clarity.get("is_clear") is False and not clarity.get("suggested_rewrite"):
        errors.append("clarity.suggested_rewrite is required when is_clear is false")
    if prediction.get("requires_technical_team") is False and prediction.get("technical_solution") is not None:
        errors.append("technical_solution must be null when requires_technical_team is false")
    return errors
