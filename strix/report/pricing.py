"""LiteLLM model-name resolution for local cost estimates."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, cast


def _nanogpt_cost_alias(model: str, model_cost: dict[str, dict[str, Any]]) -> str | None:
    if not model.startswith("nanogpt/"):
        return None
    alias = f"openai/{model.removeprefix('nanogpt/')}"
    return alias if alias in model_cost else None


def _bare_provider(normalized: str, model_cost: dict[str, dict[str, Any]]) -> str | None:
    if "/" in normalized:
        return None
    entry = model_cost.get(normalized)
    if not isinstance(entry, dict):
        return None
    provider = entry.get("litellm_provider")
    if isinstance(provider, str) and provider:
        return f"{provider}/{normalized}"
    return None


def _suffix_match(normalized: str, model_cost: dict[str, dict[str, Any]]) -> str | None:
    names = [normalized]
    if "/" in normalized:
        names.append(normalized.rsplit("/", 1)[-1])
    for name in names:
        matches = sorted(key for key in model_cost if key.endswith(f"/{name}"))
        if not matches:
            continue
        prices = {
            (
                model_cost[key].get("input_cost_per_token"),
                model_cost[key].get("output_cost_per_token"),
            )
            for key in matches
            if isinstance(model_cost.get(key), dict)
        }
        if len(matches) == 1 or len(prices) == 1:
            return matches[0]
    return None


@lru_cache(maxsize=512)
def resolve_litellm_model(model: str) -> str | None:
    """Return a provider-qualified model name that LiteLLM can price."""
    try:
        import litellm

        normalized = model.strip()
        model_cost = cast(
            "dict[str, dict[str, Any]]",
            getattr(litellm, "model_cost"),  # noqa: B009
        )
        alias = _nanogpt_cost_alias(normalized, model_cost)
        if alias:
            return alias
        for prefix in ("litellm/", "any-llm/", "openai/"):
            if normalized.startswith(prefix):
                normalized = normalized.removeprefix(prefix)
                break
        if not normalized:
            return None

        provider = _bare_provider(normalized, model_cost)
        if provider:
            return provider
        bare_entry = model_cost.get(normalized)
        if "/" in normalized and isinstance(bare_entry, dict):
            return normalized
        return _suffix_match(normalized, model_cost)
    except Exception:  # noqa: BLE001
        return None
