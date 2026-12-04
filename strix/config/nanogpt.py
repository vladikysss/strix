"""NanoGPT provider preset.

NanoGPT serves an OpenAI-compatible chat-completions endpoint at
``https://nano-gpt.com/api/v1``. The models below are uncensored or abliterated
variants that are useful for security research; declaring them here lets Strix
price every call for the scan budget, decide tool-schema and image
capabilities, and build a cost-aware sub-agent effort ladder.

Only models with reliable tool calling belong in this catalog.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import litellm


if TYPE_CHECKING:
    from strix.config.settings import ReasoningEffort, Settings


PREFIX = "nanogpt/"
BASE_URL = "https://nano-gpt.com/api/v1"
API_KEY_ENV = "NANOGPT_API_KEY"

# The root agent gets the strongest model. Sub-agents climb this ladder from
# cheap exploration (1) to heavy analysis, so the root can spend capability
# where a subtask needs it instead of paying the strongest model for every grep.
DEFAULT_MODEL = "z-ai/glm-5.3-uncensored"


@dataclass(frozen=True)
class NanoGPTModel:
    """One declared NanoGPT model.

    ``capability_weight`` orders the models from 1 (cheap, fast) to 3
    (strongest); the defaults build the effort ladder from it.
    """

    id: str
    label: str
    capability_weight: int
    input_cost_per_mtok: float
    output_cost_per_mtok: float
    cached_input_cost_per_mtok: float
    context_tokens: int
    max_output_tokens: int
    supports_vision: bool
    supports_reasoning: bool
    reasoning_efforts: tuple[ReasoningEffort, ...]
    supports_strict_tools: bool = False
    supports_parallel_tools: bool = False

    @property
    def model_name(self) -> str:
        return f"{PREFIX}{self.id}"

    @property
    def catalog_entry(self) -> dict[str, object]:
        return {
            "max_tokens": self.max_output_tokens,
            "max_input_tokens": self.context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "input_cost_per_token": self.input_cost_per_mtok / 1_000_000,
            "output_cost_per_token": self.output_cost_per_mtok / 1_000_000,
            "cache_read_input_token_cost": self.cached_input_cost_per_mtok / 1_000_000,
            "litellm_provider": "nanogpt",
            "mode": "chat",
            "supported_endpoints": ["/v1/chat/completions"],
            "supports_function_calling": True,
            "supports_parallel_function_calling": self.supports_parallel_tools,
            "supports_vision": self.supports_vision,
            "supports_reasoning": self.supports_reasoning,
            "supports_response_schema": self.supports_strict_tools,
        }


GLM_53 = NanoGPTModel(
    id="z-ai/glm-5.3-uncensored",
    label="GLM 5.3 Uncensored",
    capability_weight=3,
    input_cost_per_mtok=0.55,
    output_cost_per_mtok=1.40,
    cached_input_cost_per_mtok=0.30,
    context_tokens=1_048_576,
    max_output_tokens=131_072,
    supports_vision=False,
    supports_reasoning=True,
    reasoning_efforts=("low", "high", "max"),
)

GLM_53_FLASH = NanoGPTModel(
    id="z-ai/glm-5.3-flash-uncensored",
    label="GLM 5.3 Flash Uncensored",
    capability_weight=2,
    input_cost_per_mtok=0.20,
    output_cost_per_mtok=0.80,
    cached_input_cost_per_mtok=0.07,
    context_tokens=1_048_576,
    max_output_tokens=32_768,
    supports_vision=True,
    supports_reasoning=True,
    reasoning_efforts=("low", "high", "max"),
    supports_strict_tools=True,
)

DEEPSEEK_41_FLASH = NanoGPTModel(
    id="deepseek/deepseek-v4.1-flash-1017-uncensored:thinking",
    label="DeepSeek 4.1 Flash 1017 Uncensored (thinking)",
    capability_weight=1,
    input_cost_per_mtok=0.33,
    output_cost_per_mtok=1.32,
    cached_input_cost_per_mtok=0.011,
    context_tokens=1_048_576,
    max_output_tokens=65_536,
    supports_vision=True,
    supports_reasoning=True,
    reasoning_efforts=("none", "low", "high", "max"),
)

MODELS: dict[str, NanoGPTModel] = {
    model.id: model for model in (GLM_53, GLM_53_FLASH, DEEPSEEK_41_FLASH)
}

_BY_MODEL_NAME = {model.model_name: model for model in MODELS.values()}


def is_nanogpt_model(model: str | None) -> bool:
    return bool(model and model.strip().lower().startswith(PREFIX))


def model_spec(model: str | None) -> NanoGPTModel | None:
    if not model:
        return None
    return _BY_MODEL_NAME.get(model.strip())


def catalog_entry(model: str | None) -> dict[str, object] | None:
    """LiteLLM cost-map shape for a declared model, or None."""
    spec = model_spec(model)
    return spec.catalog_entry if spec else None


def install_catalog() -> None:
    """Register declared models with LiteLLM so pricing and caps resolve.

    LiteLLM imports its cost map at module load. Adding the entries here keeps
    budget accounting exact instead of falling back to an unpriced guess.
    """
    model_cost: dict[str, object] = litellm.model_cost
    for model in MODELS.values():
        entry = model.catalog_entry
        model_cost.setdefault(model.model_name, entry)
        # LiteLLM prices by provider prefix. The chat call itself goes through
        # the OpenAI SDK, so the OpenAI-qualified alias is what cost lookups use.
        model_cost.setdefault(f"openai/{model.id}", {**entry, "litellm_provider": "openai"})


def default_effort_models() -> list[str]:
    return [
        model.model_name for model in sorted(MODELS.values(), key=lambda m: m.capability_weight)
    ]


def apply_defaults(settings: Settings) -> None:
    """Fill NanoGPT-only defaults without touching another provider's settings."""
    llm = settings.llm
    if not llm.model and os.environ.get(API_KEY_ENV):
        llm.model = f"{PREFIX}{DEFAULT_MODEL}"
    if not is_nanogpt_model(llm.model):
        return

    spec = model_spec(llm.model)
    if llm.api_base is None:
        llm.api_base = BASE_URL
    if llm.api_key is None:
        llm.api_key = os.environ.get(API_KEY_ENV) or None
    if llm.api_type is None:
        llm.api_type = "chat_completions"
    if not llm.effort_models:
        llm.effort_models = default_effort_models()
    if spec and llm.reasoning_effort not in spec.reasoning_efforts:
        if llm.reasoning_effort in {"none", "minimal"}:
            llm.reasoning_effort = "low" if "low" in spec.reasoning_efforts else "high"
        elif llm.reasoning_effort in {"xhigh", "max"}:
            llm.reasoning_effort = "max" if "max" in spec.reasoning_efforts else "high"
        else:
            llm.reasoning_effort = "high"
