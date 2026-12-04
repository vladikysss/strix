"""NanoGPT provider preset: defaults, capability lookup and routing."""

from __future__ import annotations

import json

import pytest
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents.usage import Usage

from strix.config import loader, nanogpt
from strix.config.models import (
    StrixProvider,
    _TurnGuardModel,
    model_supports_images,
    model_supports_reasoning,
    resolve_effort_models,
    supports_strict_tool_schemas,
)
from strix.config.settings import Settings
from strix.interface import environment
from strix.report.pricing import resolve_litellm_model
from strix.report.usage import LLMUsageLedger


@pytest.fixture(autouse=True)
def _clear_nanogpt_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(nanogpt.API_KEY_ENV, raising=False)
    monkeypatch.delenv("STRIX_LLM", raising=False)
    monkeypatch.delenv("STRIX_EFFORT_LLMS", raising=False)


def test_default_model_needs_only_the_nanogpt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nanogpt.API_KEY_ENV, "ng-test")
    settings = Settings()

    nanogpt.apply_defaults(settings)

    assert settings.llm.model == f"{nanogpt.PREFIX}{nanogpt.DEFAULT_MODEL}"
    assert settings.llm.api_key == "ng-test"
    assert settings.llm.api_base == nanogpt.BASE_URL
    assert settings.llm.api_type == "chat_completions"
    assert settings.llm.effort_models == nanogpt.default_effort_models()


def test_other_provider_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nanogpt.API_KEY_ENV, "ng-test")
    settings = Settings(llm={"model": "openrouter/z-ai/glm-5.3"})

    nanogpt.apply_defaults(settings)

    assert settings.llm.model == "openrouter/z-ai/glm-5.3"
    assert settings.llm.api_key is None
    assert settings.llm.api_base is None
    assert settings.llm.effort_models == []


def test_explicit_nanogpt_model_gets_key_even_without_auto_default() -> None:
    settings = Settings(llm={"model": "nanogpt/z-ai/glm-5.3-flash-uncensored"})

    nanogpt.apply_defaults(settings)

    assert settings.llm.api_base == nanogpt.BASE_URL
    assert settings.llm.api_key is None


def test_effort_ladder_climbs_by_capability() -> None:
    ladder = nanogpt.default_effort_models()

    assert ladder == [
        "nanogpt/deepseek/deepseek-v4.1-flash-1017-uncensored:thinking",
        "nanogpt/z-ai/glm-5.3-flash-uncensored",
        "nanogpt/z-ai/glm-5.3-uncensored",
    ]
    assert [nanogpt.model_spec(name).capability_weight for name in ladder] == [1, 2, 3]


def test_effort_models_share_the_nanogpt_route() -> None:
    settings = Settings()
    settings.llm.model = "nanogpt/z-ai/glm-5.3-uncensored"
    settings.llm.effort_models = nanogpt.default_effort_models()

    assert resolve_effort_models(settings.llm.model, settings) == settings.llm.effort_models


def test_catalog_declares_prices_and_capabilities() -> None:
    nanogpt.install_catalog()
    flash = nanogpt.MODELS["z-ai/glm-5.3-flash-uncensored"]

    assert flash.catalog_entry["input_cost_per_token"] == 0.20 / 1_000_000
    assert flash.catalog_entry["output_cost_per_token"] == 0.80 / 1_000_000
    assert flash.catalog_entry["supports_vision"] is True
    assert model_supports_images(flash.model_name) is True
    assert model_supports_images("nanogpt/z-ai/glm-5.3-uncensored") is False
    assert model_supports_reasoning(flash.model_name) is True


def test_strict_tools_follow_the_model_flag() -> None:
    assert supports_strict_tool_schemas("nanogpt/z-ai/glm-5.3-flash-uncensored") is True
    assert supports_strict_tool_schemas("nanogpt/z-ai/glm-5.3-uncensored") is False
    deepseek = "nanogpt/deepseek/deepseek-v4.1-flash-1017-uncensored:thinking"
    assert supports_strict_tool_schemas(deepseek) is False
    assert supports_strict_tool_schemas("nanogpt/unknown-model") is False


def test_provider_sends_the_bare_model_id() -> None:
    provider = StrixProvider(api_key="ng-test", base_url=nanogpt.BASE_URL)
    model = provider.get_model("nanogpt/z-ai/glm-5.3-flash-uncensored")

    while isinstance(model, _TurnGuardModel) or hasattr(model, "_inner"):
        model = model._inner
    assert isinstance(model, OpenAIChatCompletionsModel)
    assert model.model == "z-ai/glm-5.3-flash-uncensored"


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("minimal", "low"),
        ("none", "low"),
        ("xhigh", "max"),
        ("max", "max"),
        ("high", "high"),
    ],
)
def test_reasoning_effort_is_clamped_to_the_model(configured: str, expected: str) -> None:
    settings = Settings(llm={"model": "nanogpt/z-ai/glm-5.3-uncensored"})
    settings.llm.reasoning_effort = configured  # type: ignore[assignment]

    nanogpt.apply_defaults(settings)

    assert settings.llm.reasoning_effort == expected


def test_no_default_model_without_the_key() -> None:
    settings = Settings()

    nanogpt.apply_defaults(settings)

    assert settings.llm.model is None


def test_environment_requires_the_nanogpt_key(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({}), encoding="utf-8")
    monkeypatch.setattr(loader, "_cached", None)
    monkeypatch.setattr(loader, "_override", config)
    monkeypatch.setenv("STRIX_LLM", "nanogpt/z-ai/glm-5.3-uncensored")

    with pytest.raises(SystemExit) as exc:
        environment.validate_environment()

    assert exc.value.code == 1


def test_declared_prices_reach_the_budget() -> None:
    nanogpt.install_catalog()
    resolve_litellm_model.cache_clear()
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    ledger = LLMUsageLedger()

    assert ledger.record(
        agent_id="root", usage=usage, model="nanogpt/z-ai/glm-5.3-flash-uncensored"
    )
    assert ledger.total_cost == pytest.approx(1.0)
