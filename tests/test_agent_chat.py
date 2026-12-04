"""Step 4b target: the chat command, and the setting that picks Gemini or Ollama.
Make these pass by adding 3 settings to app/core/config.py and writing app/agent/chat.py.

No real model and no real API key: the loop gets a FakeModels, and errors are built by hand.
"""
from collections.abc import Iterator
from datetime import date
from typing import Any

import httpx2
import pytest
from google.genai import errors as genai_errors
from google.genai.models import AsyncModels
from pydantic import ValidationError

from app.agent.chat import ChatError, describe, explain_error, main, open_models, parse_args, run_chat
from app.agent.loop import ToolCall
from app.agent.ollama_client import OllamaError, OllamaModels
from app.core.config import Settings, get_settings
from tests.helpers import FakeModels, gemini_error, model_asks_for, model_says

MODEL = "test-model"
TODAY = date(2026, 12, 1)


def settings(**overrides: Any) -> Settings:
    """Settings from these values only (no .env file), so the tests don't depend on your machine."""
    required = {"database_url": "postgresql+asyncpg://test:test@localhost:5433/test", "redis_url": "redis://x:6380/0"}
    return Settings(_env_file=None, **{**required, **overrides})


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Change settings through environment variables for one test. get_settings() caches, so clear it."""
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


# --- the setting that picks the model -------------------------------------------------


def test_gemini_is_the_default_and_ollama_has_working_defaults():
    config = settings()

    assert config.llm_provider == "gemini"
    assert config.ollama_url == "http://127.0.0.1:11434"
    assert config.ollama_model == "qwen3.5:4b"


def test_the_provider_can_be_set_in_the_environment_but_only_to_a_known_one(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert settings().llm_provider == "ollama"

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):  # a typo fails at startup, not halfway through a question
        settings()


# --- reading the command line ----------------------------------------------------------


def test_the_question_can_be_typed_without_quotes():
    args = parse_args(["Where", "did", "my", "money", "go?"], default_provider="gemini")

    assert args.question == "Where did my money go?"


def test_the_provider_comes_from_the_setting_unless_the_flag_says_otherwise():
    assert parse_args(["hi"], default_provider="ollama").provider == "ollama"
    assert parse_args(["--provider", "gemini", "hi"], default_provider="ollama").provider == "gemini"


@pytest.mark.parametrize("argv", [["--provider", "openai", "hi"], [], ["--provider", "ollama"]])
def test_an_unknown_provider_or_no_question_stops_with_a_usage_message(argv):
    with pytest.raises(SystemExit):
        parse_args(argv, default_provider="gemini")


# --- picking and opening the model -----------------------------------------------------


async def test_ollama_gets_the_adapter_and_the_local_model_name():
    async with open_models("ollama", settings(ollama_model="qwen3.5:9b")) as (models, model):
        assert isinstance(models, OllamaModels)
        assert model == "qwen3.5:9b"


async def test_gemini_gets_googles_client_and_the_flash_model_name():
    config = settings(gemini_api_key="test-key", gemini_fast_model="gemini-x-flash")

    async with open_models("gemini", config) as (models, model):
        assert isinstance(models, AsyncModels)  # what genai.Client().aio.models is
        assert model == "gemini-x-flash"


async def test_gemini_without_a_key_says_what_to_do_before_sending_anything():
    with pytest.raises(ChatError, match="GEMINI_API_KEY"):
        async with open_models("gemini", settings(gemini_api_key="")):
            pass


# --- what you see ------------------------------------------------------------------------


def test_a_tool_call_is_shown_with_its_inputs():
    call = ToolCall(name="top_merchants", args={"month": "2026-08", "limit": 3}, result={"month": "2026-08"})

    assert describe(call) == "top_merchants(month='2026-08', limit=3)"


def test_a_failed_tool_call_shows_the_error_the_model_got_back():
    call = ToolCall(name="spend_by_category", args={"month": "Oct"}, result={"error": "month must be like 2026-10"})

    assert describe(call) == "spend_by_category(month='Oct') -> error: month must be like 2026-10"


async def test_the_tool_calls_come_first_then_the_answer_then_how_it_got_there(capsys):
    fake = FakeModels([model_asks_for(("spend_by_category", {"month": "Oct"})), model_says("Which year do you mean?")])

    answer = await run_chat("Where did my money go in October?", models=fake, model=MODEL, session=None, today=TODAY)

    out = capsys.readouterr().out
    assert out.index("spend_by_category(month='Oct') -> error:") < out.index("Which year do you mean?")
    last_line = out.strip().splitlines()[-1]
    assert "2 steps" in last_line
    assert MODEL in last_line
    assert answer.text == "Which year do you mean?"


# --- when something goes wrong: one plain sentence, not a stack trace ---------------------

QUOTA_USED_UP = gemini_error(genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED", "Quota exceeded")
GEMINI_BUSY = gemini_error(genai_errors.ServerError, 503, "UNAVAILABLE", "The model is overloaded")
BAD_KEY = gemini_error(genai_errors.ClientError, 400, "INVALID_ARGUMENT", "API key not valid.")


@pytest.mark.parametrize(
    ("error", "must_say"),
    [
        (QUOTA_USED_UP, ["quota", "--provider ollama"]),
        (GEMINI_BUSY, ["503", "--provider ollama"]),
        (BAD_KEY, ["API key not valid"]),  # Google's own words: they say what's wrong
        (httpx2.ConnectError("no route to host"), ["internet"]),
        (ConnectionRefusedError(61, "Connect call failed"), ["docker compose up -d"]),
        (OllamaError("Can't reach Ollama. Start it with: ollama serve"), ["ollama serve"]),
        (ChatError("GEMINI_API_KEY is empty."), ["GEMINI_API_KEY"]),
    ],
    ids=["gemini-quota", "gemini-busy", "gemini-refused", "no-internet", "postgres-down", "ollama", "setup"],
)
def test_known_problems_become_one_plain_sentence(error, must_say):
    message = explain_error(error)

    assert message is not None
    for words in must_say:
        assert words in message


def test_an_unexpected_error_is_not_hidden():
    # A real bug should still crash with its traceback, so it gets noticed and fixed.
    assert explain_error(ValueError("a bug in our code")) is None


# --- the whole command -------------------------------------------------------------------


def test_a_missing_gemini_key_exits_with_code_1_and_a_plain_message(env, capsys):
    env.setenv("GEMINI_API_KEY", "")

    exit_code = main(["--provider", "gemini", "hi"])

    assert exit_code == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().err


def test_ollama_not_running_exits_with_code_1_and_says_how_to_start_it(env, capsys):
    env.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens on port 9

    exit_code = main(["--provider", "ollama", "hi"])

    assert exit_code == 1
    assert "ollama serve" in capsys.readouterr().err
