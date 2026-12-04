"""Opening the model and explaining failures: app/agent/providers.py, shared by the
terminal (chat.py) and the HTTP endpoint (router.py).

These tests moved here from test_agent_chat.py in Step 5, along with the code they test.
No real model and no real API key: errors are built by hand.
"""
import httpx2
import pytest
from google.genai import errors as genai_errors
from google.genai.models import AsyncModels
from pydantic import ValidationError

from app.agent.ollama_client import OllamaError, OllamaModels
from app.agent.providers import SetupError, explain_error, open_models
from tests.helpers import gemini_error, make_settings

# --- the setting that picks the model -------------------------------------------------


def test_gemini_is_the_default_and_ollama_has_working_defaults():
    config = make_settings()

    assert config.llm_provider == "gemini"
    assert config.ollama_url == "http://127.0.0.1:11434"
    assert config.ollama_model == "qwen3.5:4b"


def test_the_provider_can_be_set_in_the_environment_but_only_to_a_known_one(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert make_settings().llm_provider == "ollama"

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValidationError):  # a typo fails at startup, not halfway through a question
        make_settings()


# --- picking and opening the model -----------------------------------------------------


async def test_ollama_gets_the_adapter_and_the_local_model_name():
    async with open_models("ollama", make_settings(ollama_model="qwen3.5:9b")) as (models, model):
        assert isinstance(models, OllamaModels)
        assert model == "qwen3.5:9b"


async def test_gemini_gets_googles_client_and_the_flash_model_name():
    config = make_settings(gemini_api_key="test-key", gemini_fast_model="gemini-x-flash")

    async with open_models("gemini", config) as (models, model):
        assert isinstance(models, AsyncModels)  # what genai.Client().aio.models is
        assert model == "gemini-x-flash"


async def test_gemini_without_a_key_says_what_to_do_before_sending_anything():
    with pytest.raises(SetupError, match="GEMINI_API_KEY") as error:
        async with open_models("gemini", make_settings(gemini_api_key="")):
            pass

    assert "LLM_PROVIDER=ollama" in str(error.value)  # the free way out, in words both callers can use


# --- when something goes wrong: one plain sentence, not a stack trace ---------------------

QUOTA_USED_UP = gemini_error(genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED", "Quota exceeded")
GEMINI_BUSY = gemini_error(genai_errors.ServerError, 503, "UNAVAILABLE", "The model is overloaded")
BAD_KEY = gemini_error(genai_errors.ClientError, 400, "INVALID_ARGUMENT", "API key not valid.")


@pytest.mark.parametrize(
    ("error", "must_say"),
    [
        (QUOTA_USED_UP, ["quota", "LLM_PROVIDER=ollama"]),
        (GEMINI_BUSY, ["503", "LLM_PROVIDER=ollama"]),
        (BAD_KEY, ["API key not valid"]),  # Google's own words: they say what's wrong
        (httpx2.ConnectError("no route to host"), ["internet", "LLM_PROVIDER=ollama"]),
        (ConnectionRefusedError(61, "Connect call failed"), ["docker compose up -d"]),
        (OllamaError("Can't reach Ollama. Start it with: ollama serve"), ["ollama serve"]),
        (SetupError("GEMINI_API_KEY is empty."), ["GEMINI_API_KEY"]),
    ],
    ids=["gemini-quota", "gemini-busy", "gemini-refused", "no-internet", "postgres-down", "ollama", "setup"],
)
def test_known_problems_become_one_plain_sentence(error, must_say):
    message = explain_error(error)

    assert message is not None
    for words in must_say:
        assert words in message
    assert "--provider" not in message  # shared by the terminal and the API, so no command-line flags


def test_an_unexpected_error_is_not_hidden():
    # A real bug should still surface with its traceback, so it gets noticed and fixed.
    assert explain_error(ValueError("a bug in our code")) is None
