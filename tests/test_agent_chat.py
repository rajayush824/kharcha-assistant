"""Step 4b target: the chat command. Make these pass by writing app/agent/chat.py.
(The tests for opening the model and explaining errors moved to test_agent_providers.py in Step 5.)

No real model and no real API key: the loop gets a FakeModels.
"""
from collections.abc import Iterator
from datetime import date

import pytest

from app.agent.chat import describe, main, parse_args, run_chat
from app.agent.loop import ToolCall
from app.core.config import get_settings
from tests.helpers import FakeModels, model_asks_for, model_says

MODEL = "test-model"
TODAY = date(2026, 12, 1)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> Iterator[pytest.MonkeyPatch]:
    """Change settings through environment variables for one test. get_settings() caches, so clear it."""
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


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
