"""Step 3 target: the hand-written agent loop. Make these pass by writing app/agent/loop.py.

No real Gemini here: FakeModels replays replies we script, and records every request
the loop sends, so we can check exactly what the model would have been told.
"""
from datetime import date
from typing import Any

import pytest

from app.agent.loop import GAVE_UP, MAX_STEPS, AgentAnswer, ToolCall, ask, ask_stream
from app.agent.tools import TOOLS
from tests.helpers import FakeModels, model_asks_for, model_says

TODAY = date(2026, 12, 1)
MODEL = "test-model"


async def run(fake: FakeModels, question: str = "Where did my money go?", session: Any = None) -> AgentAnswer:
    return await ask(question, session=session, models=fake, model=MODEL, today=TODAY)


# --- what Gemini is sent on the first request (no database needed) ------------


async def test_gemini_gets_the_question_the_tools_and_todays_date():
    fake = FakeModels([model_says("Hi! Ask me about your spending.")])

    await run(fake, question="hi")

    first = fake.requests[0]
    assert first["model"] == MODEL
    assert [(content.role, content.parts[0].text) for content in first["contents"]] == [("user", "hi")]
    assert first["config"].tools == [TOOLS]
    assert "2026-12-01" in first["config"].system_instruction  # so "last month" means something


async def test_automatic_function_calling_is_off_because_we_run_the_tools_ourselves():
    fake = FakeModels([model_says("Hi!")])

    await run(fake)

    assert fake.requests[0]["config"].automatic_function_calling.disable is True


# --- how the loop moves (no database needed) -----------------------------------


async def test_a_question_that_needs_no_numbers_is_answered_in_one_step():
    fake = FakeModels([model_says("Hi! Ask me about your spending.")])

    answer = await run(fake, question="hi")

    assert answer == AgentAnswer(text="Hi! Ask me about your spending.", tool_calls=(), steps=1)


async def test_the_models_own_turn_is_resent_unchanged_then_the_tool_results():
    asks_for_a_tool = model_asks_for(("delete_everything", {}), signature=b"hidden-reasoning")
    fake = FakeModels([asks_for_a_tool, model_says("Sorry, I can't do that.")])

    await run(fake)

    history = fake.requests[1]["contents"]
    assert [content.role for content in history] == ["user", "model", "user"]
    # Gemini 3 hides a "thought signature" in its turn. Resending the turn as it came
    # keeps its reasoning; rebuilding it by hand would drop the signature.
    assert history[1].parts[0].thought_signature == b"hidden-reasoning"
    assert history[1] == asks_for_a_tool.candidates[0].content


async def test_a_bad_tool_request_sends_the_error_back_so_the_model_can_recover():
    fake = FakeModels(
        [
            model_asks_for(("spend_by_category", {"month": "October"})),
            model_says("Which year do you mean?"),
        ]
    )

    answer = await run(fake)

    tool_reply = fake.requests[1]["contents"][-1].parts[0].function_response
    assert tool_reply.name == "spend_by_category"
    assert "2026-10" in tool_reply.response["error"]
    assert answer.text == "Which year do you mean?"
    assert answer.steps == 2


async def test_a_tool_call_with_no_args_is_treated_as_empty_args():
    # The SDK gives args=None when the model sends none. That must not crash the loop.
    fake = FakeModels([model_asks_for(("spend_by_category", None)), model_says("Which month?")])

    answer = await run(fake)

    assert answer.tool_calls[0].args == {}
    assert "error" in answer.tool_calls[0].result


async def test_every_tool_call_in_one_reply_is_answered_together_in_the_same_order():
    # Gemini can ask for several tools at once. All the answers go back in ONE turn.
    fake = FakeModels(
        [
            model_asks_for(("spend_by_category", {"month": "Sep"}), ("delete_everything", {})),
            model_says("Sorry, something went wrong."),
        ]
    )

    answer = await run(fake)

    tool_turn = fake.requests[1]["contents"][-1]
    assert tool_turn.role == "user"
    assert [part.function_response.name for part in tool_turn.parts] == ["spend_by_category", "delete_everything"]
    assert [call.name for call in answer.tool_calls] == ["spend_by_category", "delete_everything"]


async def test_the_loop_gives_up_after_max_steps_instead_of_running_forever():
    fake = FakeModels([model_asks_for(("delete_everything", {}))] * (MAX_STEPS + 3))

    answer = await run(fake)

    assert len(fake.requests) == MAX_STEPS
    assert answer.text == GAVE_UP
    assert answer.steps == MAX_STEPS


# --- streaming: each step handed over as it happens (no database needed) -------------


async def test_ask_stream_hands_over_each_tool_call_before_asking_the_model_again():
    fake = FakeModels(
        [model_asks_for(("delete_everything", {}), ("drop_tables", {})), model_says("Sorry, I can't do that.")]
    )
    stream = ask_stream("Delete it all", session=None, models=fake, model=MODEL, today=TODAY)

    first = await anext(stream)
    assert first.name == "delete_everything"
    assert len(fake.requests) == 1  # handed over before the model was asked again, so a client sees it early

    rest = [step async for step in stream]
    assert [step.name for step in rest[:-1]] == ["drop_tables"]
    assert rest[-1] == AgentAnswer(text="Sorry, I can't do that.", tool_calls=(first, rest[0]), steps=2)


# --- the whole trip with real numbers (needs Docker) ---------------------------


@pytest.mark.integration
async def test_real_numbers_reach_the_model_and_its_answer_comes_back(jan_2031_session):
    fake = FakeModels(
        [
            model_asks_for(("spend_by_category", {"month": "2031-01"})),
            model_says("You spent ₹400 in January 2031, mostly on food."),
        ]
    )

    answer = await run(fake, question="Where did my money go in January 2031?", session=jan_2031_session)

    sent_to_model = fake.requests[1]["contents"][-1].parts[0].function_response.response
    assert sent_to_model["total_spent"] == "400.00"
    assert answer == AgentAnswer(
        text="You spent ₹400 in January 2031, mostly on food.",
        tool_calls=(ToolCall(name="spend_by_category", args={"month": "2031-01"}, result=sent_to_model),),
        steps=2,
    )
