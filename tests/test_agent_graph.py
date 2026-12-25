"""The LangGraph version of the agent must behave like the hand-written loop.

The model is a fake with scripted replies.
"""

from datetime import date
from types import SimpleNamespace

import pytest
from google.genai import types
from langgraph.graph import END

from app.agent.graph import AgentState, ask_graph, build_graph, next_step, run_tools
from app.agent.loop import GAVE_UP, MAX_STEPS, NO_ANSWER, ask
from tests.helpers import FakeModels, model_asks_for, model_says

TODAY = date(2026, 12, 1)
UNKNOWN_TOOL = ("delete_everything", {})


async def run(ask_function, replies, session=None):
    fake = FakeModels(replies)
    answer = await ask_function(
        "Where did my money go?",
        session=session,
        models=fake,
        model="test-model",
        today=TODAY,
    )
    return answer, fake.requests


def state(**changes) -> AgentState:
    start = AgentState(history=[], calls=[], wanted=[], steps=1, answer="")
    return {**start, **changes}


# --- each piece on its own -----------------------------------------------------------------


async def test_run_tools_returns_one_turn_with_every_result_in_order():
    wanted = [
        types.FunctionCall(name="delete_everything", args={}),
        types.FunctionCall(name="spend_by_category", args=None),
    ]
    runtime = SimpleNamespace(context=SimpleNamespace(session=None))

    update = await run_tools(state(wanted=wanted), runtime)

    [turn] = update["history"]
    assert turn.role == "user"
    names = [part.function_response.name for part in turn.parts]
    assert names == ["delete_everything", "spend_by_category"]
    assert [call.name for call in update["calls"]] == names
    assert update["calls"][1].args == {}  # None from the SDK becomes an empty dict
    assert turn.parts[0].function_response.response == update["calls"][0].result


@pytest.mark.parametrize(
    ("wanted", "steps", "expected"),
    [
        ([], 1, END),
        (["a tool"], 1, "run_tools"),
        (["a tool"], MAX_STEPS - 1, "run_tools"),
        (["a tool"], MAX_STEPS, END),
    ],
    ids=["no tool", "wants a tool", "one step left", "no steps left"],
)
def test_next_step(wanted, steps, expected):
    # call_model always sets an answer when the model wants no tool, so checking either is fine.
    answer = "" if wanted else "Hi!"
    now = state(wanted=wanted, steps=steps, answer=answer)

    assert next_step(now) == expected


def test_the_graph_has_the_boxes_and_arrows_of_the_picture():
    drawing = build_graph().get_graph()

    assert {(edge.source, edge.target, edge.conditional) for edge in drawing.edges} == {
        ("__start__", "call_model", False),
        ("call_model", "run_tools", True),
        ("call_model", "__end__", True),
        ("run_tools", "call_model", False),
    }


# --- the whole graph -----------------------------------------------------------------------


async def test_the_model_sees_the_whole_conversation_on_its_second_turn():
    # Without a reducer on history, the question is gone by now.
    replies = [model_asks_for(UNKNOWN_TOOL, signature=b"hidden"), model_says("Sorry.")]

    _, requests = await run(ask_graph, replies)

    history = requests[1]["contents"]
    assert [turn.role for turn in history] == ["user", "model", "user"]
    assert history[0].parts[0].text == "Where did my money go?"
    assert history[1].parts[0].thought_signature == b"hidden"


@pytest.mark.parametrize(
    "replies",
    [
        [model_says("Hi! Ask me about your spending.")],
        [model_asks_for(UNKNOWN_TOOL), model_says("Sorry, I can't.")],
        [model_asks_for(UNKNOWN_TOOL, ("top_merchants", None)), model_says("Sorry.")],
        [
            model_asks_for(("spend_by_category", {"month": "October"})),
            model_asks_for(UNKNOWN_TOOL),
            model_says("Which year do you mean?"),
        ],
        [types.GenerateContentResponse(candidates=[])],
    ],
    ids=["no tool", "one tool", "two tools at once", "two rounds", "blocked reply"],
)
async def test_the_graph_gives_the_same_answer_as_the_loop(replies):
    loop_answer, loop_requests = await run(ask, replies)
    graph_answer, graph_requests = await run(ask_graph, replies)

    assert graph_answer == loop_answer
    assert graph_requests == loop_requests  # it asked the model the same things, too


async def test_a_blocked_reply_gets_a_clear_message():
    answer, _ = await run(ask_graph, [types.GenerateContentResponse(candidates=[])])

    assert answer.text == NO_ANSWER


async def test_it_gives_up_politely_after_max_steps():
    answer, requests = await run(
        ask_graph, [model_asks_for(UNKNOWN_TOOL)] * (MAX_STEPS + 3)
    )

    assert len(requests) == MAX_STEPS
    assert (answer.text, answer.steps) == (GAVE_UP, MAX_STEPS)


async def test_two_questions_do_not_share_anything():
    # The graph is built once and reused, so nothing may be left over from the last question.
    await run(ask_graph, [model_asks_for(UNKNOWN_TOOL), model_says("Sorry.")])
    answer, requests = await run(ask_graph, [model_says("Hi!")])

    assert (answer.tool_calls, answer.steps) == ((), 1)
    assert len(requests[0]["contents"]) == 1


@pytest.mark.integration
async def test_real_numbers_reach_the_model(jan_2031_session):
    replies = [
        model_asks_for(("spend_by_category", {"month": "2031-01"})),
        model_says("You spent ₹400."),
    ]

    answer, requests = await run(ask_graph, replies, session=jan_2031_session)

    sent = requests[1]["contents"][-1].parts[0].function_response.response
    assert sent["total_spent"] == "400.00"
    assert answer.tool_calls[0].result == sent
