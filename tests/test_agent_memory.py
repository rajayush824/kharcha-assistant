"""The LangGraph agent remembers a chat.

The model is a fake with scripted replies.
"""

from datetime import date

from google.genai import types

from app.agent.graph import ask_graph, new_memory
from app.agent.loop import GAVE_UP, MAX_STEPS, NO_ANSWER, AgentAnswer
from tests.helpers import FakeModels, model_asks_for, model_says

UNKNOWN_TOOL = ("delete_everything", {})


async def ask(question, replies, memory=None, chat_id=None):
    """Returns the answer, and what the model saw on its last turn as (role, text) pairs."""
    fake = FakeModels(replies)
    answer = await ask_graph(
        question,
        session=None,
        models=fake,
        model="test-model",
        today=date(2026, 12, 1),
        memory=memory,
        chat_id=chat_id,
    )
    seen = fake.requests[-1]["contents"]
    return answer, [(turn.role, turn.parts[0].text) for turn in seen]


# --- step 1: the checkpointer and the thread_id --------------------------------------------


async def test_step1_the_same_chat_remembers_the_first_question():
    memory = new_memory()
    await ask("October?", [model_says("Rent.")], memory, "chat-1")

    _, seen = await ask("And September?", [model_says("Food.")], memory, "chat-1")

    assert seen[0] == ("user", "October?")
    assert seen[-1] == ("user", "And September?")


async def test_step1_another_chat_starts_fresh():
    memory = new_memory()
    await ask("October?", [model_says("Rent.")], memory, "chat-1")

    _, seen = await ask("And September?", [model_says("Food.")], memory, "chat-2")

    assert seen == [("user", "And September?")]


async def test_step1_without_a_memory_nothing_is_kept():
    await ask("October?", [model_says("Rent.")])

    _, seen = await ask("And September?", [model_says("Food.")])

    assert seen == [("user", "And September?")]


# --- step 2: the model's own answers -------------------------------------------------------


async def test_step2_the_model_sees_its_own_last_answer():
    memory = new_memory()
    await ask("October?", [model_says("Rent.")], memory, "chat-1")

    _, seen = await ask("And September?", [model_says("Food.")], memory, "chat-1")

    assert seen == [
        ("user", "October?"),
        ("model", "Rent."),
        ("user", "And September?"),
    ]


async def test_step2_every_question_gets_a_turn_even_without_a_real_answer():
    # A chat must never end on an unanswered tool request: Gemini would refuse the next question.
    memory = new_memory()
    blocked = types.GenerateContentResponse(candidates=[])
    await ask("One?", [blocked], memory, "blocked")
    await ask("One?", [model_asks_for(UNKNOWN_TOOL)] * MAX_STEPS, memory, "gave up")

    _, after_blocked = await ask("Two?", [model_says("Hi!")], memory, "blocked")
    _, after_gave_up = await ask("Two?", [model_says("Hi!")], memory, "gave up")

    assert after_blocked[-2:] == [("model", NO_ANSWER), ("user", "Two?")]
    assert after_gave_up[-2:] == [("model", GAVE_UP), ("user", "Two?")]


# --- step 3: the tools of this question only -----------------------------------------------


async def test_step3_an_answer_lists_only_its_own_tools():
    memory = new_memory()
    first, _ = await ask(
        "October?",
        [model_asks_for(UNKNOWN_TOOL), model_says("Sorry.")],
        memory,
        "chat-1",
    )
    second, seen = await ask("Thanks!", [model_says("Bye!")], memory, "chat-1")

    assert len(first.tool_calls) == 1
    assert (second.tool_calls, second.steps) == ((), 1)
    assert len(seen) == 5  # but the model still sees the whole chat, tools included


async def test_step3_tool_turns_are_saved_unchanged():
    memory = new_memory()
    request = model_asks_for(UNKNOWN_TOOL, signature=b"hidden")
    await ask("October?", [request, model_says("Sorry.")], memory, "chat-1")
    fake = FakeModels([model_says("Bye!")])

    await ask_graph(
        "Thanks!",
        session=None,
        models=fake,
        model="test-model",
        today=date(2026, 12, 1),
        memory=memory,
        chat_id="chat-1",
    )

    assert fake.requests[0]["contents"][1] == request.candidates[0].content


# --- already done for you ------------------------------------------------------------------


def test_only_our_own_types_are_loaded_from_a_saved_chat():
    # AgentAnswer isn't on the list in new_memory, so it must not come back as an object.
    serde = new_memory().serde
    saved = serde.dumps_typed(AgentAnswer(text="Hi!", tool_calls=(), steps=1))

    assert not isinstance(serde.loads_typed(saved), AgentAnswer)
