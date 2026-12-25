"""The same agent as loop.py, drawn as a LangGraph graph.

    START -> call_model -- wants a tool? -- no --> END
                 ^               | yes
                 +-- run_tools <-+

The tools, the rules for the model and the step limit come from loop.py, so both versions
give the same answers. Compare the two files to see what LangGraph does for us.
"""

import operator
from dataclasses import dataclass
from datetime import date
from functools import cache
from typing import Annotated, Any, TypedDict

from google.genai import types
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Overwrite
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import (
    GAVE_UP,
    MAX_STEPS,
    NO_ANSWER,
    AgentAnswer,
    ModelClient,
    ToolCall,
    build_config,
)
from app.agent.tools import run_tool


class AgentState(TypedDict):
    """The notebook every node reads and writes."""

    # operator.add: what a node returns is added to these two lists. The other keys are replaced.
    history: Annotated[list[types.Content], operator.add]  # the conversation so far
    calls: Annotated[list[ToolCall], operator.add]  # every tool we ran
    wanted: list[types.FunctionCall]  # the tools the model wants right now
    steps: int  # how many times we asked the model
    answer: str  # empty until the model answers in words


@dataclass(frozen=True)
class Context:
    """What the nodes need but never change. It's given to the run, not kept in the state."""

    session: AsyncSession
    models: ModelClient
    model: str
    config: types.GenerateContentConfig


async def call_model(state: AgentState, runtime: Runtime[Context]) -> dict[str, Any]:
    """Node 1: ask the model. It either wants tools or answers in words."""
    context = runtime.context
    response = await context.models.generate_content(
        model=context.model, contents=state["history"], config=context.config
    )
    steps = state["steps"] + 1

    if response.function_calls and steps < MAX_STEPS:
        # The model's turn exactly as it came: it carries Gemini 3's hidden thought signature.
        return {
            "steps": steps,
            "wanted": response.function_calls,
            "history": [response.candidates[0].content],
        }

    # The model answered in words, or it still wants tools but is out of steps.
    answer = GAVE_UP if response.function_calls else response.text or NO_ANSWER
    # In history too: the model only reads history, so the next question needs it there.
    answer_turn = types.Content(role="model", parts=[types.Part.from_text(text=answer)])
    return {"steps": steps, "wanted": [], "answer": answer, "history": [answer_turn]}


async def run_tools(state: AgentState, runtime: Runtime[Context]) -> dict[str, Any]:
    """Node 2: run every tool the model wants, and send all the results back in one turn."""
    total_call = []  # for us: what ran
    parts = []  # for the model: the results
    for tool in state["wanted"]:
        args = dict(tool.args or {})
        result = await run_tool(runtime.context.session, tool.name, args)
        total_call.append(ToolCall(tool.name, args, result))
        parts.append(types.Part.from_function_response(name=tool.name, response=result))

    return {
        "calls": total_call,
        "history": [types.Content(role="user", parts=parts)],
    }


def next_step(state: AgentState) -> str:
    """The question on the arrow after call_model. Returns the next node's name, or END.

    Stop when the model wants no tool, or when we already asked it MAX_STEPS times.
    """
    if state["answer"] or state["steps"] >= MAX_STEPS:
        return END
    return "run_tools"


@cache
def build_graph(memory: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Draw the graph from the picture at the top. Built once per memory, then reused."""
    graph = StateGraph(AgentState, context_schema=Context)
    graph.add_node("call_model", call_model)
    graph.add_node("run_tools", run_tools)

    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", next_step, ["run_tools", END])
    graph.add_edge("run_tools", "call_model")

    return graph.compile(checkpointer=memory)


def new_memory() -> InMemorySaver:
    """A checkpointer that keeps chats until the program stops.

    LangGraph only loads types it knows, so ours are listed here.
    """
    our_types = [
        ("google.genai.types", "Content"),
        ("google.genai.types", "FunctionCall"),
        ("app.agent.loop", "ToolCall"),
    ]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=our_types))


async def ask_graph(
    question: str,
    *,
    session: AsyncSession,
    models: ModelClient,
    model: str,
    today: date,
    memory: BaseCheckpointSaver | None = None,
    chat_id: str | None = None,
) -> AgentAnswer:
    """Answer one question. Same inputs and same kind of answer as ask() in loop.py.

    With a memory and a chat_id, the question continues that chat.
    """
    question_turn = types.Content(
        role="user", parts=[types.Part.from_text(text=question)]
    )
    # A saved chat still holds the last question's calls. [] would only be added to them, so
    # Overwrite replaces the list. history isn't overwritten: the chat must stay.
    start = AgentState(
        history=[question_turn], calls=Overwrite([]), wanted=[], steps=0, answer=""
    )
    context = Context(session, models, model, build_config(today))

    # next_step stops the run politely. This limit is the safety net behind it: LangGraph's
    # own default is 10,007 steps, which could mean thousands of model requests.
    config = {"recursion_limit": 2 * MAX_STEPS, "configurable": {"thread_id": chat_id}}
    end = await build_graph(memory=memory).ainvoke(
        start, context=context, config=config
    )
    return AgentAnswer(
        text=end["answer"] or GAVE_UP,
        tool_calls=tuple(end["calls"]),
        steps=end["steps"],
    )
