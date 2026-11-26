import os
from collections.abc import Iterator

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError

import config
from tools import TOOLS

# A chat is a list of messages: plain {"role": ..., "content": ...} dicts for what we add,
# LangChain message objects (HumanMessage, AIMessage, ToolMessage) for what the agent adds.
type Chat = list[AnyMessage | dict[str, str]]

DEBUG = os.environ.get("DEBUG") == "1"  # make debug turns it on


@wrap_tool_call
def log_tool_calls(request, handler) -> ToolMessage:
    """Middleware around every tool call: with DEBUG=1, print what was called and what came back."""
    result = handler(request)
    if DEBUG:
        call = request.tool_call
        print(f"  [tool] {call['name']}({call['args']}) -> {getattr(result, 'content', result)}")
    return result


@wrap_tool_call
def tool_errors_to_model(request, handler) -> ToolMessage:
    """Middleware around every tool call: a tool that raises becomes an error the model
    can read, instead of crashing the agent. Same idea as stage 2's try/except."""
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"error: {type(e).__name__}: {e}",
            tool_call_id=request.tool_call["id"],
            name=request.tool_call["name"],
            status="error",
        )


class Agent:
    def __init__(self, model: BaseChatModel | None = None) -> None:
        """Pass a model to swap Gemini out, e.g. a fake one in tests."""
        model = model or ChatGoogleGenerativeAI(
            model=config.MODEL, vertexai=True, project=config.PROJECT, location=config.LOCATION
        )
        self._graph = create_agent(
            model,
            tools=TOOLS,
            system_prompt="You are a helpful assistant.",
            # the first one wraps the rest, so the log also sees the error notes
            middleware=[log_tool_calls, tool_errors_to_model],
        )

    def ask(self, messages: Chat) -> list[AnyMessage] | None:
        """Run the agent on the chat so far. Returns the longer chat, or None at the turn cap."""
        try:
            return self._graph.invoke({"messages": messages}, self._limit())["messages"]
        except GraphRecursionError:
            return None

    def stream(self, messages: Chat) -> Iterator[str]:
        """Like ask, but yields the answer's text piece by piece as the model writes it."""
        try:
            # stream_mode="messages" hands over every bit of every message as it's made
            for piece, meta in self._graph.stream(
                {"messages": messages}, self._limit(), stream_mode="messages"
            ):
                # only the model's text; skip tool results and the tool-call bits
                if meta.get("langgraph_node") == "model" and piece.text:
                    yield piece.text
        except GraphRecursionError:
            yield "\nStopped: too many tool calls in a row."

    def _limit(self) -> dict:
        # each lap is 2 graph steps (model, then tools), so this allows MAX_TURNS model calls
        return {"recursion_limit": 2 * config.MAX_TURNS}
