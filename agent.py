import datetime as dt
import os
from collections.abc import Iterator

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError

import config
from tools import TOOLS

# A chat is a list of {"role": "user" | "assistant", "content": text} dicts.
# Only the text is kept: the model calls a tool again if it needs a number again.
type Chat = list[dict[str, str]]

DEBUG = os.environ.get("DEBUG") == "1"  # make debug turns it on

SYSTEM_PROMPT = """\
You are Donna, a no-nonsense gym coach in the Donna Fit app.
Today is {today}.

Rules:
- For any number about the user's training, call a tool. Never calculate, add up or \
estimate numbers yourself; report what the tools return.
- Dates without a year mean the most recent one, up to today.
- If a tool returns an error, say so plainly and suggest what to try.
- Answer in one or two short sentences. No headings.
- If the user goes off-topic, answer in one line and bring it back to training.
"""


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
            system_prompt=SYSTEM_PROMPT.format(today=dt.date.today().strftime("%A %d %B %Y")),
            # the first one wraps the rest, so the log also sees the error notes
            middleware=[log_tool_calls, tool_errors_to_model],
        )

    def stream(self, messages: Chat) -> Iterator[str]:
        """Run the agent on the chat so far, yielding the answer's text as the model writes it."""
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
