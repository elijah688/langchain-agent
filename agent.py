from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError

import config
from tools import TOOLS

# A chat is a list of messages: plain {"role": ..., "content": ...} dicts for what we add,
# LangChain message objects (HumanMessage, AIMessage, ToolMessage) for what the agent adds.
type Chat = list[AnyMessage | dict[str, str]]


class Agent:
    def __init__(self, model: BaseChatModel | None = None) -> None:
        """Pass a model to swap Gemini out, e.g. a fake one in tests."""
        model = model or ChatGoogleGenerativeAI(
            model=config.MODEL, vertexai=True, project=config.PROJECT, location=config.LOCATION
        )
        self._graph = create_agent(model, tools=TOOLS, system_prompt="You are a helpful assistant.")

    def ask(self, messages: Chat) -> list[AnyMessage] | None:
        """Run the agent on the chat so far. Returns the longer chat, or None at the turn cap."""
        try:
            # each lap is 2 graph steps (model, then tools), so this allows MAX_TURNS model calls
            limit = {"recursion_limit": 2 * config.MAX_TURNS}
            return self._graph.invoke({"messages": messages}, limit)["messages"]
        except GraphRecursionError:
            return None
