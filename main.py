from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError

import config
from tools import TOOLS


def main():
    model = ChatGoogleGenerativeAI(
        model=config.MODEL, vertexai=True, project=config.PROJECT, location=config.LOCATION
    )
    agent = create_agent(model, tools=TOOLS, system_prompt="You are a helpful assistant.")

    messages = []
    while True:
        try:
            prompt = input("you> ")
        except EOFError, KeyboardInterrupt:
            break
        messages.append({"role": "user", "content": prompt})
        try:
            # each lap is 2 graph steps (model, then tools), so this allows MAX_TURNS model calls
            limit = {"recursion_limit": 2 * config.MAX_TURNS}
            messages = agent.invoke({"messages": messages}, limit)["messages"]
        except GraphRecursionError:
            messages.pop()  # drop the prompt that never got an answer
            print("ai> Stopped: too many tool calls in a row.")
            continue
        print("ai>", messages[-1].text)


if __name__ == "__main__":
    main()
