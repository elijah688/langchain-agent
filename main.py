from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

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
        messages = agent.invoke({"messages": messages})["messages"]
        print("ai>", messages[-1].text)


if __name__ == "__main__":
    main()
