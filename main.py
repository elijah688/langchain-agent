from agent import Agent, Chat


def main() -> None:
    agent = Agent()
    messages: Chat = []
    while True:
        try:
            prompt = input("you> ")
        except EOFError, KeyboardInterrupt:
            break
        messages.append({"role": "user", "content": prompt})
        result = agent.ask(messages)
        if result is None:
            messages.pop()  # drop the prompt that never got an answer
            print("ai> Stopped: too many tool calls in a row.")
            continue
        messages = result
        print("ai>", messages[-1].text)


if __name__ == "__main__":
    main()
