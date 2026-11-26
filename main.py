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
        print("ai> ", end="", flush=True)
        reply = ""
        for piece in agent.stream(messages):
            print(piece, end="", flush=True)
            reply += piece
        print()
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
