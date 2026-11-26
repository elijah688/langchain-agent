from collections.abc import Iterator

import gradio as gr

from agent import Agent, Chat

agent = Agent()


def respond(message: str, history: list[dict]) -> Iterator[str]:
    """Gradio calls this with the new message and the chat so far, as role/content dicts.

    It's a generator: each yield is the reply so far, and Gradio redraws it, so the
    answer appears as the model writes it.
    """
    messages: Chat = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if isinstance(m["content"], str)  # text only; skip files and images
    ]
    messages.append({"role": "user", "content": message})
    reply = ""
    for piece in agent.stream(messages):
        reply += piece
        yield reply


if __name__ == "__main__":
    gr.ChatInterface(respond, title="Donna").launch()
