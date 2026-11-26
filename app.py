import gradio as gr

from agent import Agent, Chat

agent = Agent()


def respond(message: str, history: list[dict]) -> str:
    """Gradio calls this with the new message and the chat so far, as role/content dicts."""
    messages: Chat = [
        {"role": m["role"], "content": m["content"]}
        for m in history
        if isinstance(m["content"], str)  # text only; skip files and images
    ]
    messages.append({"role": "user", "content": message})
    result = agent.ask(messages)
    if result is None:
        return "Stopped: too many tool calls in a row."
    return result[-1].text


if __name__ == "__main__":
    gr.ChatInterface(respond, title="Donna").launch()
