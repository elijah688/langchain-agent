"""Tests for our code: the tools, the middleware, the turn cap, streaming and memory.

The model is always a fake that plays back scripted replies: no network, no cost,
and the same result every run. Run: make test (or make test K=turn_cap).
"""

from itertools import count

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from pydantic import Field

import config
from agent import Agent
from tools import get_personal_record, get_weekly_volume

_ids = count()


class FakeModel(FakeMessagesListChatModel):
    """Pretends to be Gemini: plays back the replies we script and remembers what it was sent."""

    received: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.received.append(messages)
        return super()._generate(messages, *args, **kwargs)


def call(name: str, **args) -> AIMessage:
    """A scripted model reply that says 'please run this tool'."""
    n = next(_ids)
    return AIMessage(
        content="", id=f"m{n}", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}]
    )


def answer(text: str) -> AIMessage:
    """A scripted model reply with plain text."""
    return AIMessage(content=text, id=f"m{next(_ids)}")


def run(agent: Agent, prompt: str) -> str:
    return "".join(agent.stream([{"role": "user", "content": prompt}]))


# --- the tools on their own, no model ---------------------------------------


def test_personal_record_reads_the_log():
    pr = get_personal_record.invoke({"exercise": "squat"})
    assert (pr["date"], pr["weight_kg"], pr["reps"], pr["e1rm_kg"]) == ("2026-11-09", 110, 5, 128.3)


def test_weekly_volume_has_a_total():
    assert get_weekly_volume.invoke({"date": "2026-11-09"})["total_kg"] == 2775


def test_unknown_exercise_is_an_error_not_a_crash():
    assert "error" in get_personal_record.invoke({"exercise": "curl"})


# --- the agent, with a fake model --------------------------------------------


def test_bad_date_does_not_crash_the_agent():
    fake = FakeModel(responses=[call("get_weekly_volume", date="not-a-date"), answer("Bad date.")])
    assert run(Agent(model=fake), "x") == "Bad date."
    tool_result = fake.received[1][-1]  # what the model saw after the tool ran
    assert "ValueError" in tool_result.content


def test_turn_cap_stops_a_model_that_never_stops(monkeypatch):
    monkeypatch.setattr(config, "MAX_TURNS", 2)
    fake = FakeModel(responses=[call("get_personal_record", exercise="squat") for _ in range(10)])
    assert run(Agent(model=fake), "x").endswith("Stopped: too many tool calls in a row.")
    assert len(fake.received) == 2


def test_stream_has_only_the_model_text():
    fake = FakeModel(
        responses=[call("get_personal_record", exercise="squat"), answer("Best squat: 110 x 5.")]
    )
    reply = run(Agent(model=fake), "best squat?")
    assert reply == "Best squat: 110 x 5."  # no tool JSON like "e1rm_kg" leaked in


def test_history_reaches_the_model():
    fake = FakeModel(responses=[answer("Eli.")])
    chat = [
        {"role": "user", "content": "my name is Eli"},
        {"role": "assistant", "content": "Hi Eli."},
        {"role": "user", "content": "what's my name?"},
    ]
    "".join(Agent(model=fake).stream(chat))
    sent = [m.content for m in fake.received[0]]
    assert sent[-3:] == ["my name is Eli", "Hi Eli.", "what's my name?"]
