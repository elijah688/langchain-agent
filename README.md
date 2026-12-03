# langchain-agent

A LangChain agent on Gemini (Vertex AI) with tools, streaming, error handling and a Gradio chat page.

It is a small gym coach that answers questions about a training log. The model decides which tool to call. Python does all the maths.

[tool-loop](https://github.com/elijah688/tool-loop) is the same agent built with no framework.

```
you> what's my best squat?
  [tool] get_personal_record({'exercise': 'squat'}) -> {..., "weight_kg": 110.0, "reps": 5, "e1rm_kg": 128.3}
ai> Your best squat is 110 kg for 5 reps, with an estimated one-rep max of 128.3 kg set on November 9, 2026.
```

## How it works

```mermaid
flowchart TD
    CLI[main.py: terminal chat] --> S[Agent.stream]
    UI[app.py: Gradio chat] --> S
    S --> M[Model: Gemini]
    M --> Q{Any tool calls?}
    Q -- no --> A[Stream the answer]
    Q -- yes --> W[Middleware: log the call, catch errors]
    W --> T[Tools: personal record, weekly volume]
    T --> M
```

- **Agent:** `create_agent` runs the loop between the model and the tools. The terminal and Gradio use the same `Agent.stream`.
- **Errors:** a `wrap_tool_call` middleware turns an exception in a tool into an error message for the model.
- **Turn limit:** `recursion_limit` counts graph steps, and each lap is two steps. So the limit is `2 * MAX_TURNS`.
- **Streaming:** `stream_mode="messages"`, with a filter that keeps only the text of the model.
- **Tests:** a fake chat model replaces Gemini, so the tests run offline.

## Trade-offs

| Choice | Gain | Cost |
|---|---|---|
| LangChain instead of my own loop | The loop, the tool schemas and the parallel tool calls come for free | More dependencies, and the control flow is less visible |
| `recursion_limit` as the turn limit | No code of my own | It counts graph steps, so the number is not obvious |
| The history keeps only the text of the answers | Short history | The model must call a tool again to get a number again |
| The caller keeps the history | The agent holds no state | The history is lost on exit |
| The prompt forbids the model to calculate | Numbers come from tested Python code | Nothing checks the final answer against the tool results |

## Run it

You need Python 3.14, [uv](https://docs.astral.sh/uv/) and a Google Cloud project with Vertex AI turned on.

```sh
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=your-project

make run     # terminal chat
make debug   # terminal chat, with each tool call printed
make ui      # Gradio chat on http://127.0.0.1:7860
make test    # offline tests
```

Settings are in `config.py`. You can override each one with an environment variable.
