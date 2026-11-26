# Stage 3: the same agent in LangChain, then LangGraph

## Done

- [x] Chat loop: `while` + `input()` in `main.py`, history kept in `messages`
- [x] Agent: `create_agent(model, tools, system_prompt)` on Gemini (`gemini-3.5-flash-lite`, Vertex, `global`)
- [x] Tools: `tools.py`, two wrappers with `@tool`, collected in `TOOLS`
- [x] Turn cap: `recursion_limit = 2 * MAX_TURNS` on `invoke` (each lap = model step + tools step); `GraphRecursionError` prints "Stopped" instead of crashing
- [x] Gradio chat UI: `app.py` with `gr.ChatInterface`, `make ui` (http://127.0.0.1:7860); agent setup moved to `agent.py` so the CLI and the UI share it

- [x] `Agent` class in `agent.py` (model can be swapped for a fake), type hints everywhere
- [x] Error handling: `wrap_tool_call` middleware turns a tool that raises into an error message for the model; unknown tool names were already handled by LangChain
- [x] Parallel tool calls: free. LangChain already runs the tool calls from one reply at the same time (proved with the stage 2 barrier trick: 2 tools that only finish together both returned ok)
- [x] Streaming into Gradio: `Agent.stream()` uses `stream_mode="messages"` and yields the model's text; `respond` yields the growing reply
- [x] One path: `ask` removed, the terminal chat and Gradio both run on `Agent.stream`; history keeps the answer text only
- [x] See the tool calls: `log_tool_calls` middleware prints `[tool] name(args) -> result` when `DEBUG=1`; `make debug`
- [x] Donna system prompt with today's date: tools for every number, short answers, back to training when off-topic
- [x] Tests with a fake model: `tests/test_agent.py`, 7 tests (tools, unknown exercise, bad date, turn cap, streaming, memory), `make test`

## To do

- [ ] LangGraph: the same agent as a graph, with memory and a retry path
