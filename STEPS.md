# Stage 3: the same agent in LangChain, then LangGraph

## Done

- [x] Chat loop: `while` + `input()` in `main.py`, history kept in `messages`
- [x] Agent: `create_agent(model, tools, system_prompt)` on Gemini (`gemini-3.5-flash-lite`, Vertex, `global`)
- [x] Tools: `tools.py`, two wrappers with `@tool`, collected in `TOOLS`
- [x] Turn cap: `recursion_limit = 2 * MAX_TURNS` on `invoke` (each lap = model step + tools step); `GraphRecursionError` prints "Stopped" instead of crashing
- [x] Gradio chat UI: `app.py` with `gr.ChatInterface`, `make ui` (http://127.0.0.1:7860); agent setup moved to `agent.py` so the CLI and the UI share it

- [x] `Agent` class in `agent.py` (model can be swapped for a fake), type hints everywhere
- [x] Error handling: `wrap_tool_call` middleware turns a tool that raises into an error message for the model; unknown tool names were already handled by LangChain

## To do

- [ ] Streaming into Gradio: `agent.stream(...)`, and `respond` yields the growing reply
- [ ] See the tool calls: the `make debug` equivalent
- [ ] Donna system prompt with today's date (now: "You are a helpful assistant.")
- [ ] Tests with a fake model, like stage 2
- [ ] Check whether tool calls in one reply already run in parallel
- [ ] LangGraph: the same agent as a graph, with memory and a retry path
