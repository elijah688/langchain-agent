# Stage 3: the same agent in LangChain, then LangGraph

## Done

- [x] Chat loop: `while` + `input()` in `main.py`, history kept in `messages`
- [x] Agent: `create_agent(model, tools, system_prompt)` on Gemini (`gemini-3.5-flash-lite`, Vertex, `global`)
- [x] Tools: `tools.py`, two wrappers with `@tool`, collected in `TOOLS`
- [x] Turn cap: `recursion_limit = 2 * MAX_TURNS` on `invoke` (each lap = model step + tools step); `GraphRecursionError` prints "Stopped" instead of crashing

## To do

- [ ] Error handling: a tool that raises (bad date) crashes the whole agent; send the model an error instead
- [ ] Streaming: `agent.stream(...)` so text prints as it arrives
- [ ] See the tool calls: the `make debug` equivalent
- [ ] Donna system prompt with today's date (now: "You are a helpful assistant.")
- [ ] Tests with a fake model, like stage 2
- [ ] Check whether tool calls in one reply already run in parallel
- [ ] LangGraph: the same agent as a graph, with memory and a retry path
- [ ] Later: Gradio chat UI (`gr.ChatInterface`)
