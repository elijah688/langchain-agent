.PHONY: run debug ui test

run:
	uv run python main.py

debug:
	DEBUG=1 uv run python main.py

ui:
	uv run python app.py

test:
	uv run pytest -v -x $(if $(K),-k "$(K)")
