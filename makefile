.PHONY: run ui test

run:
	uv run python main.py

ui:
	uv run python app.py

test:
	uv run pytest -v -x $(if $(K),-k "$(K)")
