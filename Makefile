.PHONY: setup test lint fmt
setup:  ; uv sync && uv run pre-commit install
test:   ; uv run pytest -q
lint:   ; uv run ruff check . && uv run ruff format --check . && uv run pyright
fmt:    ; uv run ruff format . && uv run ruff check --fix .
