.PHONY: all test train compare

all:
	@clear
	@uv sync
	@uv run python3 main.py

test:
	@uv run pytest -q

train:
	@uv run python src/train.py

compare:
	@uv run python src/compare.py