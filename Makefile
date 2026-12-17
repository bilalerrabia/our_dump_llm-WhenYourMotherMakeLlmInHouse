.PHONY: all test train compare corpus

all:
	@clear
	@uv sync
	@uv run python3 main.py

test:
	@uv run pytest -q

train:
	@uv run python src/train.py --attn gqa --n-kv-heads 3

compare:
	@uv run python src/compare.py

corpus:
	@uv run python -m src.corpus data