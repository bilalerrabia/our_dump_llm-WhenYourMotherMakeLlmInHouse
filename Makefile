.PHONY: all test train compare corpus

all:
	@clear
	@uv sync
	@uv run python3 main.py

test:
	@uv run pytest -q

train:
	@uv run python src/train.py --precision fp32 --attn gqa --n-kv-heads 3 --steps 200 --micro-batch 8 --grad-accum 1 --global-batch-tokens 0 --context-length 128 --eval-every 50 --eval-batches 10

compare:
	@uv run python src/compare.py

corpus:
	@uv run python -m src.corpus data