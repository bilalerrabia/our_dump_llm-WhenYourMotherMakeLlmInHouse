# Colab cells — tokenizer + data preparation (CPU-only runtime works)

These cells train the 8192-total-vocab byte-level BPE tokenizer (8191 BPE tokens + EOS `<|endoftext|>` at id **8191**) on a 300 MB FineWeb-Edu sample, prepare 1.3B tokens into Google Drive with a disjoint 10M-token validation shard, resume after a disconnect, optionally extend to 2.6B tokens, and verify/copy the shards to local disk. No GPU is used or required.

Expected disk use: 1.3B uint16 tokens = 2.6 GB train + ~20 MB val; 2.6B = ~5.2 GB + ~20 MB. Local Colab disk has ~78 GB free.

## Cell 0 — config, Drive mount, directories (Python)

```python
from google.colab import drive
drive.mount('/content/drive')
import pathlib

DRIVE_ROOT = pathlib.Path('/content/drive/MyDrive/our_llm')
REPO_DIR = pathlib.Path('/content/repo')
REPO_URL = 'https://github.com/bilalerrabia/our_dump_llm-WhenYourMotherMakeLlmInHouse.git'  # change if needed
BRANCH = 'stage2'

(DRIVE_ROOT / 'tokenizer').mkdir(parents=True, exist_ok=True)
(DRIVE_ROOT / 'data').mkdir(parents=True, exist_ok=True)
print(DRIVE_ROOT)
```

## Cell 1 — get the repo and install CPU-compatible extras (bash)

`requirements-colab.txt` deliberately does **not** reinstall torch; it pins `tokenizers<1.0` because the 1.x pre-release rework has no `trainers`/`ByteLevel`.

```bash
%%bash
set -euo pipefail
REPO_DIR=/content/repo
REPO_URL=https://github.com/bilalerrabia/our_dump_llm-WhenYourMotherMakeLlmInHouse.git
BRANCH=stage2

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
git fetch origin "$BRANCH" || true
git checkout "$BRANCH" || true
pip install -q -r requirements-colab.txt

python - <<'PY'
import sys, numpy, torch, tokenizers, datasets
print("python", sys.version.split()[0])
print("numpy", numpy.__version__)
print("torch", torch.__version__, "cuda_available", torch.cuda.is_available())
print("tokenizers", tokenizers.__version__)
print("datasets", datasets.__version__)
PY
```

Dataset names are `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, split `train` (verified with `datasets.get_dataset_config_names` / streaming load).

## Cell 2 — train the tokenizer on 300 MB of FineWeb-Edu (CPU; run once)

Streams the dataset (no full download), trains byte-level BPE with total vocab **exactly 8192** including EOS id **8191**, writes `tokenizer.json` atomically, and prints its sha256. Record the sha256; the manifest stores it. If the cell disconnects before finishing, just rerun it (the output is written atomically).

```bash
%%bash
set -euo pipefail
REPO_DIR=/content/repo
DRIVE_ROOT=/content/drive/MyDrive/our_llm
TOKENIZER="$DRIVE_ROOT/tokenizer/tokenizer.json"
cd "$REPO_DIR"

if [ -f "$TOKENIZER" ]; then
  echo "Tokenizer already exists; sha256:"
  sha256sum "$TOKENIZER"
else
  python scripts/train_tokenizer.py \
    --dataset HuggingFaceFW/fineweb-edu \
    --dataset-config sample-10BT \
    --split train \
    --sample-mb 300 \
    --vocab-size 8192 \
    --eos-token '<|endoftext|>' \
    --out "$TOKENIZER"
  sha256sum "$TOKENIZER"
fi
```

## Cell 3 — prepare 1.3B train tokens + 10M validation tokens into Drive (CPU)

Writes little-endian `uint16` shards (~100M tokens each, document-boundary-safe), appends EOS after every document, assigns validation documents deterministically by SHA-1 doc-id hash (disjoint from train), and atomically updates `manifest.json` after each shard. All writes are temporary-file + fsync + rename, so a disconnect can be resumed safely.

```bash
%%bash
set -euo pipefail
REPO_DIR=/content/repo
DRIVE_ROOT=/content/drive/MyDrive/our_llm
TOKENIZER="$DRIVE_ROOT/tokenizer/tokenizer.json"
cd "$REPO_DIR"

python -m src.prepare_data \
  --dataset HuggingFaceFW/fineweb-edu \
  --dataset-config sample-10BT \
  --split train \
  --out-dir "$DRIVE_ROOT/data" \
  --tokenizer hf \
  --tokenizer-path "$TOKENIZER" \
  --vocab-size 8192 \
  --eos-token-id 8191 \
  --max-tokens 1300000000 \
  --val-tokens 10000000 \
  --shard-tokens 100000000 \
  --dtype auto \
  --seed 123 \
  --doc-batch 1024 \
  --resume
```

## Cell 4 — resume after a disconnect (rerun the same command)

If a Colab session disconnects or is killed mid-shard, rerun Cell 3 exactly as above. `prepare_data` reads `$DRIVE_ROOT/data/manifest.json`, verifies every existing shard's size and sha256, prints `resume from doc ...`, skips committed documents in the stream, and continues. Re-running after completion is a no-op (`already complete`).

To check progress at any time (CPU shell):

```bash
%%bash
set -euo pipefail
python - <<'PY'
import json, pathlib
p = pathlib.Path('/content/drive/MyDrive/our_llm/data/manifest.json')
m = json.loads(p.read_text())
print({k: m[k] for k in ('status', 'dtype', 'vocab_size', 'eos_token_id', 'train_tokens', 'val_tokens', 'target_train_tokens', 'target_val_tokens', 'tokenizer_hash')})
print('shards:', len(m['shards']), 'val_shard:', None if m['val_shard'] is None else m['val_shard']['tokens'])
print('resume_state:', m['resume_state'])
PY
```

## Cell 5 (optional) — extend 1.3B to 2.6B tokens

The validation target is kept from the first run and the validation shard is left byte-identical; **new train shards are appended** after the existing ones, which remain byte-identical. Resume state continues from the last processed document.

```bash
%%bash
set -euo pipefail
REPO_DIR=/content/repo
DRIVE_ROOT=/content/drive/MyDrive/our_llm
TOKENIZER="$DRIVE_ROOT/tokenizer/tokenizer.json"
cd "$REPO_DIR"

python -m src.prepare_data \
  --dataset HuggingFaceFW/fineweb-edu \
  --dataset-config sample-10BT \
  --split train \
  --out-dir "$DRIVE_ROOT/data" \
  --tokenizer hf \
  --tokenizer-path "$TOKENIZER" \
  --vocab-size 8192 \
  --eos-token-id 8191 \
  --max-tokens 2600000000 \
  --val-tokens 10000000 \
  --shard-tokens 100000000 \
  --dtype auto \
  --seed 123 \
  --doc-batch 1024 \
  --resume
```

If the run was interrupted, rerun this cell; it resumes the extension the same way.

## Cell 6 — verify shards on Drive (CPU)

Checks manifest schema, every file's existence/size, and every sha256.

```bash
%%bash
set -euo pipefail
REPO_DIR=/content/repo
DRIVE_ROOT=/content/drive/MyDrive/our_llm
cd "$REPO_DIR"
python -m src.sharded_data verify --manifest "$DRIVE_ROOT/data/manifest.json"
```

## Cell 7 — copy shards to local disk with sha256 verification (CPU)

Copies `manifest.json` plus all train and validation shards from Drive to `/content/data` (streaming copy; temp file + fsync + atomic replace; sha256 checked before each destination file is committed), then re-verifies the local copy.

```bash
%%bash
set -euo pipefail
REPO_DIR=/content/repo
DRIVE_ROOT=/content/drive/MyDrive/our_llm
cd "$REPO_DIR"
mkdir -p /content/data

python -m src.sharded_data copy \
  --manifest "$DRIVE_ROOT/data/manifest.json" \
  --src "$DRIVE_ROOT/data" \
  --dst /content/data

python -m src.sharded_data verify --manifest /content/data/manifest.json
```

## Notes

- `--tokenizer hf --tokenizer-path <tokenizer.json>` is the Decision D1 path. `--vocab-size 8192` is the total vocabulary including the single EOS special token; EOS id is **8191**.
- `--dtype auto` picks `uint16` because 8192 <= 65535; it raises for `uint16` if a larger vocab is ever used. Data files are little-endian.
- `--num-proc` is accepted for CLI compatibility but the current implementation encodes in one process using batched calls (`--doc-batch`).
- `--resume` is the default; pass `--overwrite` only to rebuild a directory from scratch.
- If `datasets` needs authentication/rate-limit relief, set `HF_TOKEN` in the Colab environment before running Cell 2/3.
- CPU-only runtime is sufficient for every cell on this page; training the model on a T4 is a separate stage.