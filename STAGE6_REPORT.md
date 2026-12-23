# Stage 6 report

Branch `stage6` from `stage5`. Scope: todo items 1, 2, 2b, 3. Training forward
is untouched: `tests/test_golden.py` passes unchanged without regenerating
`tests/golden/*.npy`.

## Test results

Environment: `/tmp/s4venv`, Python 3.13.14, torch 2.16.0+cpu (CPU only, no GPU,
no network datasets).

```
python -m pytest -q
255 passed in 65.71s (0:01:05)
```

Stage 5 baseline was 244 passed. Stage 6 adds `tests/test_stage6.py` with 11
test functions (255 total):

- `test_matching_latex_out_tex_and_render`: LaTeX booktabs table content,
  7 columns, header comment with vocab size, `--out-tex` file written.
- `test_prepare_data_new_flags_text_field_and_manifest_fields`: `--config`,
  `--text-field`, `--skip-docs`, `--val-from`, `--shard-range`,
  default `--max-tokens == 1_300_000_000`, manifest records dataset/config/
  document offset/text field/tokenizer hash, skipped docs absent from shards,
  missing text field raises a clear error.
- `test_chunked_preparation_fixed_val_offsets_and_manifest_consistency`:
  two chunks bypass earlier docs; offsets contiguous; fixed validation shard
  identical bytes/sha/tokens across chunks; val docs excluded from train;
  global shard naming from `--shard-range`; combined train tokens equal
  expected train docs with no gap/duplicate; resume manifest mismatch and
  tampered `--val-from` source rejected.
- `test_chunk_resume_matches_uninterrupted`: simulated disconnect mid-chunk,
  resume produces identical shards/val/manifest metadata/bytes.
- `test_chunked_loader_order_boundaries_and_exact_restore`: loader reads chunk
  0 then chunk 1 in global window order, windows stay inside shards, one epoch
  visits every window index once (no replacement), exact state restore across
  epoch rollover incl. batch tensors/val batch, state hash/chunk-order
  rejection, validation batches fixed/identical.
- `test_chunk_manifest_consistency_errors`: tokenizer hash, dataset config,
  validation shard mismatch, non-contiguous offsets, missing val shard,
  empty chunk list rejected.
- `test_train_cli_accepts_chunk_manifests`: tiny 2-step CPU train with
  `--data-manifests` using two chunks; tokens_seen and combined manifest hash
  match; run completes.
- `test_tokenizer_new_flags_and_text_field_streaming`: `--config`,
  `--text-field`, `--sample-size-mb`, streaming custom field, `--info-out`
  JSON sha256 equals saved tokenizer file hash.
- `test_zero_shot_normalizers_cover_all_tasks`: ARC-Easy/HellaSwag/PIQA/SciQ
  record normalization + generic normalized records.
- `test_zero_shot_scoring_batch_matches_single_and_metrics`: batched scoring
  equals single-item scoring, sum logprob/token normalization, acc vs acc_norm
  definitions.
- `test_eval_zero_shot_cli_cpu_tiny_and_run_dir`: CPU tiny checkpoint +
  normalized examples JSON, output JSON schema/counts/acc range/tokenizer hash,
  `--run-dir` resolves `best.pt`, missing run dir errors.

## Changes and new flags

### 1. `src/match_configs.py` (`--out-tex`)
- New `--out-tex PATH` (default `results/matching.tex`; `--provisional` default
  `results/matching_PROVISIONAL.tex`).
- `render_latex(payload)` writes a booktabs table with exactly 7 columns:
  attention, `n\_kv/rank`, `d\_r`, inner dim, total params, active params,
  KV cache elements/token/layer, with header comment `% vocab size used: ...`
  (plus status/target/inner-step comments).

### 2. Data adapter for FineWeb-Edu `sample-100BT`
- `src/prepare_data.py`:
  - `--config` alias for `--dataset-config`; `--text-field` (default `text`)
    used by `_extract_document`/`iter_documents`/`prepare_dataset`.
  - `--skip-docs N` starts the stream at original document index N (HF
    `stream.skip(N)` or equivalent), so chunk N+1 does not tokenize/store
    earlier documents.
  - `--val-from DIR|manifest.json` copies the first chunk's validation shard
    (`val.bin`, sha verified) and records `val_fixed=true`; later chunks exclude
    doc-hash validation docs from train without extending the val shard.
  - `--shard-range START:END` writes global shard names `train_START.bin`...
    and caps the chunk to `(END-START)*shard_tokens`; overshooting raises.
  - `--max-tokens` stops at N tokens and writes the manifest; default lowered
    from 2.6B to **1.3B tokens** (`≈2.6 GB` uint16) so one prepared chunk is
    the bounded Drive/local unit.
  - Manifest now records optional `document_offset` (start offset),
    `text_field`, `val_fixed`, `val_hash_rate`, `shard_range` in addition to
    existing `dataset`, `dataset_config`, `split`, `tokenizer_hash`, shards/val
    and `resume_state.docs_seen` (end offset). These fields participate in
    `compute_manifest_hash` and are validated when present (old manifests
    remain readable). Doc-hash validation docs are now excluded from train
    even after the val target is reached (disjoint fix).
- `src/sharded_data.py`:
  - New `ChunkedBatchLoader(manifests, context_length, micro_batch, grad_accum,
    seed)`: ordered chunk list, global windows = chunk0 windows then chunk1...
    with deterministic epoch permutation without replacement, fixed validation
    shard from chunk 0 (all chunks must match tokens/sha256), doc offsets must
    be ordered/contiguous, compatibility check on dtype/vocab/eos/tokenizer_hash/
    dataset/dataset_config/split/text_field/val_hash_rate, exact
    `state_dict`/`load_state_dict` (combined `manifest_hash`, `chunk_hashes`,
    epoch/offset/counters, seed/config checks).
- `src/train.py`: `--data-manifests path1,path2,...` selects
  `ChunkedBatchLoader` (combined manifest hash stored in checkpoints/summary);
  existing `--data-manifest` path unchanged.
- `scripts/train_tokenizer.py`: `--config` alias, `--text-field`,
  `--sample-size-mb` alias, and `--info-out PATH` to write tokenizer metadata
  including sha256 hash/dataset/config/sample size; vocab default remains 8192
  including EOS.

### 3. `scripts/eval_zero_shot.py`
- Self-contained HF `datasets` + `tokenizers` evaluation (no lm-eval):
  tasks `arc_easy` (allenai/ai2_arc ARC-Easy test), `hellaswag`
  (Rowan/hellaswag validation), `piqa` (piqa validation), `sciq`
  (allenai/sciq test); streaming load, `--limit` per task.
- Log-likelihood scoring of each choice continuation given the prompt context
  in padded right-padded batches; `acc` = argmax total logprob, `acc_norm` =
  argmax (total logprob / choice token count); `--batch-size`, `--max-length`,
  `--device cuda --precision fp16` (autocast fp16; CPU requires `--precision
  fp32`).
- Checkpoint from `--checkpoint` or `--run-dir` (`checkpoints/best.pt`, else
  latest checkpoint); tokenizer `--tokenizer-path` with vocab-size check and
  sha256 recorded.
- `--examples-json` offline normalized records for CPU testing.
- Output JSON per run (`--out` or `results/zero_shot_<run>.json`/
  `results/zero_shot.json`): checkpoint, tokenizer path/hash, config, device,
  precision, batch/max_length, per-task `n/acc/acc_norm/dataset/config/split/
  elapsed_s`, torch/python versions, timestamp.

## Exact Colab commands

Run from `/content/repo` on branch `stage6` (setup/install as in
`colab/run.ipynb`; do not reinstall torch):

```bash
git fetch --all --tags && git checkout stage6 && git pull --ff-only origin stage6 || true
pip install -q -r requirements-colab.txt   # datasets/tokenizers already used by our scripts
python -m pytest -q tests/test_golden.py tests/test_stage6.py -x

# 1. LaTeX matching table (default out-tex is results/matching.tex)
python -m src.match_configs --out-tex results/matching.tex

# 2a. Fresh tokenizer on sample-100BT (300 MB sample; records tokenizer hash)
python scripts/train_tokenizer.py \
  --dataset HuggingFaceFW/fineweb-edu --config sample-100BT --text-field text \
  --sample-size-mb 300 --vocab-size 8192 \
  --out artifacts/tokenizer.json \
  --info-out artifacts/tokenizer_info.json

# 2b. Prepare chunk 0 (<=1.3B train tokens, fixed val shard) on local disk first
python -m src.prepare_data \
  --dataset HuggingFaceFW/fineweb-edu --config sample-100BT --text-field text \
  --tokenizer hf --tokenizer-path artifacts/tokenizer.json --vocab-size 8192 \
  --out-dir /content/chunks/chunk_000 --skip-docs 0 --max-tokens 1300000000 \
  --val-tokens 10000000 --shard-tokens 100000000 --val-hash-rate 0.01 \
  --shard-range 0:14
# chunk 1: start at chunk 0's end offset (manifest resume_state.docs_seen),
# reuse chunk 0's fixed validation shard, continue global shard numbering
OFF=$(python -c "import json;print(json.load(open('/content/chunks/chunk_000/manifest.json'))['resume_state']['docs_seen'])")
python -m src.prepare_data \
  --dataset HuggingFaceFW/fineweb-edu --config sample-100BT --text-field text \
  --tokenizer hf --tokenizer-path artifacts/tokenizer.json --vocab-size 8192 \
  --out-dir /content/chunks/chunk_001 --skip-docs "$OFF" --max-tokens 1300000000 \
  --val-tokens 0 --val-from /content/chunks/chunk_000 \
  --shard-tokens 100000000 --val-hash-rate 0.01 --shard-range 14:27
# repeat for further chunks with next offset and next shard-range; copy only the
# active chunk(s) to Drive if you need them there (manifest records dataset,
# config, document_offset, text_field, tokenizer_hash). Example copy:
python -m src.sharded_data copy \
  --manifest /content/chunks/chunk_000/manifest.json \
  --src /content/chunks/chunk_000 --dst /content/work/chunk_000

# 2c. Train over the ordered chunk list (exact resume/state restore)
python -m src.train --data-manifests /content/work/chunk_000/manifest.json,/content/work/chunk_001/manifest.json \
  ... (same model/optimizer flags as main runs)

# 3. Zero-shot eval on T4 fp16 for each completed run (writes one JSON per run)
python scripts/eval_zero_shot.py \
  --run-dir /content/drive/MyDrive/our_llm/runs/moe_gqa_gqa2_mla224_s123 \
  --tokenizer-path /content/artifacts/tokenizer.json \
  --tasks arc_easy,hellaswag,piqa,sciq --device cuda --precision fp16 \
  --batch-size 16 \
  --out /content/drive/MyDrive/our_llm/results/zero_shot_moe_gqa_gqa2_mla224_s123.json
```

## Verified here (CPU, synthetic/offline)

- Full pytest suite 255 passed; golden logits unchanged.
- All new flags parse and work on synthetic tokenizer/documents: `--config`,
  `--text-field`, `--skip-docs`, `--val-from`, `--shard-range`,
  `--data-manifests`, `--out-tex`, tokenizer `--sample-size-mb`/`--info-out`.
- Chunk resume after simulated disconnect, chunk boundary token continuity,
  fixed validation shard equality, manifest consistency errors, loader order/
  no-replacement/exact state restore, and a tiny CPU train over two chunks.
- Zero-shot normalizers, batched scoring equality, acc/acc_norm math, JSON
  output and `--run-dir` resolution on a tiny random CPU checkpoint.

## Could not be verified without GPU/network

- Real FineWeb-Edu `sample-100BT` streaming and 1.3B-token chunk preparation
  (network + ~2.6 GB/chunk disk); synthetic docs verify the adapter logic.
- Fresh 300 MB tokenizer training on `sample-100BT` and its resulting vocab/
  hash (only tiny local text-file training was run).
- Downloading real ARC-Easy/HellaSwag/PIQA/SciQ splits and running the full
  zero-shot evaluation; only tiny offline examples were verified.
- T4 fp16 autocast evaluation speed/peak memory and actual zero-shot accuracy
  numbers for our trained 133.7M checkpoints.
- Golden/logits unaffected by design; full suite confirms it on CPU.