# Stage 2 report

Branch: `stage2` created from `stage1`. Scope implemented: Stage 2 follow-ups (a, b, c) and items 1–6 of `todo.txt`: tokenizer trainer + benchmark, `prepare_data`/`data_format`, `sharded_data`, synthetic tests, final matching table at vocab 8192, Colab CPU cells. No AMP, KV cache, MoE dispatch, notebook, or training-loop data integration was added.

## Commits

```
f07d6b5 Require explicit --n-kv-heads for CLI GQA
484e50e Default matching vocab to 8192 and require provisional for others
f9018c7 Add HF byte-level tokenizer trainer and repo encoder benchmark
922d4cc Add resumable uint16 shard preparation and manifest format
dcfdc73 Add memmapped sharded loader with deterministic windows and exact resume
681eb53 Regenerate uv.lock and pin HF tokenizers 0.x for Stage 2 deps
a02469c Add Colab data-prep cells, CLI clean-exit wrapper and Stage 2 docs
```

## 1. Test results

Environment: `/tmp/tw_venv` (not the repo `.venv`), Python 3.14.4, torch 2.16.0+cpu, pytest 9.2.0, NumPy 2.5.5, tokenizers 0.23.3, datasets 5.2.0, pyarrow 26.0.1. CPU only, no GPU.

Baseline before changes: `127 passed in 24.57s`.

Final run:

```
/tmp/tw_venv/bin/python -m pytest -q
```

Result: **`155 passed in 19.86s`** (no failures, no skips). That is 127 existing + 28 new tests: `tests/test_hf_tokenizer.py` (7), `tests/test_prepare_data.py` (12), `tests/test_sharded_data.py` (8), plus 1 in `tests/test_param_matching.py`.

New tests cover: exact vocab/EOS tokenizer training and round-trip, tokenizer script + benchmark JSON, repo rank-priority encoder equals legacy encoder and HF ids; EOS once per document, validation doc-id-hash disjointness, uint16 vs uint32 dtype and uint16 rejection for vocab > 65535, idempotent second run, kill after first shard then resume == uninterrupted run (shard bytes/hashes, val shard, token streams equal), larger `--max-tokens` append leaves old train shards and validation shard byte-identical, corrupted shard and manifest mismatch detection, memmap window counts/no cross-shard windows, sampler determinism/no duplicate epoch windows, loader state restore gives identical next K batches including epoch rollover, state validation rejects wrong manifest/seed/context/micro-batch, fixed validation batches, `copy_shards_local` sha256 verification and corrupt-copy rejection, CLI `verify`/`copy`, and prepared manifest -> `ShardedBatchLoader` integration.

## 2. Follow-ups from Stage 1

- **a) GQA explicit `--n-kv-heads`:** `src/train.py:build_config` now raises `--attn gqa requires an explicit --n-kv-heads ...` when omitted. `GPTConfig` itself still derives `max(1, n_heads // 4)` for API-created default configs. Updated `tests/test_mla.py`, `tests/test_rmsnorm.py`, README, AGENT, Makefile (`make train` passes `--attn gqa --n-kv-heads 3`).
- **b) `uv lock`:** ran successfully after adding Stage 2 deps (`datasets>=2.18`, `tokenizers>=0.19,<1.0`) and relaxing `numpy>=2.5.4` to `numpy>=1.26` (the old numpy floor required Python >=3.12 and blocked resolution for `requires-python >=3.10`). `uv.lock` regenerated; `uv lock --check` resolves 78 packages. No `uv sync` was run.
- **c) Matching default 8192:** `src/match_configs.py` default is now `--vocab-size 8192` (total including EOS at id 8191); non-default vocab values require `--provisional` (`SystemExit` otherwise); non-provisional outputs are `results/matching.{json,md}`. Tests/docs updated.

## 3. Item 1 — tokenizer trainer and benchmark

`src/hf_tokenizer.py` + `scripts/train_tokenizer.py`: byte-level BPE via HF `tokenizers`, default 300 MB stream from `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, split `train`. Dataset names were verified live with `datasets.get_dataset_config_names` and a streaming read (fields include `text`, `id`, `url`). Total vocab is exactly `--vocab-size` (default 8192) **including** one EOS special token `<|endoftext|>` at id **8191** (8191 BPE ids: 256 byte symbols + 7935 merges, plus EOS). The script refuses to save if the trainer produces anything other than the exact count, writes `tokenizer.json` atomically, prints its sha256 and train+stream timing. `--text-file` exists for local smoke/tests.

`src/tokenizer.py` adds `encode_fast`/`encode_batch_fast` (rank-priority BPE with word cache) without changing existing `encode` behavior. `src/bench_tokenizer.py` converts an HF byte-level tokenizer's merges to canonical repo ids (`repo_tokenizer_from_hf`), checks equality with HF ids, and benchmarks both on the same sample. The legacy `encode` is retained but cannot process 10 MB reasonably, so it is measured separately on a 400-char slice.

Real runs (network available):

- **Tokenizer smoke (10 MB, vocab 8192):** command `python scripts/train_tokenizer.py --sample-mb 10 --vocab-size 8192 --out /tmp/stage2_smoke/tokenizer.json`. Produced a valid tokenizer (`len(vocab)=8192`, BPE vocab 8191, EOS id 8191, sha256 `3b0ad94c55475d1b20e0b0df1444e51d884617de15edb1477070f9735167f238`). The shell call hit the 600 s timeout during HF streaming-generator cleanup after the file had been saved; I then added a flush+`os._exit` CLI wrapper (see "Not done / environment notes") and verified later CLIs exit cleanly. **The default 300 MB training was not run.**
- **Tokenizer benchmark (same 10 MB FineWeb-Edu sample):**

| Encoder | Sample | Tokens | Seconds | Tokens/s | Chars/s |
|---|---|---:|---:|---:|---:|
| HF `encode_batch` | 10,013,968 bytes / 9,979,392 chars / 2006 docs | 2,553,815 | 3.3440 | 763,697.2 | 2,984,254.3 |
| repo `encode_batch_fast` (rank-priority) | same sample | 2,553,815 | 5.2331 | 488,013.0 | 1,906,979.6 |
| repo legacy `encode` (naive) | 400 chars (measured slice) | 105 | 0.2626 | 399.9 | 1,523.5 |

Repo ids mapped to HF ids matched on the 512-char probe (`repo_matches_hf=True`), and total token counts matched on the full sample. Legacy naive extrapolates to 6,550.5 s (~1.82 h) for 10 MB; it was **not** run on 10 MB.

## 4. Item 2 — `src/prepare_data.py` + `src/data_format.py`

Implements: streaming documents, EOS appended after every document, deterministic train/val assignment via SHA-1 of doc id (`sha1(doc_id) % 10000 < val_ratio*10000`, default 1%, until `--val-tokens` reached, never same doc in both), uint16 little-endian when vocab <= 65535 (auto selects uint32 above; explicit uint16 raises above 65535), shard and manifest writes via temp + fsync + `os.replace`, manifest with format version, dtype, vocab/EOS, tokenizer hash, dataset, seed, token counts, per-shard `{path,tokens,bytes,sha256}`, `val_shard`, status, resume state (`docs_seen`, `last_doc_id`, counts), timestamps. Manifest validation and data-identity hash are in `data_format.py`.

Resume/append behavior: a run resumes from the last compatible manifest after verifying every existing shard, skips committed docs in the stream, and commits at completed shard boundaries plus the final partial shard; a kill after shard 1 + resume reproduces an uninterrupted run byte-for-byte (tested). Re-running with a larger `--max-tokens` keeps existing train shards and the validation shard byte-identical and appends new train shards (tested). Re-running a completed compatible manifest with an equal/smaller target is a no-op. Manifest compatibility mismatches and corrupted/missing shards raise. Extra optional flags: `--val-hash-rate`, `--doc-batch`; `--num-proc` is accepted but currently ignored (single process; batched HF encode uses `--doc-batch`). `repo-bpe` and `tiktoken` adapters exist; only `hf` was tested.

Real smoke (vocab 8192 tokenizer above):

```
python -m src.prepare_data --out-dir /tmp/stage2_smoke/data8192 \
  --tokenizer hf --tokenizer-path /tmp/stage2_smoke/tokenizer.json \
  --vocab-size 8192 --eos-token-id 8191 --max-tokens 1300000000 \
  --val-tokens 10000000 --limit-docs 1000 --doc-batch 256
```

Measured: **1,000 docs → 1,248,997 tokens** (1,238,564 train in `train_0000.bin`, 10,433 val in `val.bin`) in **56.94 s = 21,934.6 tokens/s wall**; shell real time 57.30 s, process user CPU 14.19 s + sys 2.90 s. Time is dominated by cold-start dataset streaming/network; encoding itself is much faster (benchmark above). Output was `dtype=uint16`, `vocab_size=8192`, `eos_token_id=8191`, status `in_progress` because `--limit-docs` is a smoke limit. A second smoke with the 512-vocab tiny tokenizer processed 1,000 docs → 2,439,125 tokens in 57.65 s (42,307 tokens/s wall).

## 5. Item 3 — `src/sharded_data.py`

- `ShardManifest.from_file` reads/validates the manifest and verifies every shard (and val shard) exists, has manifest byte size and matching sha256.
- `MMapShards` uses read-only `np.memmap` with manifest dtype; `window_counts` uses `floor((tokens - 1) / context_length)`; `get_window` enforces no window crosses a shard boundary.
- `WindowSampler(total_windows, seed, epoch)` uses `np.random.Generator(np.random.PCG64(seed + epoch)).permutation(total_windows)`.
- `ShardedBatchLoader(manifest, context_length, micro_batch, grad_accum, seed)` yields deterministic no-replacement windows in epoch permutations (`grad_accum` micro-batches of shape `(micro_batch, context_length)` per optimizer step), wraps epochs deterministically and supports a step straddling an epoch boundary. `state_dict()` includes `epoch`, `epoch_offset`, `cursor_steps`, `windows_consumed`, `data_seed`, `manifest_hash`, `context_length`, `micro_batch`, `grad_accum`, `total_windows`; `load_state_dict()` validates manifest hash/seed/context/micro-batch/grad-accum/total windows and restores exact next K batches (tested including rollover). Validation batches are the fixed ordered prefix of the val shard (`next_val_batch` + `reset_val`; deterministic across loaders and repeated after reset).
- `copy_shards_local(manifest, src_dir, dst_dir)` streams every shard to a temp file, checks byte size and sha256 before atomic replace, copies the manifest, and raises without leaving a corrupt destination. CLI: `python -m src.sharded_data verify --manifest ...` and `copy --manifest ... --src ... --dst ...` (copy re-verifies at the destination).

## 6. Item 5 — Final matching table at vocab 8192 (not provisional)

Command: `/tmp/tw_venv/bin/python -m src.match_configs --strict` → `results/matching.json`, `results/matching.md` (gitignored). Status FINAL, 18 rows, all within 0.5% tolerance. Real `GPTModel` instances on meta device; RMSNorm, dropout 0, rope, untied embeddings, target 133,700,000.

| model | variant | preset | n_kv | kv_rank | rope | inner | total params | active params | 6x active FLOPs | cache/tok/layer | diff | diff % | within 0.5% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dense | mha | mha_ref | 12 | -- | -- | 2216 | 133,719,240 | 133,719,240 | 802,315,440 | 1536 | +19,240 | +0.0144 | True |
| dense | gqa | gqa1_mla96 | 1 | -- | -- | 2920 | 133,734,024 | 133,734,024 | 802,404,144 | 128 | +34,024 | +0.0254 | True |
| dense | gqa | gqa2_mla224 | 2 | -- | -- | 2856 | 133,732,680 | 133,732,680 | 802,396,080 | 256 | +32,680 | +0.0244 | True |
| dense | gqa | gqa3_mla352 | 3 | -- | -- | 2792 | 133,731,336 | 133,731,336 | 802,388,016 | 384 | +31,336 | +0.0234 | True |
| dense | gqa | gqa6_mla736 | 6 | -- | -- | 2600 | 133,727,304 | 133,727,304 | 802,363,824 | 768 | +27,304 | +0.0204 | True |
| dense | mla | gqa1_mla96 | -- | 96 | 32 | 3064 | 133,737,048 | 133,737,048 | 802,422,288 | 128 | +37,048 | +0.0277 | True |
| dense | mla | gqa2_mla224 | -- | 224 | 32 | 2936 | 133,734,360 | 133,734,360 | 802,406,160 | 256 | +34,360 | +0.0257 | True |
| dense | mla | gqa3_mla352 | -- | 352 | 32 | 2808 | 133,731,672 | 133,731,672 | 802,390,032 | 384 | +31,672 | +0.0237 | True |
| dense | mla | gqa6_mla736 | -- | 736 | 32 | 2424 | 133,723,608 | 133,723,608 | 802,341,648 | 768 | +23,608 | +0.0177 | True |
| moe | mha | mha_ref | 12 | -- | -- | 552 | 133,573,920 | 97,907,856 | 587,447,136 | 1536 | -126,080 | -0.0943 | True |
| moe | gqa | gqa1_mla96 | 1 | -- | -- | 728 | 133,588,704 | 86,561,136 | 519,366,816 | 128 | -111,296 | -0.0832 | True |
| moe | gqa | gqa2_mla224 | 2 | -- | -- | 712 | 133,587,360 | 87,592,656 | 525,555,936 | 256 | -112,640 | -0.0842 | True |
| moe | gqa | gqa3_mla352 | 3 | -- | -- | 696 | 133,586,016 | 88,624,176 | 531,745,056 | 384 | -113,984 | -0.0853 | True |
| moe | gqa | gqa6_mla736 | 6 | -- | -- | 648 | 133,581,984 | 91,718,736 | 550,312,416 | 768 | -118,016 | -0.0883 | True |
| moe | mla | gqa1_mla96 | -- | 96 | 32 | 768 | 134,108,160 | 84,498,432 | 506,990,592 | 128 | +408,160 | +0.3053 | True |
| moe | mla | gqa2_mla224 | -- | 224 | 32 | 736 | 134,105,472 | 86,561,472 | 519,368,832 | 256 | +405,472 | +0.3033 | True |
| moe | mla | gqa3_mla352 | -- | 352 | 32 | 704 | 134,102,784 | 88,624,512 | 531,747,072 | 384 | +402,784 | +0.3013 | True |
| moe | mla | gqa6_mla736 | -- | 736 | 32 | 608 | 134,094,720 | 94,813,632 | 568,881,792 | 768 | +394,720 | +0.2952 | True |

Compared with Stage 1's provisional 8193 table, every row is exactly 1,536 params lower (2 * 768 * 1): inner dims and diffs shifted by that constant; all still within tolerance.

## 7. Item 6 — Colab CPU cells

`colab/prepare_data_cells.md` contains cells for: mount Drive + directories; clone repo/install `requirements-colab.txt` without touching torch (tokenizers pinned `<1.0`); train tokenizer on 300 MB into Drive; run `prepare_data --max-tokens 1300000000 --val-tokens 10000000` into Drive; rerun the same cell to resume after a disconnect; optional extend to 2.6B; verify shards on Drive; copy shards to `/content/data` with sha256 verification and re-verify. All cells are CPU-only (no GPU calls). Not executed on Colab.

## 8. Projected preparation hours (estimates — NOT measured on Colab/T4)

All base numbers measured on this 4-core WSL2 CPU box. Which rate applies on Colab CPU depends on HF streaming/network and Python overhead; treat the range as unverified.

| Basis (measured locally) | Rate (tokens/s) | 1.3B tokens | 2.6B tokens |
|---|---:|---:|---:|
| End-to-end `prepare_data` smoke wall (incl. cold-start streaming/network) | 21,935 | **16.46 h** | **32.93 h** |
| Smoke process CPU time (1,248,997 tok / 14.19 s user CPU, excludes network waits) | ~88,000 | ~4.1 h | ~8.2 h |
| HF `encode_batch` tokenization only (10 MB bench) | 763,697 | **0.47 h (28.4 min)** | **0.95 h (56.7 min)** |
| Repo rank-priority encode only (10 MB bench) | 488,013 | **0.74 h (44.4 min)** | **1.48 h (88.8 min)** |

These exclude Drive write latency, retries, and restart overhead; the tokenization-only rows exclude streaming/I/O and per-document Python loop overhead. A real Colab measurement is required before quoting them in the paper.

## 9. Example manifest (real 8192-tokenizer smoke, `--limit-docs 1000`)

This is the actual `/tmp/stage2_smoke/data8192/manifest.json`; partial because of the smoke doc limit and large targets.

```json
{
  "created_at": "2026-12-17T15:58:05+00:00",
  "dataset": "HuggingFaceFW/fineweb-edu",
  "dataset_config": "sample-10BT",
  "dtype": "uint16",
  "eos_token_id": 8191,
  "format_version": 1,
  "resume_state": {
    "docs_seen": 1000,
    "last_doc_id": "<urn:uuid:74a83813-c0ea-4a61-b8cd-08f3bc45f626>",
    "train_tokens": 1238564,
    "val_tokens": 10433
  },
  "seed": 123,
  "shard_tokens": 100000000,
  "shards": [
    {
      "bytes": 2477128,
      "path": "train_0000.bin",
      "sha256": "98f134a8699a6831374773876e54ad10ea747619d622776bc97c0f8171757db6",
      "tokens": 1238564
    }
  ],
  "split": "train",
  "status": "in_progress",
  "target_train_tokens": 1300000000,
  "target_val_tokens": 10000000,
  "tokenizer": "hf",
  "tokenizer_hash": "3b0ad94c55475d1b20e0b0df1444e51d884617de15edb1477070f9735167f238",
  "train_tokens": 1238564,
  "updated_at": "2026-12-17T15:59:02+00:00",
  "val_shard": {
    "bytes": 20866,
    "path": "val.bin",
    "sha256": "1db4c6d74f0add29012c124edb60ccd6ba8e1a44f5ba9aeeb105a4c55cadc7bb",
    "tokens": 10433
  },
  "val_tokens": 10433,
  "vocab_size": 8192
}
```

## 10. Changed behaviour / defaults

| Area | Before | Now |
|---|---|---|
| CLI `--attn gqa` without `--n-kv-heads` | silently derived `max(1, n_heads // 4)` | raises `ValueError` asking for explicit `--n-kv-heads`; `GPTConfig` API default still derives if None |
| Matching default vocab | 8193, provisional files | 8192 total incl EOS, FINAL `results/matching.{json,md}`; other vocab requires `--provisional` |
| Tokenizer decision D1 | open | HF byte-level BPE, default 300 MB FineWeb-Edu `sample-10BT`, total vocab exactly 8192 incl EOS `<|endoftext|>` at id **8191**; `scripts/train_tokenizer.py` prints sha256 |
| Dependencies | `numpy>=2.5.4`, no datasets/tokenizers in pyproject; `tokenizers>=0.19` in Colab file | `numpy>=1.26`, `datasets>=2.18`, `tokenizers>=0.19,<1.0` in pyproject; Colab file pins tokenizers <1.0; `uv.lock` regenerated |
| Repo tokenizer encoder | only legacy O(num_merges) `encode` | added `encode_fast` / `encode_batch_fast` rank-priority encoder (legacy unchanged) |
| New modules | absent | `src/hf_tokenizer.py`, `src/bench_tokenizer.py`, `src/data_format.py`, `src/prepare_data.py`, `src/sharded_data.py`, `scripts/train_tokenizer.py`, `colab/prepare_data_cells.md` |
| Prepare CLI defaults | absent | plan defaults (`--dataset HuggingFaceFW/fineweb-edu`, `--dataset-config sample-10BT`, `--out-dir /content/drive/MyDrive/our_llm/data`, `--max-tokens 2600000000`, `--val-tokens 10000000`, `--shard-tokens 100000000`, `--vocab-size 8192`, `--resume` on); extra `--val-hash-rate`, `--doc-batch` |
| CLI shutdown | normal interpreter shutdown | scripts using `datasets` flush stdout/stderr then `os._exit` to avoid a local streaming-generator cleanup hang |

Docs updated: `README.md`, `AGENT.md`; `STAGE1_REPORT.md` left as historical (its GQA default note is superseded here).

## 11. Not done / not verified / deviations

- Full default 300 MB tokenizer training was **not** run; only a 10 MB real smoke. Full 1.3B/2.6B `prepare_data` was **not** run; only `--limit-docs 1000` smokes.
- No Colab/T4 run. Colab Python/torch versions, CPU speed, streaming speed, Drive write latency and projected hours are **unverified**. All tests ran on local Python 3.14.4/torch 2.16 CPU; Python 3.10/3.11 runtime was not available (grammar parse check in existing `test_colab_compat` extended to `scripts/`).
- `train.py` is **not** wired to `ShardedBatchLoader`/`--data-manifest`/`--grad-accum` yet; item 3 implemented the loader module only per the task's items list. Training-stage integration belongs to a later stage.
- `--num-proc` is accepted but ignored (single process). `repo-bpe` and `tiktoken` adapters are implemented but not exercised on real data; tiktoken was not installed so its path is untested.
- `prepare_data` commits at completed shard boundaries and at the end; a kill mid-shard discards uncommitted buffered docs and re-encodes them from the last committed `docs_seen` on resume (correctness tested; progress loss up to a ~100M-token shard is a Colab-time consideration). `--overwrite` and `--no-resume` paths are implemented but not directly tested.
- On this machine the installed `datasets` streaming iterator can hang at interpreter shutdown (also produced an ignored-generator close warning); scripts now wrap the CLI with `flush + os._exit`. The real 10 MB tokenizer run saved its file and had to be stopped by the shell timeout after that cleanup hang, before the wrapper was added; the saved tokenizer was loaded and verified (vocab 8192/EOS 8191/sha256). Later real `prepare_data` and `bench_tokenizer` CLI runs exited 0 cleanly after the wrapper.
- `--resume` uses `datasets` `IterableDataset.skip(docs_seen)`; on a multi-million-document stream its remote skip cost on Colab is unverified.
- `todo.txt` was left uncommitted as the task file; pre-existing untracked `CODE_REVIEW.md`/`PLAN_COLAB.md` were not modified.

## 12. Open questions

1. Is EOS at id 8191 (last id) the preferred placement, or does the paper/analysis expect id 0 or another reserved id? The id is stored in every manifest and generated by `train_tokenizer.py`.
2. Is the `tokenizers>=0.19,<1.0` pin acceptable for the Colab environment (needed because 1.0.0 is a pre-release rework without `trainers`/`ByteLevel`)? Confirm the actual resolved tokenizers/datasets/pyarrow versions on Colab.
3. Should `prepare_data` checkpoint more frequently than completed 100M-token shards (e.g. periodic manifest + partial shard commit or smaller `--shard-tokens`) to reduce lost work on Colab disconnects?
4. Should `--num-proc` be implemented (e.g. multiprocessing encoding) for the 1.3B/2.6B runs, or is single-process batched encode fast enough?
5. Resuming by `docs_seen` relies on `dataset.skip`; if remote skip is slow on Colab, should resume store a dataset shard/file offset or last doc id and seek more efficiently?
6. On extension (1.3B → 2.6B) the validation shard and target are intentionally frozen to satisfy "do not change the validation shard"; confirm no later larger validation set is needed.