# PLAN — Modernize the mini-GPT: RoPE, GQA/MLA, MoE

Status: phases 0-5 implemented on 2026-12-06 (MLA included); phase 6 tables/docs
updated as runs land. `results/summary.md` holds the comparisons.

Decisions taken: GQA first (MLA later), PyTorch model only (pure-Python demo untouched),
small 1000-merge tokenizer for experiments. GQA is now the default attention
(4 query heads / 2 KV heads); MHA remains available for baseline comparisons.
Results: `results/summary.md`.

## 1. Goal

Turn the book-style GPT (learned/sinusoidal positional encoding + plain MHA + dense FFN)
into a config-switchable modern stack:

- positional encoding: learned/sinusoidal -> **RoPE** (rotary, applied inside attention)
- attention: MHA -> **GQA** (grouped-query) and optionally **MLA** (multi-head latent attention)
- feed-forward: dense -> **MoE** (sparse mixture of experts with load-balancing loss)

Each change must be proven, not just written: unit tests + equivalence tests against the
baseline + a tiny training comparison (loss, params, KV-cache size, tokens/s).

## 2. Verified baseline (what we start from)

- Python 3.14.4, torch 2.14.1+cu130, **CPU only**, `make test` -> 53 passed.
- `src/attentions/multi_head_attention.py` runs demo code at import time referencing an
  undefined `batch` -> `import LLM_arch.llm_class` raises `NameError` (confirmed).
  The model package cannot be imported today.
- `src/LLM_arch/llm_class.py` is a skeleton: `DummyGPTModel` (pos_emb is learned),
  `TransformerBlock` wired to `MultiHeadAttention`, dense `FeedForward`, GPT-2 124M cfg.
- No training loop; `main.py` only runs the pure-Python tokenize -> batches -> embedding demo.
- Tokenizer cache at repo root has **14,970 merges / 15,226 vocab**, trained on ~150 KB.
  `data/` now holds `dd.txt` + `gg` (~882 KB). The cache is stale relative to the data.
- `find_data_files()` ignores `DATA_EXTENSIONS` and reads every file in `data/`.
- `Tokenizer.encode()` is O(num_merges) full passes over all words; 15k merges on 882 KB
  is slow. Cache encoded token ids before training.

## 3. Design principles

1. **One attention class, config-switchable.** `n_kv_heads == n_heads` -> MHA;
   `n_kv_heads < n_heads` -> GQA; `n_kv_heads == 1` -> MQA. No duplicated classes.
2. **RoPE lives in attention**, not at the model input. With RoPE the model adds no
   positional embedding; the learned-embedding path stays only for the baseline config.
3. **MoE is a drop-in replacement for the FFN** in `TransformerBlock`, with the router's
   auxiliary loss surfaced to the training loop.
4. **Baseline first.** Build the training/eval harness against MHA + learned PE and record
   numbers before swapping anything, otherwise "improvements" are unmeasurable.
5. **Every algorithm gets an equivalence test** where one exists (GQA(m=n) == MHA,
   MoE(1 expert, top-1) == dense FFN, RoPE at pos 0 == identity, relative-distance property).

## 4. Target layout

```
src/LLM_arch/
  __init__.py
  config.py        # GPTConfig dataclass + from_dict + param_count()
  rope.py          # RotaryEmbedding (cos/sin cache), apply_rotary_pos_emb()
  attention.py     # Attention(n_heads, n_kv_heads, attn_impl=mha|gqa|mla) + KV cache
  moe.py           # Router, MoE layer, load_balancing_loss()
  model.py         # GPTModel, TransformerBlock, LayerNorm, GELU, FeedForward
src/train.py       # tiny training/eval CLI, metrics JSON, checkpoints
tests/test_rope.py
tests/test_attention.py
tests/test_moe.py
tests/test_model.py
tests/test_train.py
```

Legacy `src/attentions/` demos stay as learning artifacts; their module-level code moves
under `if __name__ == "__main__":` or into the notebooks so imports are safe.

## 5. Phases

### Phase 0 — Unbreak + config (small)

- Wrap module-level demo code in `src/attentions/*.py` behind `if __name__ == "__main__":`.
- Add `src/attentions/__init__.py` and `src/LLM_arch/__init__.py`.
- Fix/replace `llm_class.py` imports; introduce `GPTConfig` dataclass with:
  `vocab_size, context_length, emb_dim, n_heads, n_kv_heads, n_layers, drop_rate,`
  `qkv_bias, pos_encoding ("learned"|"rope"), rope_base, attn_impl ("mha"|"gqa"|"mla"),`
  `n_experts, top_k, aux_loss_coef, capacity_factor, expert_inner_dim`.
- `param_count(model)` helper (total and active).

Acceptance: `python -c "import LLM_arch.model"` works; existing 53 tests still pass.

### Phase 1 — Training/eval harness + baseline (medium)

- `src/train.py`: load tokenizer cache, encode corpus once and **cache ids to `.npy`**,
  90/10 split, random batches, AdamW + cosine schedule + grad clip, periodic eval,
  log config + metrics JSON, save checkpoint.
- Baseline config (CPU-sized): vocab 15226, ctx 256, emb 256, 4 layers, 8 heads,
  8 KV heads (MHA), dense FFN, learned PE, dropout 0.1.
- CLI: `--steps`, `--seed`, `--out`, `--attn`, `--pos`, `--moe`, `--n-experts`, `--top-k`.

Acceptance: baseline trains 300-500 steps on CPU, val loss clearly decreases, metrics JSON
written. This is the comparison anchor.

### Phase 2 — RoPE (medium)

- `rope.py`: `inv_freq = 1 / base**(2i/d_head)`; precompute `cos/sin` up to `max_seq_len`;
  `rotate_half(x) = cat(-x[..., d/2:], x[..., :d/2])`;
  `x_rot = x*cos + rotate_half(x)*sin`. Support a position offset for KV-cache decoding.
- Apply to q and k **after** head split, **before** scores (per head, per position).
- `GPTModel` skips `pos_emb` when `pos_encoding == "rope"`.
- Tests: identity at position 0; norm preserved; `dot(rope(q,m), rope(k,n))` depends only
  on `m - n`; parity with a reference implementation; offset == slice equivalence.

Acceptance: rope model trains; no positional parameters; tests green.

### Phase 3 — GQA (medium)

- `Attention`: `W_query: d_in -> n_heads*head_dim`, `W_key/W_value:
  d_in -> n_kv_heads*head_dim`; `group_size = n_heads // n_kv_heads`; expand KV with
  `repeat_interleave(dim=1)` (explicit/educational) or SDPA `enable_gqa=True`.
- Apply RoPE to k before expansion, then expand.
- Add optional inference `KVCache` (preallocated per layer) to measure the memory win.
- Tests: `n_kv_heads=n_heads` reproduces MHA bit-for-bit with copied weights;
  `n_kv_heads=1` = MQA; output shapes; KV-cache bytes scale linearly with `n_kv_heads`.

Acceptance: GQA trains; KV cache size and param drop reported vs MHA.

### Phase 4 — MoE (medium-large)

- `moe.py`: router `Linear(emb_dim, n_experts)`; top-k gating with softmax over selected
  logits; per-token dispatch to expert FFNs (simple Python loop first, vectorize later);
  weighted combine; **aux loss** = `n_experts * sum_i (f_i * P_i)` (Switch-style),
  optionally router z-loss. `capacity_factor` / token dropping OFF in v1.
- `TransformerBlock` uses `MoE` instead of `FeedForward` when `n_experts > 1`;
  model aggregates and returns `aux_loss`; `train.py` adds `aux_loss_coef * aux_loss`.
- Tests: 1 expert + top-1 == dense FFN (same weights); gate probs sum to 1;
  uniform routing -> aux loss ~1.0 and balanced routing lowers it; every token assigned;
  active vs total params reported.

Acceptance: MoE tiny model trains; aux loss logged and stable (no expert collapse).

### Phase 5 — MLA (stretch, optional)

- DeepSeek-V2-style latent attention: `W_dkv: d -> kv_lora_rank`, up-projections to
  K/V (`W_uk`, `W_uv`), **decoupled RoPE** (`qk_rope_head_dim` for the positional part),
  optional low-rank queries (`W_dq`, `W_uq`). Cache only `c_kv` + `k_pe`.
- Behind `attn_impl="mla"`; reference implementation test + cache-size/shape tests.
- Keep it separate from the mainline; report quality vs GQA at equal params.

Acceptance: forward + short training smoke test; documented tradeoffs.

### Phase 6 — Comparison + docs (small)

- Run matrix at 2 fixed seeds: `{mha, gqa} x {learned, rope} x {dense, moe}`.
- Table: val loss, total/active params, tokens/s, KV-cache bytes @ ctx, peak RSS.
- Update `README.md`, `AGENT.md`, `todo.txt`; add `make train` / `make compare`.
- Save raw metrics under `results/` (JSON) so numbers are reproducible.

## 6. Build order

Phase 0 -> 1 -> 2 -> 3 -> 4 -> (5) -> 6.

RoPE before GQA because both touch q/k (avoid two rewrites of the same lines).
GQA before MoE because MoE is orthogonal to attention and can land on a stable GQA model.

## 7. Risks / gotchas

- **Tokenizer speed**: encoding runs one full pass per merge. Cache token ids once to
  `.npy`; never re-encode per training run.
- **Stale vocab cache**: 15,226 vocab trained on ~150 KB, data is ~882 KB. Decide whether
  to retrain (see §8) before Phase 1, because vocab size changes the model config.
- **Two corpus files** `dd.txt` and `gg` are nearly identical in size; check for duplicates
  before treating them as separate documents.
- **Comparisons are noisy** on 440 KB: fixed seeds, held-out split, 2 seeds, identical
  step budget. Tiny models overfit fast; watch val loss, not train loss.
- **MoE on CPU**: Python dispatch is slow; start with small `n_experts` (4) and `top_k` 2.
- **Param target**: the "13.37M" note is GPT-2 small with vocab 50,257. With our 15,226
  vocab the same dims yield fewer params; recompute, don't chase the number.
- **Torch 2.14 has SDPA + `enable_gqa`**, but the manual path keeps the math explicit and
  testable; use SDPA only after the explicit version passes equivalence tests.

## 8. Open decisions (needed before Phase 1)

1. **GQA vs MLA vs both**: recommend GQA now (simple, tests cleanly, real KV-cache win),
   MLA as Phase 5 stretch. Both is fine if you want the full modern stack.
2. **Scope**: PyTorch model only (recommended), leaving the pure-Python
   tokenizer/dataloader/embedding demo untouched. Or also port RoPE into the pure-Python
   `embedding.py` path for pedagogy.
3. **Vocab**: retrain the tokenizer on `dd.txt` with a smaller merge budget (e.g. ratio
   100-200 -> ~5-8k vocab) for fast experiments, or keep the 15,226 cache. Recommend
   retraining a small vocab for the training harness; keep the big cache for the demo.
4. **Scale**: CPU tiny model (ctx 256, emb 256, 4 layers) as above, or larger/GPU later.
5. **MoE v1**: simple top-k + aux loss, no capacity factor/token dropping (recommended).

## 9. Definition of done

- `import LLM_arch.model` works; test suite (existing + new) green.
- Baseline + each variant trains and logs real metrics (no fabricated numbers).
- Comparison table produced from those runs.
- README/AGENT.md document RoPE, GQA, MoE (and MLA if built) with shapes and equations.