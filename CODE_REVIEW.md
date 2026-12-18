# Code review report — our-llm (mini-GPT, RoPE / MHA / GQA / MLA / MoE)

Scope note: this is a static, read-only review of the working tree. Per your instruction I did **not** run `uv` or any project/test/generation command, so §8 contains analytic counts derived from the code plus an explicit statement of what was not executed. All paths are relative to the repo root; line numbers refer to the current files. No repository files were modified; this report is the only file added.

## 0. Most important findings (read this first)

- **Normalization is LayerNorm, not RMSNorm.** `src/LLM_arch/layers.py:7-20` implements standard mean-centering LayerNorm with `eps=1e-5`, a learnable `scale` **and** a learnable `shift` (bias). There is no RMSNorm implementation anywhere in `src/` or `tests/`; the only mentions are a docstring note in `mla.py:27` ("no RMSNorm on c_kv") and `AGENT.md`.
- **No KV cache and no generation code exist.** There is no `generate()`/decoding function, no cache tensors, no cached-attention forward path. Only two accounting helpers exist (`cache_values_per_token()` in `attention.py:61-63` and `mla.py:107-109`, and `kv_cache_bytes()` in `model.py:170-180`). `position_offset` is plumbed into attention/RoPE for a future cache, but training always calls it with offset 0. Consequently §8b cannot be confirmed by running generation; it is purely an accounting formula.
- **No weight absorption.** `MultiHeadLatentAttention.forward` recomputes `k_nope = W_uk(W_dkv(x))`, `v = W_uv(W_dkv(x))` and `k_pe = W_k_rope(x)` at every step (`mla.py:119-147`); nothing caches a latent or absorbs `W_uk`/`W_uv` into the query/output projections.
- **Parameter counts for the requested configs:** MHA and GQA match your ~133.7M (dense) / ~133.3M (MoE) estimates, but **the MLA configs are ~117.7M dense and ~117.3M MoE — about 16M (12%) below target**, because `--expert-inner-dim 2768` is smaller than GQA's 3184 even though MLA attention is slightly *cheaper* than GQA at these dimensions. Details in §8.
- **KV-cache size is not equal across the three variants under the fixed config:** elements per token per layer are MHA **1536**, GQA (n_kv_heads=2) **256**, MLA **256**. MHA is 6× larger, and nothing in the code enforces or sweeps an equal-cache constraint.
- **`--n-experts 1 --top-k 1` does not instantiate MoE**; `is_moe` is `n_experts > 1` (`config.py:91-93`), so `TransformerBlock` uses the dense `FeedForward` (`model.py:51-59`): numerically a dense FFN with no router and no aux loss.
- **No streaming data path, no resume, no periodic checkpoints.** The full corpus is held as `list[int]`/NumPy/tensor in memory; checkpoints are written only once, at the end of training, and contain only `{config, model.state_dict()}` (`train.py:285-288`). There is no loader for checkpoints.
- **Tests:** 10 test files containing 105 `def test` functions (static count); they were **not executed** (§8d).

---

## 1. Repo overview

### Directory tree (top 2 levels, excluding `.git`, `.venv`)

```
.
├── AGENT.md, PLAN.md, README.md, SCALING_PLAN.md, todo.txt
├── Makefile, pyproject.toml, uv.lock, main.py, .gitignore
├── data/
│   └── dd.txt                         # 441,143 bytes, Project Gutenberg Frankenstein
├── src/
│   ├── LLM_arch/
│   │   ├── __init__.py                # exports GPTConfig, GPTModel, param helpers
│   │   ├── config.py                  # GPTConfig dataclass + validation
│   │   ├── layers.py                  # LayerNorm, GELU, FeedForward
│   │   ├── rope.py                    # RotaryEmbedding (cos/sin cache)
│   │   ├── attention.py               # Attention: MHA / GQA / MQA
│   │   ├── mla.py                     # MultiHeadLatentAttention
│   │   ├── moe.py                     # Router, load_balancing_loss, MoE
│   │   ├── model.py                   # TransformerBlock, GPTModel, param/KV helpers
│   │   ├── llm_class.py               # legacy book skeleton (unused duplicate)
│   │   └── LLM Architecture.ipynb
│   ├── attentions/                    # book-style demos + notebook
│   │   ├── __init__.py, causel_attention.py, multi_head_attention.py,
│   │   ├── self_attention.py, simplified_attention.py
│   │   └── Attention mechanism.ipynb
│   ├── compare.py                     # results/*.json -> table + results/summary.md
│   ├── corpus.py                      # txt/md/rst/pdf/docx/epub -> one text
│   ├── data_loader.py                 # pure-Python sliding-window dataset (demo only)
│   ├── embedding.py                   # pure-Python embedding + sinusoidal PE (demo only)
│   ├── tokenizer.py                   # pure-Python BPE tokenizer
│   └── train.py                       # training/eval CLI
└── tests/
    ├── conftest.py                    # single comment line only (no code)
    ├── test_attention.py, test_corpus.py, test_data_loader.py, test_embedding.py,
    ├── test_mla.py, test_model.py, test_moe.py, test_rope.py,
    └── test_tokenizer.py, test_train.py
```

### Purpose / entry points

| Path | Purpose / entry point |
|---|---|
| `main.py` | Classic pure-Python demo entry point (`python main.py`): read corpus → train BPE → sliding windows → embeddings. Uses `CONTEXT_WINDOW=4`, `OUTPUT_DIM=256`, etc. (`main.py:24-32,92-127`). It does **not** run the PyTorch model. |
| `src/train.py` | Main training/eval CLI (`uv run python src/train.py ...`, `make train`). Trains/loads tokenizer, caches ids, builds `GPTModel`, trains, evaluates, writes metrics JSON and optional checkpoint (`train.py:373-435`). |
| `src/compare.py` | Aggregates `results/*.json` into a table; writes `results/summary.md` (`compare.py:9-91`). |
| `src/corpus.py` | Document ingestion library; also a CLI (`python -m src.corpus data`) printing per-file character counts (`corpus.py:193-218`). |
| `src/LLM_arch/` | The actual model package used by `train.py` (`config.py`, `model.py`, `attention.py`, `mla.py`, `moe.py`, `layers.py`, `rope.py`). |
| `src/attentions/` | Learning/demo scripts; module-level demos are under `if __name__ == "__main__":` where present (`multi_head_attention.py:89`, `self_attention.py:72`, `simplified_attention.py:89`). `causel_attention.py` has module-level `inputs` tensor but no model execution; the typo in its filename is retained. |
| `src/LLM_arch/llm_class.py` | Superseded legacy skeleton (`DummyGPTModel`, duplicate `LayerNorm`/`GELU`/`FeedForward`/`TransformerBlock`, module-level 50,257-vocab `cfg`); not imported by the package. |
| `src/tokenizer.py`, `data_loader.py`, `embedding.py` | Pure-Python components used by `main.py` only; `train.py` uses its own BPE via `Tokenizer` but uses `get_batch`/`split_ids` rather than `data_loader.py`. |
| `Makefile` | Targets: `all` (`uv sync` + `python main.py`), `test` (`uv run pytest -q`), `train`, `compare`, `corpus` (`Makefile:1-17`). |
| `tests/` | Pytest suite; `pyproject.toml:27-28` sets `testpaths=["tests"]`, `pythonpath=["."]`. |

### Language / framework / dependencies

- Python `>=3.14` (`pyproject.toml:6`); PyTorch model plus pure-Python demo code.
- Runtime deps (`pyproject.toml:7-15`): `ebooklib>=0.21`, `numpy>=2.5.4`, `pypdf>=7.3.0`, `python-docx>=1.2.0`, `regex>=2026.7.19`, `torch>=2.14.1`, `tqdm>=4.70.0`; dev: `pytest>=9.1.1` (`pyproject.toml:23-26`). `[tool.uv] package = false` (`pyproject.toml:19-20`).
- `uv.lock` present. `.venv/` in this checkout contained no installed packages (only `_virtualenv.pth`/`_virtualenv.py`); I did not populate it.

---

## 2. Model architecture (exact details)

### Block structure — pre-norm, two residual branches

`TransformerBlock` (`src/LLM_arch/model.py:45-76`):

```python
shortcut = x
x = self.norm1(x)
x = self.att(x, position_offset)
x = self.drop_shortcut(x)
x = x + shortcut

shortcut = x
x = self.norm2(x)
x = self.ff(x)
x = self.drop_shortcut(x)
x = x + shortcut
```

- Pre-norm (normalization is inside the residual branch, added to shortcut). Order: norm → attention → dropout → add; norm → FFN/MoE → dropout → add (`model.py:64-76`). Final norm is applied once before `out_head` (`model.py:151-152`).
- One shared `nn.Dropout(cfg.drop_rate)` module is reused for both residual drops (`model.py:62`); default `drop_rate=0.1` (`config.py:25`, `train.py:345`).
- No layer scaling / residual `1/sqrt(2L)` init factor.

### Embeddings

- Input token embedding: `nn.Embedding(cfg.vocab_size, cfg.emb_dim)` (`model.py:86`).
- Output head: `nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)` (`model.py:107`). **Untied** — input embedding and output matrix are separate parameters.
- Default `vocab_size=1256` (`config.py:19`), which corresponds to 256 byte tokens + 1000 BPE merges (README:49-50, `main.py:103-105`). In `train.py`, `vocab_size = max(ids) + 1` (`train.py:385`), not `256 + len(map_replace)`.
- Positions: with `--pos rope` (default), no positional embedding is added at the input; RoPE is applied inside attention (`model.py:91-100`, `attention.py:78-79`, `mla.py:141-143`). With `--pos learned`, `nn.Embedding(context_length, emb_dim)` is added to token embeddings (`model.py:91-95,130-134`). No sinusoidal embedding in the PyTorch model; sinusoidal encoding exists only in the pure-Python demo (`src/embedding.py:9-30`, used by `main.py:85-88`).
- Input dropout applied after embedding addition (`model.py:101,136`).

### Normalization

- `src/LLM_arch/layers.py:7-20`: **LayerNorm**, not RMSNorm:
  - `eps = 1e-5`;
  - mean-centered: `mean = x.mean(-1)`; `var = x.var(-1, unbiased=False)`;
  - learnable `scale` initialized to ones and `shift` initialized to zeros (`layers.py:13-14`).
- Used as `norm1`, `norm2` per block and `final_norm` (`model.py:60-61,106,151`).

### FFN

- Dense FFN: two linear matrices with GELU between them, **biases enabled on both** (`layers.py:36-49`): `Linear(emb_dim, inner_dim)` → `GELU()` → `Linear(inner_dim, emb_dim)`. No SwiGLU/gating, no third matrix.
- Activation: tanh approximation of GELU (GPT-2 style) (`layers.py:23-33`).
- `inner_dim = inner_dim or 4 * emb_dim` (`layers.py:41`); the config/CLI default is `expert_inner_dim=3120` (`config.py:35`, `train.py:366`), overriding the `4*d` fallback.
- No dropout inside the FFN.

### Every linear layer (default verification dims: `d=768`, `H=12`, `head_dim=64`, `V=1256`)

| Layer (per block unless noted) | Shape | Bias |
|---|---|---|
| `tok_emb` | `Embedding(1256, 768)` | n/a (964,608 params) |
| `pos_emb` (only `--pos learned`) | `Embedding(context_length, 768)` | n/a |
| Attention `W_query` (MHA/GQA) | `Linear(768, 768)` | `qkv_bias` (default **False**) |
| Attention `W_key` (MHA/GQA) | `Linear(768, n_kv*64)` | `qkv_bias` (default False) |
| Attention `W_value` (MHA/GQA) | `Linear(768, n_kv*64)` | `qkv_bias` (default False) |
| Attention `out_proj` (MHA/GQA) | `Linear(768, 768)` | **always True** (768) (`attention.py:53`) |
| MLA `W_dkv` | `Linear(768, kv_lora_rank)` | `qkv_bias` (default False) |
| MLA `W_uk` | `Linear(kv_lora_rank, 12*d_nope)` | `qkv_bias` |
| MLA `W_uv` | `Linear(kv_lora_rank, 12*d_nope)` | `qkv_bias` |
| MLA `W_q_nope` | `Linear(768, 12*d_nope)` | `qkv_bias` |
| MLA `W_k_rope` | `Linear(768, qk_rope_head_dim)` | `qkv_bias` |
| MLA `W_q_rope` | `Linear(768, 12*qk_rope_head_dim)` | `qkv_bias` |
| MLA `out_proj` | `Linear(12*v_head_dim, 768)` | **always True** (768) (`mla.py:99`) |
| Dense FFN `net[0]` | `Linear(768, inner)` | **always True** (inner) |
| Dense FFN `net[2]` | `Linear(inner, 768)` | **always True** (768) |
| MoE router `gate` | `Linear(768, n_experts)` | **bias=False** (`moe.py:29`) |
| MoE expert `net[0]`, `net[2]` | same as dense FFN | **always True** |
| `final_norm` | `LayerNorm(768)` (scale + shift) | n/a (1,536 params) |
| `out_head` (not per block) | `Linear(768, 1256)` | **bias=False** (`model.py:107`) |

Init: all `nn.Linear` weights ~ `N(0, 0.02)`, linear biases zero; all `nn.Embedding` weights ~ `N(0, 0.02)` (`model.py:112-119`). The same init is applied to every variant.

---

## 3. Attention variants

### Projection matrices and shapes

Default verification setup: `d=768`, `H=12`, `head_dim=64`, `qk_rope_head_dim=32`, MLA `kv_lora_rank=224`, GQA `n_kv_heads=2`, `qkv_bias=False`.

| Variant | Module / shape | Parameters | Notes |
|---|---|---|---|
| MHA | `W_query: 768→768`; `W_key: 768→768`; `W_value: 768→768`; `out_proj: 768→768 (+bias)` (`attention.py:50-53`) | 2,360,064 | `n_kv_heads == n_heads` |
| GQA (n_kv=2) | `W_query: 768→768`; `W_key: 768→128`; `W_value: 768→128`; `out_proj: 768→768 (+bias)` (`attention.py:50-53`) | 1,377,024 | `W_key`/`W_value` output `n_kv_heads*head_dim = 128` |
| MLA | `W_dkv: 768→224`; `W_uk: 224→384`; `W_uv: 224→384`; `W_q_nope: 768→384`; `W_k_rope: 768→32`; `W_q_rope: 768→384`; `out_proj: 384→768 (+bias)` (`mla.py:87-99`) | 1,254,144 | `d_nope = 64 - 32 = 32`; `v_head_dim = 32` |

The `Attention` class is shared by MHA and GQA (`attention.py:18-59`); MLA is a separate class (`mla.py:40-159`).

### GQA: KV repetition and cached dims

- `group_size = n_heads // n_kv_heads` (`attention.py:44`). For n_kv=2: `group_size = 6`.
- RoPE is applied to `q` and `k` **before** KV expansion (`attention.py:78-79`). Then each KV head is broadcast to its query group with `k = k.repeat_interleave(group_size, dim=1)` and the same for `v` (`attention.py:81-84`). `repeat_interleave` creates an expanded `(B, n_heads, T, head_dim)` tensor in memory; there is no SDPA `enable_gqa` path.
- Cache accounting (`attention.py:61-63`): `2 * n_kv_heads * head_dim` values per token per layer:
  - MHA (n_kv=12): `2*12*64 = 1536`;
  - GQA n_kv=2: `2*2*64 = 256` (default CLI `n_kv_heads=3` gives `384`, see `train.py:139`);
  - n_kv=1 (MQA): `128`.

### MLA: compression, RoPE split, cache, absorption

- **Queries are not compressed (no q-LoRA).** `W_q_nope` and `W_q_rope` project directly from `d_in` (`mla.py:92-97`); the docstring calls out full-rank queries as a deliberate simplification (`mla.py:24-28`). No `W_dq`/`W_uq` exists.
- Dimensions: `head_dim = 64`; `qk_rope_head_dim = 32`; `nope_head_dim = 64 - 32 = 32`; `v_head_dim = nope_head_dim = 32` (`mla.py:63-67`).
- KV latent: `c_kv = W_dkv(x)` has width `kv_lora_rank = 224` (the default `emb_dim // 4`, `config.py:58-59`; explicitly 224 in the verification config). `k_nope = W_uk(c_kv)` and `v = W_uv(c_kv)`, each reshaped to `(B,T,12,32)` (`mla.py:119-131`).
- Decoupled RoPE: `k_pe = W_k_rope(x)` has shape `(B,T,1,32)` — **one shared key head**; `q_pe = W_q_rope(x)` has `(B,T,12,32)`. Only `q_pe`/`k_pe` are rotated (`mla.py:133-143`); after rotation `k_pe` is expanded to all 12 heads (`mla.py:145`). Per head, `q = cat(q_nope, q_pe)` (64) and `k = cat(k_nope, k_pe)` (64); `v` remains 32 per head (`mla.py:146-147`). Attention scores use `1/sqrt(64)` (`mla.py:151`); context is `12*32 = 384` then `out_proj` maps 384→768 (`mla.py:157-159`).
- **What is cached at inference:** the accounting method says **latent + decoupled RoPE key**: `cache_values_per_token() = kv_lora_rank + qk_rope_head_dim = 224 + 32 = 256` (`mla.py:107-109`). **However, no cache is implemented**; the forward pass always recomputes `k_nope`, `v`, and `k_pe` from `x` using `W_dkv`/`W_uk`/`W_uv`/`W_k_rope` (`mla.py:118-147`). So the actual code behavior is "expanded K/V recomputed every step", not latent-only cached attention.
- **Weight absorption: not implemented.** `W_uk`/`W_uv` are never folded into `W_q_nope` or `out_proj`; there is no absorbed-query path. Everything is expanded to per-head `k_nope`, `k_pe`, `v` before the score computation.

### RoPE in each variant

| Variant | RoPE table width | Where applied |
|---|---|---|
| MHA | `head_dim = 64` (`model.py:88-99`) | Whole `q` and `k`, after head split, before scores (`attention.py:78-79`); rotation uses split-half `rotate_half` (GPT-NeoX/Llama convention) (`rope.py:15-18,68-69`) |
| GQA | `head_dim = 64` | Same as MHA; applied to the non-expanded `k` of width `n_kv*64`, then `repeat_interleave` (`attention.py:78-84`) |
| MLA | `qk_rope_head_dim = 32` (`model.py:88-90`, `mla.py:78-82`) | Only the decoupled `q_pe` (12 heads × 32) and shared `k_pe` (1 head × 32) (`mla.py:141-145`); `q_nope`/`k_nope` are not rotated |

RoPE implementation details: `inv_freq = 1 / base**(2i/head_dim)` with `base=10000.0` default (`rope.py:28-40`, `config.py:28`, `train.py:348`); cos/sin tables precomputed for `max_seq_len = context_length` (`rope.py:43-47`, `model.py:97`); a `position_offset` slices the tables and rotates q/k with it (`rope.py:49-69`). With `--pos learned`, `rope=None`; for MLA `W_k_rope`/`W_q_rope` are still built and concatenated unrotated because the branch condition is `rope_head_dim > 0`, not `rope is not None` (`mla.py:133-149`) — see §9.

### Causal mask / attention implementation

- **Manual attention, not `scaled_dot_product_attention`.** Both classes compute `scores = (q @ k.transpose(-2,-1)) / sqrt(head_dim)`, then add a causal mask and call `F.softmax`, then dropout, then `@ v` (`attention.py:86-96`, `mla.py:151-159`). No `F.scaled_dot_product_attention`/FlashAttention call exists in the repo.
- Mask: boolean upper-triangular `torch.triu(ones(context_length, context_length), diagonal=1)` registered as a non-persistent buffer (`attention.py:56-59`, `mla.py:102-105`); applied as `masked_fill(mask[:n_tokens, :n_tokens], -inf)` (`attention.py:87-89`, `mla.py:152-154`). It uses the top-left `n_tokens × n_tokens` block and does not shift with `position_offset` (only relevant if an incremental-cache path is added later; training uses offset 0).
- Dropout on attention weights after softmax (`attention.py:92`, `mla.py:156`).

### KV cache in generation code

- **Not implemented.** No generation code, no cache class/tensor, no past-key/value argument in any `forward`. The only cache-related code is the two `cache_values_per_token()` methods and `kv_cache_bytes()` (`model.py:170-180`), and tests that check the accounting arithmetic (`tests/test_mla.py:94-119`, `tests/test_model.py:102-113`).
- Elements cached per token per layer under the default verification config (from `cache_values_per_token`, i.e. the formula the repo uses):

| Variant | Per token per layer | All 21 layers, ctx 128, fp32 (`kv_cache_bytes`) |
|---|---:|---:|
| MHA (`n_kv=12`) | 1,536 | 16,515,072 B (15.75 MiB) |
| GQA (`n_kv=2`) | 256 | 2,752,512 B (2.625 MiB) |
| MLA (`rank=224`, `rope=32`) | 256 | 2,752,512 B (2.625 MiB) |

(For default GQA with `n_kv=3`, 384/token/layer → 4,128,768 B at ctx 128.) These are accounting numbers; §8b explains why they were not confirmed by running generation.

---

## 4. Mixture of experts

### Router (`src/LLM_arch/moe.py:20-38`)

- Shape: `nn.Linear(emb_dim, n_experts)` with **`bias=False`** (`moe.py:29`). Default `n_experts=1` (`config.py:32`), but when `n_experts==1` a `MoE` module is not constructed at all (`model.py:51-59`).
- Softmax: **softmax over all experts' logits** (`F.softmax(self.gate(x), dim=-1)`, `moe.py:35`).
- Top-k: `torch.topk(probs, top_k, dim=-1)` on the probabilities (`moe.py:36`).
- Renormalization: **yes**, selected top-k probabilities are divided by their sum (clamped at 1e-9) (`moe.py:37`). Note this is renormalization after top-k over the global softmax, not "softmax over only the selected logits" (the plan/docstring wording differs; behavior is standard top-k probability renormalization).
- No router noise/jitter, no z-loss, no bias-based balancing.

### Expert structure

- Each expert is a `FeedForward(emb_dim, inner_dim)` — the same 2-matrix GELU FFN with biases (`moe.py:64-66`, `layers.py:36-49`). Default expert width `--expert-inner-dim=3120` (`train.py:366`, `config.py:35`); verification configs override it.
- **Shared expert: no.** There is no shared-expert branch; only `self.experts` (`moe.py:64-66`).
- **Expert capacity / token dropping: not implemented.** `capacity_factor` exists in `GPTConfig` and is validated (`config.py:36,84-85`) but is never passed to `MoE`, never read in `moe.py`, and there is no CLI flag for it. All tokens go to their top-k experts.
- Dispatch: Python loops over `slot in range(top_k)` and `expert_id in range(n_experts)`, selects token indices, runs the expert on those tokens, and accumulates `expert_out * gate` with `index_add` (`moe.py:76-86`). `bool(mask.any())` forces a device sync per expert per slot on GPU.
- Load-balancing loss (`load_balancing_loss`, `moe.py:41-53`): Switch-style `aux = n_experts * sum_i(f_i * P_i)`, where `f_i = assignments_i / (n_tokens * top_k)` and `P_i = probs.mean(dim=0)` over all tokens; `aux == 1` for uniform routing. It is differentiable through `probs` (the gate).
- Coefficient: `aux_loss_coef` default `0.01` (`config.py:34`, `train.py:365`). `GPTModel.forward` sums each block's `last_aux_loss` and divides by `len(self.trf_blocks)` (`model.py:138-149`); `train.py` adds `cfg.aux_loss_coef * aux_loss` to the cross-entropy loss (`train.py:227-230`).

### Expert-usage metrics logged

- Only the mean aux loss per step: `train_curve[*]["aux"]` (`train.py:239,248-255`), plus the tqdm postfix showing `ce`, `aux`, `total`, `lr` (`train.py:240-246`).
- **No per-expert token counts / load fractions / router entropy / max-load / drop rate is logged** (none exist in `train.py` or `metrics`). No expert collapse diagnostics.

### `--n-experts 1 --top-k 1`

- `GPTConfig.is_moe` is `n_experts > 1` (`config.py:91-93`), so `TransformerBlock` chooses dense `FeedForward(cfg.emb_dim, cfg.expert_inner_dim)` (`model.py:51-59`). No `MoE`/`Router` is created, `last_aux_loss` is `None`, and `aux_loss_coef` has no effect (`train.py:227-230`).
- **Yes, it is exactly a dense FFN** with the same GELU/2-matrix structure and biases; it is not "MoE with one expert" at runtime (although a standalone `MoE(n_experts=1, top_k=1)` is also numerically equal to `FeedForward` with copied expert weights, tested in `tests/test_moe.py:7-14`).

---

## 5. Tokenizer and data

### BPE tokenizer (`src/tokenizer.py`)

- Byte-level BPE: base vocab is the 256 raw bytes (`BASE_VOCAB_SIZE = 256`, `tokenizer.py:12`); merged token ids start at 256.
- Pre-tokenization uses the GPT-2-style regex `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+` (`tokenizer.py:19-21`); `encoder()` turns each match into a list of UTF-8 byte ids (`tokenizer.py:90-92`).
- Training (`Tokenizer.train`, `tokenizer.py:151-167`): for `num_merges` iterations, count adjacent pairs per word, pick the most frequent pair (`max((count, pair))`; tie-break by lexicographic pair due to Python tuple max), replace all non-overlapping left-to-right occurrences with the next id, record `map_replace[new_id] = pair`. Stops early if no pairs remain (`tokenizer.py:157-165`).
- `--merges` default is 1000 (`train.py:317`). **Vocab size formula:** `256 + number of learned merges` (`main.py:103-105`); `train.py` derives `vocab_size = max(ids) + 1` (`train.py:385`). Under the default assumption of all 1000 merges learned, vocab = **1256** (`config.py:19`, `README.md:49-50`). There is no separate `--vocab-size` argument.
- **Special tokens: none.** No BOS/EOS/PAD/UNK tokens; ids 0-255 are raw bytes and ids ≥256 are merges (`tokenizer.py:12,151-166`). Documents are joined with `"\n\n"` (`corpus.py:185`) rather than an `<|endoftext|>` token.
- Encoding (`tokenizer.py:94-102`): pre-tokenize once, then apply every merge in sorted id order, each pass scanning all words. This is O(num_merges) full passes (slow for large merge counts; `AGENT.md:85-88` notes this). No incremental/rank-priority merge implementation.
- Decoding expands merges recursively and decodes UTF-8 with `errors="replace"` (`tokenizer.py:104-121`).
- Cache (`train.py:379-380,54-81`): `artifacts/tokenizer_{md5(text)[:10]}_m{merges}.json` plus `..._merges.json` (vocab/merges files, `tokenizer.py:26-39`), and `artifacts/ids_{same tag}.npy` with int32 ids (`train.py:79`). `--retokenize` forces retraining/encoding (`train.py:323-327,382-384`).

### Data loading

- Supported input formats (`corpus.py:31-35`): plain text `.txt .text .md .markdown .rst`; `.pdf` via pypdf; `.docx` via python-docx (paragraphs then table cells); `.epub` via ebooklib+lxml. Extractor dispatch table at `corpus.py:102-108`; PDF/DOCX/EPUB text is whitespace-normalized (`corpus.py:53-58`), plain text is kept verbatim.
- A file or a directory can be passed to `--data` (`train.py:315`); directories are walked and sorted for reproducibility (`corpus.py:123-132`); chunks are joined with `"\n\n"` (`corpus.py:185`); failures/empty files are skipped with a reason (`corpus.py:150-175`). `--max-chars` truncates the joined text (`corpus.py:186-187`).
- Tokenization is **pre-tokenized/offline**: the corpus is tokenized once and cached to `.npy`; training loads the full id array into a Python list/tensor (`train.py:62-81`, `split_ids` at `train.py:84-91`). There is no per-batch tokenization. (The pure-Python `data_loader.py` does online sliding windows over a Python list but is only used by `main.py`.)
- Shuffling/sampling in the PyTorch trainer: `get_batch` draws `batch_size` start positions uniformly with replacement via `torch.randint(0, len(data)-context_length, ..., generator=generator)` for every step (`train.py:94-106`). There is no epoch/shuffle permutation over the dataset; windows can repeat. The batch generator is seeded `seed+1` (`train.py:203`). `data_loader.create_dataloader` has a `shuffle` option but is not used by `train.py` (`main.py:69-71` passes `shuffle=False`).
- Train/val split (`split_ids`, `train.py:84-91`): last `n_val = max(context_length + 1, int(len(data) * 0.1))` tokens are validation, everything before is training; i.e. 10% tail of the token stream, no shuffling before split, no separate seed. Raises if corpus is too small.
- Reaching "about 2.6B tokens": there is no explicit token budget or streaming mechanism; tokens seen is `steps * batch_size * context_length` (`train.py:218-238`, `tokens_seen += inputs.numel()`), so e.g. 2.6e9 tokens with batch 8 / ctx 128 would require ~2,539,063 steps (`2.6e9 / 1024`), or with ctx 512 ~634,766 steps. Batch positions are sampled with replacement from the in-memory train split, so the run would resample the corpus many times; **Streaming support: not implemented** (no memmap, no sharded/JSONL/parquet dataset iterator, no `IterableDataset`; the full corpus and full id array are materialized in memory as `list[int]` → `np.int32` → `torch.long`).
- Current repo corpus: `data/dd.txt` is 441,143 bytes (Project Gutenberg Frankenstein); README/AGENT report ~154k tokens from it, which is far short of 2.6B. No token count is computed statically by the code; no data download script exists.

---

## 6. Training loop

### Optimizer, schedule, clipping, weight decay (`src/train.py`)

- Optimizer: `torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))` (`train.py:191-193`), PyTorch default `eps=1e-8`. Defaults: `--lr 3e-4`, `--weight-decay 0.01`, `--grad-clip 1.0` (`train.py:331-333`). Weight decay is applied to **all** parameters (including LayerNorm scale/shift, biases, embeddings) — no no-decay parameter groups.
- LR schedule: `LambdaLR` (`train.py:194-202`):
  - `warmup = max(1, steps // 20)` → 5% of total steps (minimum 1);
  - linear warmup `(step+1)/warmup` for `step < warmup`;
  - cosine decay `0.5 * (1 + cos(pi * (step-warmup)/(steps-warmup)))` after warmup, reaching 0 at the final step. No min-LR floor, no restarts.
- Gradient clipping: `torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)` before optimizer step (`train.py:234`).

### Precision, accumulation, compile, device

- **Precision: fp32 only.** No `torch.autocast`, `GradScaler`, fp16/bf16 casting, or mixed-precision code exists in `src/` (grep finds none). The model is created in default dtype (`train.py:181`).
- **Gradient accumulation: not implemented.** Each step does one microbatch, backward, step (`train.py:217-236`).
- **`torch.compile`: not used.** No gradient checkpointing, no FSDP/DDP, no EMA.
- Device: `--device` string default `"cpu"` (`train.py:337`), converted with `torch.device(args.device)` (`train.py:375`); model and batches are moved there (`train.py:181,221`). There is no automatic CUDA selection or CUDA-specific logic; `--device cuda` is accepted as-is if PyTorch has CUDA. No `nvidia-smi`/memory checks.
- Seeding: `torch.manual_seed(seed)` before model construction (`train.py:180`), batch generator seeded `seed+1` (`train.py:203`), eval generator seeded `seed+2` (`train.py:265,280`). No NumPy/Python `random` seeding in `train.py` (not used by the PyTorch path).

### Checkpointing and resume

- `--ckpt` path is passed to `train_model` (`train.py:369,416`). At the **end** of the whole training loop only, it saves `{"config": cfg.to_dict(), "model": model.state_dict()}` (`train.py:285-288`). No intermediate/per-eval checkpoints and no rotation.
- **Not saved:** optimizer state, LR scheduler state, RNG states (torch/CPU/CUDA), global step, batch generator state, data position/epoch, `tokens_seen`, metrics. **Resume/loading: not implemented** — `train.py` never calls `torch.load`; there is no `--resume`/`--init-from` flag. So resume is not exact (in fact it does not exist); a restarted run starts from step 0 with fresh weights.

### Logging and metrics JSON schema (`--out`)

- `--out` default when omitted: `results/{pos_encoding}_{attn_impl}_e{n_experts}_k{top_k}_s{seed}.json` (`train.py:419-425`); directory created if needed; JSON written once after training returns (`train.py:426-428`).
- Top-level fields (`train.py:290-309`):

| Field | Meaning |
|---|---|
| `config` | `cfg.to_dict()` — all `GPTConfig` fields: `vocab_size`, `context_length`, `emb_dim`, `n_heads`, `n_kv_heads`, `n_layers`, `drop_rate`, `qkv_bias`, `pos_encoding`, `rope_base`, `attn_impl`, `kv_lora_rank`, `qk_rope_head_dim`, `n_experts`, `top_k`, `aux_loss_coef`, `expert_inner_dim`, `capacity_factor` |
| `total_params` | `sum(p.numel())` over all params (`model.py:155-157`) |
| `active_params` | `active_param_count`: total minus `expert_params * (1 - top_k/n_experts)` for each `MoE` module (`model.py:160-167`); equals total when dense |
| `kv_cache_bytes_at_context` | `kv_cache_bytes(model, cfg.context_length)` at 4 bytes/value (`model.py:170-180`) |
| `steps` | CLI `--steps` |
| `batch_size` | CLI `--batch-size` |
| `lr` | initial LR |
| `weight_decay` | CLI value |
| `grad_clip` | CLI value |
| `seed` | CLI seed |
| `device` | `str(device)` |
| `elapsed_s` | wall time around the training loop, includes periodic evals, **excludes** the final eval (`train.py:208,270-281`) |
| `tokens_seen` | sum of `inputs.numel()` over training steps |
| `tokens_per_s` | `tokens_seen / max(elapsed_s, 1e-9)` (includes eval overhead in denominator) |
| `train_curve` | list of `{step, ce, aux, total}` rounded to 4 dp; appended every `--log-every` (default 20) steps and on the last step (`train.py:247-255`); `aux` is null when dense |
| `val_curve` | list of `{step, val_loss}` every `--eval-every` (default 50) steps and final step (`train.py:257-268,282-283`) |
| `final_val_loss` | last evaluation loss |
| `torch_version` | `torch.__version__` |

- Not in metrics: `eval_every`, `eval_batches`, `log_every`, `--data`/corpus hash/tag, val token count, LR per step in train_curve, gradient norm, peak memory, wall-clock per step, expert usage/load, checkpoint path, `scheduler` state, or any generation samples. JSON is written only at the end, so a crashed/interrupted long run leaves no metrics file (tqdm logs only).

### Evaluation

- `evaluate()` (`train.py:109-130`): `model.eval()` + `@torch.no_grad()`; draws `eval_batches` batches (default `--eval-batches 10`, `train.py:335`) from `val_data` using a fresh `torch.Generator().manual_seed(seed + 2)` each call; computes `F.cross_entropy` on flattened logits/targets; returns the simple mean of per-batch mean losses; restores `model.train()` unconditionally.
- Frequency: every `eval_every` steps (default 50, 0 disables periodic eval; `train.py:257-268`), plus one final evaluation after the loop (`train.py:273-281`). Validation uses the last 10% token tail, fixed at the same `context_length`; there is no separate val perplexity, long-context probe, generation-based eval, or multiple-context-length evaluation.

---

## 7. CLI arguments

All from `parse_args` (`src/train.py:313-370`). Types are argparse types; flags are `store_true`.

| Argument | Type / default | Notes / ignored by |
|---|---|---|
| `--data` | str, `"data"` | file or dir for `corpus.load_corpus`; used only for tokenization/cache |
| `--max-chars` | int, `None` | truncates joined corpus; part of cache tag via text hash |
| `--merges` | int, `1000` | BPE merge budget; changes vocab and cache tag |
| `--tokenizer-only` | flag, false | builds/loads tokenizer + ids then returns before model/training (`train.py:388-392`); all model/training args ignored |
| `--retokenize` | flag, false | ignore vocab/ids caches |
| `--steps` | int, `200` | optimizer steps |
| `--batch-size` | int, `8` | sequences per step |
| `--lr` | float, `3e-4` | AdamW LR |
| `--weight-decay` | float, `0.01` | AdamW weight decay |
| `--grad-clip` | float, `1.0` | max grad norm |
| `--eval-every` | int, `50` | periodic eval interval; 0 = no periodic eval |
| `--eval-batches` | int, `10` | batches averaged per eval |
| `--seed` | int, `123` | `torch.manual_seed(seed)`, batch gen `seed+1`, eval `seed+2` |
| `--device` | str, `"cpu"` | `torch.device(...)`; no auto-CUDA |
| `--log-every` | int, `20` | train_curve logging interval |
| `--context-length` | int, `128` | mask/RoPE cache size, window length |
| `--emb-dim` | int, `768` | model width d |
| `--n-heads` | int, `12` | query heads H; `emb_dim % H == 0` validated |
| `--n-kv-heads` | int, `None` | GQA KV heads. Ignored/overridden by `--attn mha` (forced to `n_heads`, `train.py:134-135`); ignored by `--attn mla` (MLA has no KV heads; `config.py:43-46` skips GQA validation, `compare.py:20-21` prints `--`). For GQA with `None`: `max(1, n_heads // 4)` (`train.py:139`). GQA with `n_kv_heads == n_heads` silently converts `attn_impl` to `"mha"` (`config.py:49-50`) |
| `--n-layers` | int, `21` | transformer blocks |
| `--drop-rate` | float, `0.1` | embedding, attention-weight, and residual dropout |
| `--qkv-bias` | flag, false | biases on attention projections (all MLA W_* projections too); `out_proj` bias is always on regardless |
| `--pos` | choice `learned`/`rope`, `"rope"` | learned adds input pos-embedding; rope uses RotaryEmbedding. If learned, `rope=None` and `--rope-base` is unused; MLA still builds its rope projections unrotated (see §9) |
| `--rope-base` | float, `10000.0` | RoPE frequency base; ignored when `--pos learned` |
| `--attn` | choice `mha`/`gqa`/`mla`, `"gqa"` | attention variant |
| `--kv-lora-rank` | int, `None` | MLA only (default `emb_dim // 4`); ignored by MHA/GQA (value still stored in config) |
| `--qk-rope-head-dim` | int, `None` | MLA only (default half a head rounded down to even, `config.py:60-62`); ignored by MHA/GQA (which rotate full `head_dim`, `model.py:88-90`) |
| `--n-experts` | int, `1` | `1` = dense `FeedForward`; `>1` = `MoE` (`config.py:91-93`, `model.py:51-59`) |
| `--top-k` | int, `1` | MoE top-k routing only; with `--n-experts 1` must be 1 (validation `config.py:80-81`) and is otherwise ignored |
| `--aux-loss-coef` | float, `0.01` | only used when MoE (`n_experts > 1`); ignored by dense and when `--tokenizer-only` |
| `--expert-inner-dim` | int, `3120` | inner width for both dense FFN and each MoE expert; used by all attention variants |
| `--out` | str, `None` | metrics JSON path; default under `results/` |
| `--ckpt` | str, `None` | final checkpoint path; no resume semantics |

Note: `capacity_factor` exists in `GPTConfig` (`config.py:36`) but has **no CLI flag** and is unused by `MoE`.

---

## 8. Verification runs

**Execution status:** per your instruction, I ran neither `uv` nor any project/test/generation command, so **no `sum(p.numel())`, generation, step-timing, or pytest run was executed**. §8a below is an exact analytic count derived line-by-line from the layer definitions in `layers.py`, `attention.py`, `mla.py`, `moe.py`, `model.py`, `config.py`; it is not a torch execution. §8b–§8d state what could not be measured and why.

### 8a) Parameter counts (analytic from code, `V=1256`, `d=768`, `L=21`, `H=12`, `head_dim=64`, `rope=32`)

Assumptions taken from the fixed config and code defaults: `--merges 1000` → vocab 1256 (`train.py:385` + README/config default), `qkv_bias=False`, untied embeddings, LayerNorm scale+shift, biases on `out_proj` and FFN linears, bias-free router and output head.

Per-layer formulas:
- Dense FFN (`layers.py:42-46`): `2*d*inner + inner + d`.
- MoE layer (`moe.py:29,64-66`): router `d*E` + `E * (2*d*inner + inner + d)`.
- Norms (`layers.py:13-14`): `2*d` per LayerNorm, two per block = `4*d = 3072`.
- Fixed outside blocks: `tok_emb V*d + out_head V*d + final_norm 2*d = 1,930,752`.
- Attention totals: MHA `2,360,064`; GQA(n_kv=2) `1,377,024`; MLA `1,254,144`.

| Config | attn / layer | FFN or MoE / layer | block total (incl. norms) | **Total params** | **Active params** |
|---|---:|---:|---:|---:|---:|
| Dense MHA, inner 2544 | 2,360,064 | 3,910,896 | 6,274,032 | **133,685,424** | 133,685,424 |
| Dense GQA, inner 3184 | 1,377,024 | 4,894,576 | 6,274,672 | **133,698,864** | 133,698,864 |
| Dense MLA, inner 2768 | 1,254,144 | 4,255,184 | 5,512,400 | **117,691,152** | 117,691,152 |
| MoE MHA, E=4, k=2, inner 632 | 2,360,064 | 3,891,680 | 6,254,816 | **133,281,888** | **131,337,584** |
| MoE GQA, E=4, k=2, inner 792 | 1,377,024 | 4,875,360 | 6,255,456 | **133,295,328** | **130,859,184** |
| MoE MLA, E=4, k=2, inner 688 | 1,254,144 | 4,235,968 | 5,493,184 | **117,287,616** | **115,171,168** |

Where these differ from your estimates (~133.7M dense, ~133.3M MoE):

- **Dense MHA / GQA:** 133.685M / 133.699M, both inside/near ~133.7M (difference from 133.7M is 14.6k / 1.1k, caused by inner-dim 16-wide increments: one inner unit costs `21*(2*768+1) = 32,277` params).
- **MoE MHA / GQA:** 133.282M / 133.295M, close to ~133.3M (18k / 4.7k off, same inner-dim granularity). Active params are lower and differ by 478k between MHA and GQA because the expert widths differ while the attention savings differ; the repo's `active_param_count` subtracts exactly half of all expert parameters for top-2/4 (`model.py:160-167`).
- **MLA configs are ~16.0M (12%) lower than your estimate:** 117.691M dense and 117.288M MoE. The cause is the chosen `expert_inner_dim=2768` (vs GQA's 3184): MLA attention is only `1,377,024 - 1,254,144 = 122,880` params/layer cheaper than GQA (because `W_uk`/`W_uv` are `224×384` and `out_proj` is `384×768`), yet lowering `inner` from 3184 to 2768 removes `2*768*416 + 416 = 639,392` params/layer (≈13.4M over 21 layers). The two effects do not cancel; total is 16.0M short. To hit ~133.7M dense MLA analytically would need `expert_inner_dim ≈ 3262` (and ~812 for the MoE MLA target); the stated 2768 corresponds to a model that has query compression, which this code explicitly does not implement (see `mla.py:24-28`).

### 8b) KV-cache confirmation by generation

**Not run / not runnable from this codebase:** no generation function or cache path exists. The repo's own per-token-per-layer values (from `cache_values_per_token()`) are:
- MHA: `2*12*64 = 1536`;
- GQA with `n_kv_heads=2`: `2*2*64 = 256` (default CLI with `n_kv_heads=None` gives `3` → `384`);
- MLA with `kv_lora_rank=224, qk_rope_head_dim=32`: `224+32 = 256`.

These match the accounting in §3; `kv_cache_bytes()` (fp32, `bytes_per_value=4`) gives 16,515,072 B for MHA and 2,752,512 B each for GQA/MLA at ctx 128 across 21 layers. The tests only assert the arithmetic (`tests/test_mla.py:113-119`: for a tiny config `mla_bytes == (8+4)*16*2*4` and `cache_values_per_token()==12`; `tests/test_model.py:107-109`), not a runtime cache. There is no actual cache tensor to measure.

### 8c) Training-step timing / tokens/s / peak GPU memory

**Not measured** (no project command run). The shell environment available for this review reports 4 logical CPUs, ~7 GiB RAM, and no `nvidia-smi` on `PATH`, so no GPU measurement was possible even by inspection. No timing or peak-memory numbers are claimed. For reference, the code's own timing metric is `tokens_seen / elapsed_s` (`tokens_seen = steps*batch_size*context_length`, `train.py:218-238,302-304`), which includes periodic evaluation time in `elapsed_s` and excludes the final evaluation; there is no `torch.cuda.max_memory_allocated` logging anywhere.

### 8d) Existing tests

**Not executed** (no pytest/uv run per your instruction). Static inventory: 10 test files under `tests/` with **105 `def test` functions** (counts by file: attention 5, corpus 14, data_loader 12, embedding 19, mla 9, model 9, moe 5, rope 5, tokenizer 22, train 5). `pyproject.toml:27-28` configures `testpaths=["tests"]` and `pythonpath=["."]`; `tests/conftest.py` is only a comment line. Test scope covers config validation, default model ~133.7M (`test_model.py:50-55`), MHA/GQA equivalence, MLA shape/full-rank-MHA-reduction/cache/decupled-RoPE, MoE single-expert equality/router/aux-loss, RoPE identity/relative-distance/offset, tokenizer round-trip and save/load, corpus extractors, data loader, and a tiny training smoke run (`test_train.py:38-71`). No pass/fail results are available from this review.

---

## 9. Issues, inconsistencies, and gaps for the planned experiments

### Bugs / unfinished or misleading code

1. **Architecture mismatch with the prompt/paper premise:** normalization is LayerNorm with mean subtraction, learnable scale **and shift**, `eps=1e-5` — **not RMSNorm** (`layers.py:7-20`). There is no RMSNorm implementation anywhere.
2. **No KV-cache generation path at all** (see §3/§8b). `cache_values_per_token()`/`kv_cache_bytes()` are static accounting helpers; `Attention.forward` and `MultiHeadLatentAttention.forward` always take the full `x` and recompute all K/V. `position_offset` supports RoPE slicing, but the mask is always `mask[:n_tokens, :n_tokens]` (`attention.py:87-89`, `mla.py:152-154`) and would not be aligned for incremental decoding. Weight absorption (`W_uk`/`W_uv` folded into Q/out) is **not implemented** either.
3. **MLA has no query compression (`W_dq`/`W_uq`)** — explicitly documented as a deliberate simplification (`mla.py:24-28`), and **no RMSNorm on `c_kv`**. Both make the MLA variant structurally different from DeepSeek-V2 and from the usual "MLA" parameter accounting.
4. **`--pos learned` + `--attn mla` is inconsistent:** `GPTConfig` still derives/validates `qk_rope_head_dim` (`config.py:57-76`), and `MultiHeadLatentAttention` still creates and concatenates `W_k_rope`/`W_q_rope` unrotated because it checks `rope_head_dim > 0`, not `rope is not None` (`mla.py:95-97,133-149`). The MLA rope slice becomes an extra learned projection with no positional rotation.
5. **`--n-kv-heads` is silently ignored/overridden in MHA and ignored in MLA.** `build_config` forces `n_kv_heads = n_heads` for `--attn mha` (`train.py:134-135`), and `config.py:49-50` mutates `attn_impl` from `"gqa"` to `"mha"` when `n_kv_heads == n_heads`; metrics record the mutated value. For MLA, `n_kv_heads` remains in the config JSON but is unused (`config.py:43-46`, `compare.py:20-21`), so configs can appear inconsistent with the requested CLI.
6. **`capacity_factor` is dead config:** validated in `GPTConfig` (`config.py:36,84-85`), never passed to `MoE`, never used, and there is no CLI flag. Expert capacity/token dropping and shared experts are **not implemented**.
7. **`is_moe` is only `n_experts > 1`** (`config.py:91-93`), so `--n-experts 1 --top-k 1` bypasses the MoE/router entirely (`model.py:51-59`). That is fine numerically but means `--aux-loss-coef`, `--top-k`, and MoE logging are silently inactive; there is no "MoE with 1 expert" code path in the model.
8. **Legacy/stale model file:** `src/LLM_arch/llm_class.py` contains a second, outdated `LayerNorm`, `GELU`, `FeedForward`, `TransformerBlock`, `DummyGPTModel`, and a module-level 50,257-vocab `cfg`; it is not imported by the package but can confuse readers/importers. `src/attentions/*.py` are likewise standalone book demos, not the production path.
9. **Test discovery config relies on `pyproject.toml` `pythonpath=["."]`**; `tests/conftest.py` is only a comment, so running pytest without the project config (e.g. from another directory) would not make `src` importable. Minor, but worth noting for reproducibility.

### Fairness of comparing MHA / GQA / MLA

1. **Equal KV-cache size is not achieved by the given configs.** With fixed `d=768, H=12, head_dim=64`, MHA has `2*12*64 = 1536` values/token/layer, GQA(n_kv=2) and MLA(rank 224 + rope 32) each 256 — MHA is 6× larger. There is no config constraint, sweep, or assertion that equalizes cache; `kv_cache_bytes` is only reported (`train.py:294`). The paper premise "at equal KV-cache size" would need a different head/KV geometry or an explicit cache budget, neither implemented.
2. **Equal total parameters holds only approximately for MHA/GQA but fails for MLA** under the supplied inner dims: dense 133.685M vs 133.699M vs **117.691M**; MoE 133.282M vs 133.295M vs **117.288M** (see §8a). Inner-dim granularity (steps of 16, each 32,277 dense params) also prevents exact equality for MHA vs GQA (13,440-param gap).
3. **Active parameter counts are not equal for MoE:** 131.338M (MHA), 130.859M (GQA), 115.171M (MLA), because expert widths are tuned per variant and `active_param_count` removes half of each expert's parameters (`model.py:160-167`). Also router parameters are counted as active in full.
4. **Different effective attention geometry / FLOPs:** MLA values are 32 dims per head and `out_proj` is 384×768, while MHA/GQA use 64-dim values and 768×768 `out_proj`; GQA internally expands K/V to 12 heads with `repeat_interleave` before manual attention (`attention.py:82-84`). Equal total parameters therefore do not imply equal compute or memory traffic; MHA/GQA pay full `H×head_dim` attention and QK dot products, MLA computes 64-dim QK but only 32-dim V/output.
5. **Different normalization/init across variants?** No: all variants share the same LayerNorm, GELU FFN, init (`model.py:109-119`), dropout, data order, optimizer, and seed logic; that part is consistent. Dropout default `0.1` is applied in all variants (embedding, attention weights, both residual branches, `model.py:62,101,136`, `attention.py:92`, `mla.py:156`) — a modeling choice that may not match typical modern LLM training (`dropout 0.0`), but it is at least uniform.
6. **MHA and GQA share one `Attention` class**; GQA with `n_kv_heads == n_heads` is silently converted to MHA (`config.py:49-50`), so the "MHA" and "GQA" comparison depends on the CLI `n_kv_heads` actually being < `n_heads`.

### Missing for the planned experiments (2.6B tokens, single T4, paper metrics)

- **Long-corpus data pipeline:** no streaming, no sharded/mmap dataset, no document-boundary/EOS token, no epoch/shuffle-permutation; full `list[int]` → `np.int32` → `torch.long` in memory (`train.py:62-91`). `data/dd.txt` is 441 KB; there is no data preparation script or downloader for ~2.6B tokens. Sampling is uniform with replacement from the train tail, so there is no explicit epoch semantics or de-duplication.
- **Training-system features for T4/long runs:** no fp16/bf16/autocast or `GradScaler`, no gradient accumulation, no gradient checkpointing, no `torch.compile`, no multi-GPU, no `torch.cuda` memory/device selection, no OOM handling. `--device` defaults to CPU; a T4 run needs explicit `--device cuda` and still runs fp32 only.
- **Checkpoint/resume:** only a final `{config, model.state_dict()}` save (`train.py:285-288`); no optimizer, scheduler, RNG, step, data-generator position; no load/resume flag; no atomic/periodic saves. A 2.6B-token run cannot be resumed and loses all metrics/weights on interruption (metrics JSON and checkpoint are both written only after the loop).
- **Metrics:** no per-expert token load/assignment counts, router probabilities/entropy, max-load or drop rate; no gradient norm, LR in `train_curve`, step time, peak GPU memory, throughput excluding eval, parameter breakdown, or validation perplexity/other metrics. `tokens_per_s` includes periodic eval time in the denominator and is not per-step measured. `--eval-batches`/`--eval-every`/`log_every`/data path/corpus hash are not in the JSON.
- **Long-context / generation evaluation: not implemented.** RoPE tables are precomputed only up to `context_length` (`model.py:97`), the model raises if `position_offset + n_tokens > context_length` (`model.py:123-127`), and there is no sliding-window/extrapolation, no attention-entropy/cache benchmark, no generation/sampling loop, and no validation at multiple context lengths.
- **MoE experiment gaps:** no shared expert, no capacity/drop mechanism, no router z-loss/noise, no load-balancing diagnostic beyond mean `aux` (the logged `aux` is averaged over all transformer blocks in `model.py:146-149`, so it cannot distinguish per-layer routing health). Python per-expert loops will be slow on a T4.
- **Reproducibility caveats:** `train.py` seeds torch but not Python/NumPy, and `get_batch`/eval use dedicated generators; identical seed/config gives deterministic weight init and batch windows (assuming same torch/device), but `torch_version` is logged, not kernel/driver/device details, and there is no exact-resume state. `vocab_size = max(ids)+1` depends on the corpus/tokenizer cache; changing corpus or `--merges` changes the parameter count (`train.py:379-385`), so the "133.7M" target is vocabulary-dependent.
