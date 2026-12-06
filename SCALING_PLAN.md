# Scaling plan: 1.04M -> 1.337B parameters

Planning only. No code changes in this step.

## 1. Measured reality of the current machine

| Resource | Measured |
|---|---|
| CPU | Intel i7-14700, 10 cores / 10 threads |
| RAM | 7.3 GiB total, ~2.0 GiB available |
| Disk | 50 GB, 12 GB free |
| GPU | none; `torch.cuda.is_available() == False` |

Consequences, before any training talk:

- A 1.337B model in fp32 is **5.35 GB of weights alone**, more than the RAM this
  box has free. bf16 weights are 2.67 GB; still above available RAM.
- Training state (fp32 weights + fp32 Adam m/v + gradients) is **~21.4 GB**
  before activations. It cannot fit in 7.3 GB RAM.
- 10B training tokens are ~20 GB as uint16 ids (plus ~40 GB of raw text);
  checkpoints are 10-20 GB each. The 12 GB free disk cannot hold the run.

**Conclusion: this machine can validate code and train the ladder up to ~125M,
but it cannot train, checkpoint, or even comfortably load the 1.337B model.
The 1.337B run must happen on rented or owned GPUs with external storage.**

## 2. What "1.337B" should mean

Decide up front (these change the count by tens of millions):

- Total parameters vs active parameters (MoE).
- Tied embeddings or not. Untied = `2 * vocab * d`; tied saves `vocab * d`.
- Include LayerNorm and bias parameters (small, but be explicit).

Recommended: **dense, untied embeddings, total parameter count 1.337B**.

## 3. Candidate configurations (counted, not estimated)

Formula used: per block = attention `2d^2(1 + n_kv/n_heads) + d` + SwiGLU
`3*d*inner` + norms `4d`; plus `2*vocab*d` embeddings and a final norm.

| Config | d | L | H | KV | SwiGLU inner | Vocab | Total |
|---|---|---|---|---|---|---|---|
| A: keep current vocab | 2048 | 30 | 16 | 4 | 5520 | 1,256 | **1.3375B** |
| B: own 32k vocab | 2048 | 27 | 16 | 4 | 5560 | 32,000 | **1.3368B** |
| C: GPT-2 50k vocab | 2048 | 25 | 16 | 4 | 5664 | 50,257 | **1.3382B** |

All three use RoPE, GQA with 4 KV heads, context 2048. KV cache at fp16 is
~54 KB/token, ~108 MiB per 2048-token sequence, ~864 MiB for batch 8.

Which one:

- **A** hits the number with the existing 1,256-token vocab. But that tokenizer
  was trained on 441 KB of text; a 1.3B model on it would memorize, not learn.
  Use A only if the goal is a parameter-count exercise.
- **B (recommended for a real run)**: 32k BPE trained on a large sample, 9.8% of
  parameters in embeddings, most capacity in the transformer body. Fits the
  project's from-scratch spirit, but needs a fast tokenizer.
- **C (fastest path)**: reuse the GPT-2 tokenizer (tiktoken/HF), no tokenizer
  training, but 15.4% of parameters sit in embeddings; body is shallower (L=25).

## 4. Data: the bigger bottleneck

Current corpus: 441 KB text -> 154k tokens. A 1.337B model needs orders of
magnitude more.

| Token budget | Raw text (~4 chars/token) | uint16 shards | Meaning |
|---|---|---|---|
| 1B | ~4 GB | ~2 GB | minimum toy run, heavily undertrained |
| 10B | ~40 GB | ~20 GB | first useful run (~7.5 tokens/param) |
| 27B | ~107 GB | ~54 GB | compute-optimal (Chinchilla 20x) |

Plan:

- Sources: FineWeb-Edu sample, Wikipedia, Project Gutenberg, books; deduplicate
  (MinHash) and hold out 0.5-1% for validation.
- Tokenizer: train a 32k BPE on a 100-500 MB sample. The current pure-Python
  encoder runs ~600 chars/s; 500 MB would take ~10 days. Use HuggingFace
  `tokenizers` (Rust) or `tiktoken`, or write a merge-rank encoder, then encode
  once.
- Storage format: uint16 little-endian `.bin` shards (~100M tokens each),
  memory-mapped; add an explicit `<|endoftext|>` between documents instead of
  the current `"\n\n"` join, so the model learns document boundaries.
- Never materialize billions of Python ints. The current `list[int]` + `.npy`
  path is fine for 154k tokens and wrong at 1B+.

## 5. Training system changes (later, not now)

- bf16 autocast with fp32 master weights; SDPA/FlashAttention; fused AdamW.
- Gradient checkpointing (every block) + gradient accumulation to a global
  batch of 0.5-1M tokens.
- FSDP/ZeRO across GPUs. One 24 GB card is tight but possible with micro-batch
  1, checkpointing and 8-bit Adam (~14 GB state); 40-80 GB per GPU is
  comfortable; 8x24 GB with FSDP is the practical setup.
- Resumable checkpoints: model + optimizer + scheduler + data position, written
  atomically every 30-60 minutes; keep 2-3 rotations.
- Logging: loss, grad norm, lr, tokens/s, MFU, peak memory; validation on held-out
  shards every 500-1000 steps; keep append-only JSONL, not one rewritten JSON.
- Hyperparameters to start: lr 2e-4 to 3e-4, warmup 1-2%, cosine to ~10%,
  weight decay 0.1, grad clip 1.0, dropout 0.0-0.1, seq len 2048.

## 6. Compute budget (6ND, N = 1.337B -> 8.02 GFLOP/token)

| Tokens | FLOPs | A100-hours (120 TFLOPS effective) | 8x A100 wall | 8x 4090 wall (~144 TFLOPS) |
|---|---|---|---|---|
| 1B | 8.0e18 | ~19 | ~3-4 h | ~15 h |
| 10B | 8.0e19 | ~186 | ~1.5 days | ~6.5 days |
| 27B | 2.2e20 | ~500 | ~4 days | ~17 days |

Add 1.5-2x for evaluation, restarts and imperfect scaling. On this CPU
(assume ~100 GFLOPS effective): **1B tokens would take ~2.5 years**; a 1M-token
smoke run still takes about a day.

## 7. Ladder: do not jump from 1M to 1.337B

Same tokenizer/data and the same GQA/RoPE recipe at every size; validate the
pipeline and the loss trend before spending GPU money.

| Model | d | L | H | KV | inner | Params |
|---|---|---|---|---|---|---|
| proxy-1 | 256 | 4 | 4 | 1 | 688 | 19.2M |
| proxy-2 | 512 | 6 | 8 | 2 | 1376 | 49.4M |
| proxy-3 | 768 | 12 | 12 | 3 | 2048 | 123.5M |
| proxy-4 | 1024 | 25 | 16 | 4 | 2752 | 342.6M |
| target | 2048 | 27 | 16 | 4 | 5560 | **1.3368B** |

Gates per rung: loss decreases smoothly, no NaNs, tokens/s matches the estimate,
checkpoint/resume works, eval is reproducible. On this box, run 19M-123M only.

## 8. MoE caveat

If 1.337B means total MoE parameters, active parameters will be far smaller:
e.g. d=2048, L=24, 8 experts, top-2 -> ~1.34B total but ~0.5B active. MoE also
needs 2-4x more tokens to pay off. Recommendation: ship dense 1.337B first,
then try MoE as a separate experiment. If the goal is "1.337B active", the total
model becomes several billion parameters and the hardware budget multiplies.

## 9. Decisions needed before any code

1. Exact target: 1.337B total, dense, untied embeddings? (recommended yes)
2. Vocab: A (existing 1,256), B (own 32k), or C (GPT-2 50k)?
3. Hardware: what GPU(s) and how many GPU-hours are available? If none, the
   1.337B run is a design + rented-GPU exercise, and local work stops at 123M.
4. Token budget: 1B (toy), 10B (first useful), or 27B (compute-optimal)?
5. Context length: 1024 or 2048 (params are the same; memory and data differ).
6. Is a fast tokenizer dependency (HF `tokenizers`/`tiktoken`) acceptable, or
   must tokenization stay pure Python?

## 10. Recommended path

- Pick **B**: 32k vocab, d=2048, L=27, H=16, KV=4, inner=5560, ctx 2048,
  1.3368B params, untied embeddings.
- Build a 10B-token corpus, 32k tokenizer, uint16 shards, EOS boundaries.
- Implement the training-system changes (bf16, FSDP, checkpointing, streaming
  dataloader) and validate on the 19M -> 123M ladder locally.
- Rent 8x A100 80GB (or 8x 24GB with FSDP if budget-bound) for the 1.337B run;
  expect a few days for 10B tokens plus evaluation.
- Only after that: MoE, longer context, quantization/inference export.

The honest summary: the model size is a data, memory and GPU problem, not a
`GPTConfig` problem. The config is one line; the run is a small cluster.

## 11. Can fp16 + MoE make this machine work? (measured)

Benchmark on this box (10 cores, torch 2.14.1, 1024x1024 matmul, 5 reps):

| dtype | throughput |
|---|---|
| fp32 | **413 GFLOPS** |
| fp16 | **1.8 GFLOPS** |
| bf16 | **2.0 GFLOPS** |

CPU flags are AVX2 + F16C only; no AVX512, no AMX. PyTorch's fp16/bf16 path is
~200x slower than fp32 here. fp16 helps **storage**, not speed, on this CPU.

Memory for 1.337B parameters:

| Training setup | Weights | Grads | Optimizer | Total |
|---|---|---|---|---|
| pure fp16 + Adam | 2.67 GB | 2.67 GB | 5.35 GB | **10.7 GB** |
| bf16 + fp32 master + Adam | 8.0 GB | 2.67 GB | 10.7 GB | **21.4 GB** |
| bf16 + fp32 master + 8-bit Adam | 8.0 GB | 2.67 GB | 2.67 GB | **13.4 GB** |
| pure fp16 + SGD | 2.67 GB | 2.67 GB | 0 | **5.35 GB + activations** |

Machine total RAM is 7.6 GB; only ~1.6 GB is free right now. Even the cheapest
optimizer setup (fp16 + SGD) leaves no room for activations, data, or the OS.

**MoE does not reduce the memory table.** All 1.337B total parameters (every
expert) plus their optimizer states must be resident; only FLOPs per token drop,
to the active parameters (e.g. ~0.5B for 8 experts top-2). CPU expert dispatch
adds overhead and poor cache locality.

Compute at the measured fp32 peak (413 GFLOPS; 100-200 GFLOPS realistic for
training):

| Run | Dense 1.337B | MoE ~0.5B active |
|---|---|---|
| 1B tokens | ~225 days peak, 450-900 realistic | ~84 days peak, 170-340 realistic |
| 10M tokens | ~2-6 days | ~1-2 days |

Inference (fp16 weights 2.67 GB + ~0.1-0.5 GB KV/activations) fits only after
freeing RAM (currently 1.6 GB available). Dense CPU generation is ~1-5 tok/s;
MoE can read fewer expert weights per token but still needs all 2.67 GB resident.
4-bit quantization (~0.7 GB) is the practical local inference option.

**Verdict:** training on this machine is impossible even with fp16 + MoE.
Inference is possible only after freeing memory, and it will be slow. The
1.337B run requires a GPU.

## 12. The 137M option (the first size that actually fits here)

Counted configurations (dense, RoPE, GQA, untied embeddings):

| Vocab | d | L | H | KV | SwiGLU inner | Params | Embedding share |
|---|---|---|---|---|---|---|---|
| 32,000 | 768 | 14 | 12 | 3 | 2088 | **137.2M** | 35.8% |
| 50,257 (GPT-2) | 768 | 10 | 12 | 3 | 1976 | **137.5M** | 56.1% |
| 1,256 (current) | 768 | 22 | 12 | 3 | 2032 | **137.4M** | 1.4% |
| 32,000 | 1024 | 7 | 16 | 4 | 2500 | 137.7M | 47.6% (wide/shallow) |

Memory: fp32 weights 0.55 GB + grads 0.55 GB + Adam 1.10 GB = **2.19 GB**, plus
activations; with fp16 weights and 8-bit Adam ~**1.6 GB**. That fits the 7.6 GB
machine, but the box currently has only ~1.6 GB free, so other apps must be
closed. A full fp32 checkpoint is ~2.2 GB; 1B tokens are ~2 GB as uint16
(2.7B ~5.4 GB), so the 12 GB disk is enough if raw text is deleted after
tokenizing.

Compute (0.822 GFLOP/token at 137M):

| Tokens | Local, 413 GFLOPS peak | Local, ~150 GFLOPS realistic | 1x A100 (~120 TFLOPS) | 1x 4090 (~30 TFLOPS) |
|---|---|---|---|---|
| 10M | 5 h | 15 h | <10 min | ~30 min |
| 100M | 2.3 days | 6.3 days | ~12 min | ~50 min |
| 500M | 11.5 days | 32 days | ~1 h | ~4 h |
| 1B | 23 days | 63 days | ~2 h | ~8 h |
| 2.7B (Chinchilla-ish) | 62 days | 171 days | ~5 h | ~21 h |

Data is still the gate: the current corpus is 154k tokens, ~650x short of 100M.
A 32k vocab needs at least ~100 MB of varied text; on the current 441 KB corpus
only the V=1,256 config makes sense, and it will largely memorize.

**Verdict:** yes, 137M is the first size that is genuinely trainable on this
machine — memory fits (after freeing RAM), and 10-100M tokens take hours to a
week. A real 1B-token run is 1-2 months locally but only 2-4 hours on one
rented A100. So: 137M is the best local target; rent a GPU for a day for the
serious run.

### Implemented config (GELU FFN)

The tables above count SwiGLU variants; the repo's `FeedForward` is GELU with a
configurable inner width (`2*d*inner + inner + d`). The implemented 133.7M
architecture is:

    vocab 1,256, d=768, L=21, H=12, KV=3, inner=3,120
    -> 133,697,520 parameters (133.70M)

It assumes the current 1,000-merge tokenizer (vocab 1,256); changing `--merges`
or the corpus changes the vocabulary and therefore the count slightly.