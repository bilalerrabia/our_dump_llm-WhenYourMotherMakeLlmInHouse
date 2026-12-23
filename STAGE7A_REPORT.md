# Stage 7A report

Scope: fix the Colab T4 resume-cycle crash in `src/train.py` (`_restore_rng` /
`torch.set_rng_state`: `TypeError: RNG state must be a torch.ByteTensor`),
audit every other checkpoint-resume path for the same device-mapping issue,
and add regression tests. Training/model forward was not touched;
`tests/golden/*.npy` and `tests/test_golden.py` are unchanged.

## Root cause

`train_model` resumes with:

```python
state = ckpt_ops.load_checkpoint(resume_path, map_location=device)
```

When `device` is CUDA (Colab T4 `t4_smoke` runs fp16 on `cuda`), PyTorch maps
every tensor in the checkpoint onto the training device, including tensors
that are not model/optimizer weights:

- `rng["torch"]`: saved `torch.get_rng_state()`, normally a CPU `ByteTensor`.
  Loaded as a CUDA tensor; `torch.set_rng_state` requires a CPU `ByteTensor`,
  hence the reported `TypeError`.
- `rng["cuda"]`: a list of saved CPU `ByteTensor`s from
  `torch.cuda.get_rng_state_all()`, likewise mapped to CUDA on load.
- `generator_state`: saved CPU `ByteTensor` from `torch.Generator.get_state()`
  (legacy tiny-corpus path where `data_loader is None`), fed directly to
  `generator.set_state` which also requires a CPU `ByteTensor`.
- `rng["numpy"]` / `rng["python"]`: defensively covered in case of
  tensor/list serialization; normal `np`/`random` state is already CPU-only.

## Fix (`src/train.py`)

- New `_cpu_byte_tensor(value)` (line 112): accepts a tensor (on any device or
  dtype), numpy array, or sequence and returns a contiguous CPU `uint8`
  tensor (`torch.as_tensor(...).detach().to(device="cpu", dtype=torch.uint8)
  .contiguous()`).
- New `_normalize_numpy_rng_state` (line 128): rebuilds the MT19937 state as
  `(name, uint32 ndarray, int, int, float)`, converting tensor/array keys from
  any device/dtype and list containers.
- New `_normalize_python_rng_state` (line 145): recursively restores nested
  tuples and converts tensor/numpy scalars for `random.setstate`.
- `_restore_rng` (line 159):
  - `torch.set_rng_state(_cpu_byte_tensor(state["torch"]))`
  - `np.random.set_state(_normalize_numpy_rng_state(state["numpy"]))`
  - `random.setstate(_normalize_python_rng_state(state["python"]))`
  - CUDA: converts each saved state to CPU `uint8` and calls
    `torch.cuda.set_rng_state(state_bytes, torch.device("cuda", index))` per
    device index; extra saved states beyond `torch.cuda.device_count()` are
    skipped, `None` entries ignored.
- Legacy generator resume (line 746): `generator.set_state(_cpu_byte_tensor(
  state["generator_state"]))`.
- OOM rewind `generator.set_state(pre_gen_state)` (line 1040) keeps using the
  in-memory CPU generator state captured during the step; no device mapping.

## Resume-path device audit

| Checkpoint field | Loaded with `map_location=device` | Device issue? | Action |
|---|---|---|---|
| `rng` (`torch`, `cuda`, `numpy`, `python`) | all tensor entries mapped to `device` | **Yes** (CPU ByteTensor setters reject CUDA/non-ByteTensor) | Fixed in `_restore_rng` as above |
| `generator_state` | CPU ByteTensor mapped to `device` | **Yes** for legacy corpus path | Fixed with `_cpu_byte_tensor` |
| `model` | state tensors mapped to `device`; `model.load_state_dict` copies into parameters already on `device` | No | unchanged |
| `optimizer` | state tensors mapped to `device`; `Optimizer.load_state_dict` re-casts non-`step` state to the parameter's device/dtype (`_process_value_according_to_param_policy`), `step` keeps saved device unless fused/capturable | No (torch handles it) | unchanged; covered by resume tests |
| `scheduler` (`LambdaLR`) | contains only ints/floats/lists/`None` (`last_epoch`, `base_lrs`, `_last_lr`, `_step_count`, `lr_lambdas`), no tensors | No | unchanged; restored after optimizer as before |
| `scaler` (`GradScaler`) | state dict is five Python scalars (`scale`, `growth_factor`, `backoff_factor`, `growth_interval`, `_growth_tracker`); no tensors | No | unchanged |
| `data_state` (`ShardedBatchLoader` / `ChunkedBatchLoader`) | dict of ints/strings/lists (epoch/offset/counters/hashes/seed), no tensors | No | unchanged |

Verification of the torch internals was done against the installed torch
2.16.0 source (`torch/optim/optimizer.py`, `torch/amp/grad_scaler.py`,
`torch/optim/lr_scheduler.py`, `torch/cuda/random.py`).

## Tests added (`tests/test_stage7a.py`, 5 tests)

- `test_restore_rng_accepts_hostile_dtype_and_containers`: saves RNG state,
  shows the old path rejects the transformed state (`torch.set_rng_state`
  raises `TypeError: ... ByteTensor`; `random.setstate` rejects lists), then
  restores a hostile state (RNG bytes as `int64` tensors, numpy keys as a
  tensor, python state as nested lists) and asserts identical next draws from
  torch, numpy and python RNGs.
- `test_cpu_byte_tensor_normalizes_generator_state`: `torch.Generator` state
  saved as CPU Bytes but arriving as `int64` is restored by
  `_cpu_byte_tensor` and yields identical samples; old raw `set_state` rejects
  it.
- `test_restore_rng_sets_each_cuda_device_with_cpu_bytes`: monkeypatches
  `torch.cuda` availability/device count/`set_rng_state` to verify per-device
  calls, device indices 0..N-1, CPU `uint8` contiguous buffers, and skipping
  saved states beyond the visible device count (runs on CPU-only hosts).
- `test_restore_rng_accepts_cuda_mapped_checkpoint`: **skipped when CUDA is
  unavailable**; on a GPU it saves a checkpoint with `_rng_state`, loads it
  with `map_location=torch.device("cuda")` (reproducing the T4 checkpoint
  load), asserts the old setters reject the CUDA tensors, then verifies
  `_restore_rng` and generator-state restore reproduce the exact next torch,
  CUDA and generator draws.
- `test_resume_matches_uninterrupted_with_hostile_rng_state`: cpu tiny run
  with legacy generator state; runs 6 steps uninterrupted, then 3 steps
  followed by resume with `ckpt_ops.load_checkpoint` monkeypatched so RNG
  state arrives with hostile dtype (and CUDA tensors if available),
  numpy keys as tensor and python state as lists. Asserts the concatenated
  per-step losses equal the uninterrupted run's `step_losses` (abs 1e-12) and
  final model weights are identical.

Existing tests remain unchanged: `test_resume_10_plus_new_process_10_equals_20`
(loader path, subprocess, per-step losses and weights), golden tests, and the
full suite.

## Test results

Environment: `/home/bilal/.venvs/s4venv`, Python 3.14.4, torch 2.16.0+cpu
(CPU only, no GPU), numpy 2.5.5, pytest 9.2.0.

```
python -m pytest -q
259 passed, 1 skipped in 86.81s (0:01:26)
```

Stage 6 baseline was 255 tests; Stage 7A adds 5 (260 collected on CPU):
259 passed on CPU, 1 skipped (`test_restore_rng_accepts_cuda_mapped_checkpoint`
requires CUDA).

Golden check: `git diff --stat -- tests/golden src/LLM_arch` is empty;
`tests/test_golden.py` passes in the full run without regeneration.

## Exact Colab T4 verification commands

Run from the repo checkout on T4 (with the Stage 7A changes applied):

```bash
# CUDA-mapped checkpoint + hostile restore + exact resume tests (CUDA test runs here)
python -m pytest -q tests/test_golden.py tests/test_stage7a.py tests/test_train_stage3.py

# Resume-cycle smoke script (fp16, 30 steps as two halves, second resumes first)
python scripts/t4_smoke.py --data-manifest /content/data/manifest.json \
  --device cuda --precision fp16 --out-dir /tmp/t4_smoke
```

The previous failure (`TypeError: RNG state must be a torch.ByteTensor` at
`torch.set_rng_state`) occurred in the second half of `t4_smoke` during
`_restore_rng`.

## Could not be verified without GPU

- Executing the real CUDA tensor path (`map_location="cuda"` load and
  `torch.cuda.set_rng_state` on hardware): covered by a CPU-skipped test and
  by the monkeypatched per-device CUDA branch test, but not run on a GPU here.
- An actual T4 fp16 `t4_smoke` resume cycle with `GradScaler` active and CUDA
  kernels: GradScaler state was audited as primitive-only in torch 2.16 and
  the fp32/legacy resume paths were verified on CPU, but fp16 CUDA execution
  needs a GPU session.