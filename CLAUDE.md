# CLAUDE.md

PyTorch inference port of Magenta RealTime 3 (Google's audio-to-audio accompaniment model) for
NVIDIA GPUs that MLX doesn't support, aimed at a GTX 1070 (Pascal, 8 GB). Python 3.12 and uv;
torch 2.14.1+cu126. The repo is public: code only, never weights, resources or audio.

- Model details and measurements: `docs/NOTES.md`. What lives where: `CODEBASE.md`.
- Upstream reference code: `magenta/magenta-realtime` (`magenta_rt/mlx/` is the ground truth for
  semantics). When the port and upstream disagree, upstream wins unless a note says otherwise.

## Commands

```bash
uv sync --extra dev                    # on a metered link: UV_OFFLINE=1 uv sync --offline --extra dev
uv run pytest -q                       # unit tests; parity tests skip without checkpoint, GPU and reference
MRT3_HOME=<dir> uv run python tools/download.py          # checkpoint + MusicCoCa, 10.5 GB
MRT3_HOME=<dir> uv run mrt3-accompany in.wav --role drums --seconds 20
```

Parity reference (Google's MLX code on the CPU, a separate venv with `magenta-rt` and `mlx`):
`MAGENTA_HOME=<dir above magenta-rt-v3> <mlx-venv>/bin/python tools/make_reference.py in.wav tests/data/reference.npz`
(8 frames; the full model load takes ~27 min on this CPU), then `... --codec-only` with the same
arguments to add the 10 s encoder reference (a minute).

Tiny reference for the CPU tests (rerun after changing `tests/tiny.py`; seconds, needs AVX2):
`<mlx-venv>/bin/python tools/make_tiny_reference.py`.

## Working rules

- Facts vs hypotheses: a number in the docs says where it was measured (machine, torch version,
  what else was on the GPU). Unmeasured figures are labelled as estimates.
- If a doc and the files disagree, the files win and the doc is fixed in the same commit.
- Keep the GPU budget: ~6.5 GB free on the 1070 with a desktop. Load one model at a time; check
  `nvidia-smi` for other jobs before benchmarking and report them with the numbers.
- Attribution: code adapted from upstream keeps a note in its docstring (Apache-2.0). Weights are
  CC BY 4.0 from Hugging Face and are never committed (`.gitignore` covers `*.safetensors`,
  `*.tflite`, `*.wav`, `*.npz`).

## Gotchas

- `uv lock` online needs only index metadata; `uv sync --offline` then fails instead of
  re-downloading torch if a wheel is missing from the cache. `constraint-dependencies` in
  `pyproject.toml` pins every package to the cached versions.
- jaxlib needs AVX2 (the Xeon E5-1620 v2 has none): `tools/make_reference.py` stubs `jax`, `flax`
  and the jax_to_mlx converter, which the MLX loading path imports but barely uses.
- `Depthformer.step` replays a CUDA graph. Inside a step: state changes in place only, no Python
  branch on a GPU value, no 0-d tensor as an index (each forces a CPU sync and breaks capture).
  Set `model.use_graph = False` to debug eagerly.
- `int8.py` uses `torch.cuda._compile_kernel`, a private PyTorch API (present in 2.14). Its
  launcher passes Python floats as C doubles, so the kernel takes only pointers and ints. Eager
  launches cost ~100 us of Python each; inside the CUDA graph they cost nothing.
- fp16 matmuls on Pascal are fast only if both operands are fp16; casting fp16 weights to fp32 per
  call is 6x slower (`docs/NOTES.md`).

Last validated against the real files: 2026-12-18 (all 13 tests pass on the GTX 1070 with the
checkpoint and reference). The CPU tests added on 2026-12-24 passed without them; the GPU tests have
not been rerun since.
