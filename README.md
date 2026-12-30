# mrt3-torch

PyTorch inference for [Magenta RealTime 3](https://github.com/magenta/magenta-realtime)
(MRT3, `google/magenta-realtime-3`), the audio-to-audio model that plays along with an input
track: give it a guitar recording and a role (drums, bass, other or a mix), get the part back.

Google ships MRT3 for MLX (Apple Silicon, and CUDA from compute capability 7.5), plus a JAX
reference. This port runs the raw checkpoint on older NVIDIA cards. Its target is a GTX 1070
(Pascal, 8 GB, sm_61), where the MLX CUDA backend has no kernels.

**Status: works offline, slower than real time.** Parity tests against Google's MLX implementation
pass (codec identical, depthformer within bf16/fp16 rounding; details in `docs/NOTES.md`). On a
GTX 1070 one 40 ms frame takes about 93 ms with 4.4 GiB of GPU memory (fp16), or about 60 ms with
2.4 GiB using 8-bit weights, so a 30 s take needs 45-70 s. Live playing is not possible on this card.

## What is in the repository, and what is not

- Code only. **The weights are not included.** They come from Hugging Face under CC BY 4.0
  (`tools/download.py`).
- Needed: `checkpoints/mrt3_base.safetensors` (9.5 GB, float32). It holds the 2.3B depthformer
  and the SpectroStream codec. Also the MusicCoCa TFLite files in `resources/musiccoca/` (about
  1 GB), used only for style prompts.
- Not needed: the MLX exports (`*.mlxfn`, 2.9 GB) and `resources/spectrostream/`. The checkpoint
  already holds the codec.

## Setup

```bash
uv sync --extra dev                      # torch from the cu126 index (keeps Pascal kernels)
MRT3_HOME=/data/magenta-rt-v3 uv run python tools/download.py   # 10.5 GB
```

`uv.lock` and `requirements-cu126.txt` pin the versions this was built with (Linux x86_64,
CPython 3.12, torch 2.14.1+cu126).

## Use

```bash
export MRT3_HOME=/data/magenta-rt-v3
uv run mrt3-accompany guitar.wav --role drums --style-text "funk drums" --out out/
uv run mrt3-accompany guitar.wav --role bass --style-audio reference_song.wav
uv run mrt3-accompany guitar.wav --role drums --weights int8   # ~1.6x faster, half the GPU memory
uv run mrt3-accompany guitar.wav --role drums --role bass --takes 3   # six parts, one model load
```

Parts and mixes are exactly as long as the input, so they line up at zero in a DAW. Files are named
`<input>_<role>.wav`, with `_seed<N>` added for every seed other than 0: takes 2 and 3 above are
`guitar_drums_seed1.wav` and `guitar_drums_seed2.wav`. Each part is generated from the input alone;
the bass does not hear the generated drums. Use `--role bass+drums` for one part with both.

`--weights int8` stores the transformer's weight matrices in 8 bits and runs them through a small
CUDA kernel compiled at first use (no compiler needed). 97 % of its token choices equal fp16's;
details in `docs/NOTES.md`.

For each part the tool also writes a mix with the input and the generated codes. It works
offline on whole files: encode, then one 40 ms frame at a time through the depthformer, then
decode. Only one model is on the GPU at a time.

## How it works

| File | Role |
|---|---|
| `mrt3_torch/depthformer.py` | encoder, temporal decoder and depth decoder in step mode (batch 1, fp16 weights, fp32 norms and softmax) |
| `mrt3_torch/codec.py` | SpectroStream: STFT, encoder, RVQ, decoder, inverse STFT |
| `mrt3_torch/style.py` | MusicCoCa text/audio style tokens (TFLite through LiteRT, on the CPU) |
| `mrt3_torch/config.py` | token layout and guidance-token bins |
| `mrt3_torch/accompany.py` | command-line tool |
| `tools/download.py` | fetches the checkpoint and MusicCoCa files |
| `tools/make_reference.py` | reference outputs from Google's MLX code (CPU) for the parity tests |
| `docs/NOTES.md` | model details read from the upstream code, and the measurements |

## Licenses and credit

- Code: Apache-2.0 (`LICENSE`). Model semantics follow `magenta/magenta-realtime`
  (Copyright Google LLC, Apache-2.0). The SpectroStream decoder is adapted from the PyTorch MRT2
  backend proposed in its pull request #117. `style.py` follows `magenta_rt/musiccoca.py`.
- Weights: Google, CC BY 4.0, downloaded separately. See the
  [model card](https://huggingface.co/google/magenta-realtime-3) for the terms of use and for
  the training data.
- Paper: Lyria Team, *Live Music Models*, arXiv:2508.04651 (2025).

This is not an official Google project.
