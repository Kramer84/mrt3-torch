# CODEBASE.md

| Path | Role | Entry point |
|---|---|---|
| `mrt3_torch/config.py` | token layout, guidance-token bins, constants | `input_tokens()` |
| `mrt3_torch/checkpoint.py` | lazy safetensors reader; `MRT3_HOME` lookup | `Checkpoint` |
| `mrt3_torch/depthformer.py` | 2.3B encoder / temporal / depth transformer, step mode, batch 1 | `Depthformer.step()` |
| `mrt3_torch/int8.py` | int8 weights (scale per 64 inputs) and the NVRTC gemv kernel | `Q8Linear` (`Depthformer(..., int8=True)`) |
| `mrt3_torch/codec.py` | SpectroStream STFT, encoder, RVQ, decoder, inverse STFT (whole sequences) | `Codec.encode()`, `Codec.decode()` |
| `mrt3_torch/style.py` | MusicCoCa text/audio -> 12 style tokens (LiteRT, CPU) | `MusicCoCa` |
| `mrt3_torch/accompany.py` | CLI: WAV -> part + mix; chunked codec helpers | `main()` (`mrt3-accompany`) |
| `tools/download.py` | fetch checkpoint and MusicCoCa files from Hugging Face | script |
| `tools/make_reference.py` | golden outputs from Google's MLX code (separate venv, CPU) | script |
| `tests/test_units.py` | STFT round trip, token layout (no weights needed) | pytest |
| `tools/quant_eval.py` | quality cost of int8/int4 weights (fake quantization vs fp16 logits) | script (GPU + checkpoint + reference) |
| `tests/test_int8.py` | int8 kernel vs float64 matmul on the dequantized weights | pytest (needs GPU) |
| `tests/test_parity.py` | codec and teacher-forced token parity with the MLX reference; chunking | pytest (needs GPU + checkpoint) |
| `tests/test_long_stream.py` | 160 frames against Google's MLX code on a tiny random model (`tests/tiny.py`, `tests/tiny_reference.json`) | pytest (CPU) |
| `tools/make_tiny_reference.py` | writes `tests/tiny_reference.json` (separate MLX venv, CPU, seconds) | script |
| `tests/test_accompany.py` | command line end to end: lengths, roles, takes, file names (stand-in codec) | pytest (CPU) |
| `tests/test_style.py` | text prompt path through the mapper (stand-in TFLite files) | pytest (CPU) |
| `docs/NOTES.md` | model semantics read from upstream, measurements | |
| `requirements-cu126.txt` | the exact versions of the original build | |

Data, not code (gitignored): `out/` (generated audio), `tests/data/` (reference `.npz`),
the weights under `$MRT3_HOME`.

## Module notes

- `depthformer.py`: each attention keeps a fixed-size key/value window (`KVCache`), oldest first,
  with empty slots masked. `Depthformer.reset()` starts a new stream. `step(tokens)` takes the 24
  already-offset input tokens of one frame and returns 12 vocabulary ids; the caller converts them
  to codec codes. On CUDA a step is one CUDA graph replay, captured at the first step and again when
  temperature or top-k change; `model.logits` holds the last frame's 12 logit windows.
- `codec.py`: processes whole sequences, not streaming steps. Step-mode delays in upstream change
  only streaming output, so they are absent here. `decode()` drops the lookahead frame.
- `accompany.py`: phases run one after another (codec, depthformer, codec) so that only one model
  is on the GPU at a time. All roles and takes of a run share one depthformer load.
