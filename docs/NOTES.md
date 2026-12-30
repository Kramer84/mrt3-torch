# MRT3 model notes

Read from the upstream code (`magenta/magenta-realtime` main, December 2026: `magenta_rt/mlx/`,
`magenta_rt/config.py`, `sequence_layers` 0.3) and from the `mrt3-3.0.0` release files. Where this
port makes a choice of its own, it says so.

## Release files

- `checkpoints/mrt3_base.safetensors`: 9.5 GB, float32, 510 tensors, 2.368 G parameters.
  Depthformer 2.307 G. SpectroStream: encoder 9.3 M, decoder 35.7 M, RVQ codebooks 16.8 M
  (64 x 1024 x 256).
- `mrt3_base_state.safetensors` (MLX export) metadata: `signature_num_negative_inputs=0`,
  `signature_num_float_scales=3`, `signature_has_dad_alpha=true`, `signature_logit_guidance=true`,
  `supports_batch1=true`. Guidance therefore works through input tokens, in batch 1, with no
  negative passes. The batch-2 logit guidance exists only for live use, to blend toward a second
  input.

## Frame inputs (24 channels, one 40 ms frame)

| Channels | Content | Token |
|---|---|---|
| 0-11 | MusicCoCa style RVQ (12 levels, the official default keeps 6) | code + 7; -1 (masked) -> 6 |
| 12-19 | input SpectroStream RVQ, 8 levels | code + 7 |
| 20 | role: 0 bass, 1 drums, 2 other, 3 bass+drums, 4 bass+other, 5 drums+other, 6 all | role + 7 |
| 21 | guidance musiccoca: step 0.2 from -1, 26 bins | bin + 6 |
| 22 | guidance audio: step 0.1 from 0, 21 bins | bin + 6 |
| 23 | guidance role: step 0.2 from -1, 26 bins | bin + 6 |

Recommended settings: temperature 1.0, top-k 30, guidance musiccoca 1.4, audio 0.6, role 3.6.

## Encoder

- Style branch: table `[12 x 1031, 768]`; level i is indexed at `token + 1031 i`. The 12
  vectors are **summed**, then go through a 768 -> 3072 dense layer with no bias.
- Regular branch: table `[8448, 3072]`. Per-channel sizes are `[1031]*8 + [14, 32, 27, 32]`, with
  offsets taken as cumulative sums from 0. The 12 vectors are **averaged** (in float32).
- The two branches are averaged. Then come 10 transformer layers and `encoder_ln` (LayerNorm with
  bias, eps 1e-6). No sqrt(d) scaling here.

## Transformer layers (encoder, temporal decoder, depth decoder)

- primer_hybrid: `x + post_norm(sublayer(pre_norm(x)))` around self-attention, cross-attention
  and FFN. RMSNorm with eps 1e-6 and the scale as stored.
- FFN: dense with bias, then gelu (tanh form), then dense with bias. 3072 -> 8192, or 1024 -> 4096
  in the depth decoder.
- Attention: heads of 128 dims; no bias; queries scaled by 1/sqrt(128).
- RoPE on queries and keys of every attention: half split, wavelength 1e4. The position counts
  frames, or RVQ levels in the depth decoder. Keys are cached already rotated.
- Sink scalars in the encoder and temporal attentions: one logit per head is prepended, with a zero
  value vector. Softmax runs in float32 and masked slots get -1e9.
- Window: the current key plus 50 past keys. This applies to the encoder self-attention and to the
  temporal self- and cross-attention. The cross-attention keys are the encoder outputs of the same
  frames.
- Distance-aware dropout stays on at inference, in the temporal self-attention only (rate 0.999,
  alpha 0.9). After the softmax, column j is multiplied by `1 - max(0, 0.999 - 0.9**d_j)`, with no
  renormalisation. The newest key has d = 0, the oldest d = 50, the sink d = 51. The decoder
  barely sees its own past, so it follows the input audio.

## Decoder step (one frame)

1. Temporal input: the previous frame's 12 output tokens through `decoder_embedding`
   `[12294, 3072]`, times sqrt(3072), averaged over levels. SOS id is 0.
2. 10 temporal layers. Output `h`, 3072 dims.
3. Depth decoder, for level i = 0..11: input `h` (level 0) or the embedding of the token just
   sampled (sqrt-scaled, single token), then the 3072 -> 1024 adapter, 6 layers (8 heads, causal
   over the levels of this frame only), `final_ln` (LayerNorm with bias) and `to_logits`
   `[1024, 12294]` with bias. Logits get a soft cap, `30 tanh(x / 30)`.
4. Level i samples only in `[6 + 1024 i, 6 + 1024 (i + 1))`: logits / temperature, top-k, then
   Gumbel-max. Codec code = `(token - 6) % 1024`.

## SpectroStream (48 kHz stereo, 25 Hz)

- STFT: 960-sample periodic Hann window, hop 480, no normalisation. 'reverse_causal' framing:
  frame i covers samples `[480 i, 480 i + 960)`, so each code frame looks 10 ms ahead. The
  Nyquist bin is dropped. Channels are (L re, L im, R re, R im). That gives 4 STFT frames per
  code frame.
- Encoder: base 7x7 conv (32 channels). Blocks with strides (1,2) (1,2) (1,3) (1,2) (1,2) (2,2)
  run on the two stereo channel groups with shared weights. The groups are then concatenated
  (512 channels), followed by block (2,1), a bottleneck and the output 1x1 convs:
  `last(x) + b2(elu(b1(elu(x))))` over the 5 x 256 flattened features. Residual unit:
  `elu, conv 3x3, elu, strided conv` plus an avg-pool / 1x1 shortcut. Time padding is
  'semicausal' (`max(k - s, 0)` frames on the left).
- RVQ: greedy nearest codebook vector per level on the residual. The model uses 8 levels in and
  12 out.
- Decoder: 1 frame of lookahead. Decoding T frames gives T - 1 frames of audio, with output frame i
  aligned to code frame i.
- `delay_layer_output=False` delays only change step mode, so whole-file ("layer") processing
  skips them.
- `accompany.py` pads the input to whole frames plus one, so that the lookahead frame is padding and
  the part, cut to the input's length, covers all of it. Upstream drops the last partial frame.
- The official runtime scales decoder output by 0.5 before converting to int16. `accompany.py`
  applies the same gain.

## This port

- Weights for matrices and embedding tables are stored in fp16 (about 4.3 GiB on the GPU for the
  depthformer). Activations are cast to fp16 for each matmul, while norms, softmax, logits and the
  residual stream stay in fp32. The reference computes in bf16, which Pascal does not support.
- The codec runs in fp32, on whole files cut into 256-frame chunks with 32 frames of causal
  context.

### Parity with the MLX reference (2026-12-18, GuitarSet `00_Rock2-85-F_comp_mix.wav`)

- Codec encoder: 250 frames, all 8 levels identical.
- Codec decoder: max error 1e-3 of the peak. The MLX layer decoder also drops the lookahead frame,
  so both outputs have (T - 1) x 1920 samples with the same alignment.
- Depthformer, teacher-forced on the reference's greedy tokens: the reference token is our
  argmax at 90 of 96 positions, and second or third (0.01 to 0.2 logits behind) at the other 6,
  which is bf16 against fp16 rounding. Free-running greedy output diverges after the first
  near-tie flips, so the test compares ranks, not sequences.
- magenta-rt 3.0.0 loads the layer encoder only from a separate `encoder.safetensors` the release
  does not ship, and otherwise leaves it with random weights (its own encoding uses an exported
  `.mlxfn`). `tools/make_reference.py` loads it from `params/soundstream/encoder` in the checkpoint.

- Long streams, on a tiny random model (2 + 2 + 2 layers, float32, CPU; 2026-12-24, magenta-rt 3.0.0,
  sequence-layers 0.3, mlx 0.32.1, torch 2.14.1): teacher-forced on the reference's greedy tokens for
  160 frames, the reference token is our argmax at all 1920 positions. This covers what the 8-frame
  comparison cannot: windows that evict keys (from frame 51), and positions up to 159
  (`tests/test_long_stream.py`, `tools/make_tiny_reference.py`).

### Text style prompts

- MusicCoCa's text encoder output goes through `mapper.tflite` (with a noise input, seed 0) into the
  audio embedding space before quantization. Upstream's `generate` command and its MRT3 example pass
  `use_mapper=True`. Before 2026-12-24 this port skipped the mapper, so `--style-text` gave other style
  tokens than upstream; `--style-audio` was not affected.

### Speed on the GTX 1070 (torch 2.14.1+cu126)

| Version | ms per 40 ms frame | Note |
|---|---|---|
| eager PyTorch | 237 | 7700 kernel launches per frame; the CPU (Xeon E5-1620 v2) is the limit |
| CUDA graph | 113 | one replay per frame |
| + fused RMSNorm, per-frame RoPE angles, fixed depth-cache slots | 93 | 5700 kernels |
| GPU busy time alone | 66 | close to fp16 weight bandwidth: the floor without smaller weights |

- 93 ms per frame is 2.3x slower than real time: a 30 s take needs about 70 s. Peak GPU memory
  4.4 GiB. Timings after the 93 ms row were taken while another job used the GPU and vary by
  +-25 %.
- gemv layout matters on the 1070: x @ W is fastest for wide matrices, F.linear on a transposed
  copy for tall ones (8192 -> 3072: 0.61 vs 0.71 ms, 4096 -> 1024: 0.15 vs 0.24 ms, medians under
  load). One fused [3072, 9216] q/k/v matrix was slower than three square ones, so q, k and v stay
  separate.
- Quality at lower precision (`tools/quant_eval.py`, 250 frames x 12 levels teacher-forced on fp16's
  own sampled tokens, 2026-12-18):

  | Weights | top-1 same as fp16 | KL from fp16 (mean, p99) | p(fp16's sampled token), median ratio |
  |---|---|---|---|
  | int8, one scale per output channel | 95.7 % | 0.0022, 0.005 nats | 0.997 |
  | int8, groups of 64 | 96.8 % | 0.0009, 0.002 nats | 0.999 |
  | int4, groups of 64 | 55.1 % | 0.30, 0.65 nats | 0.78 |
  | int4, groups of 32 | 59.8 % | 0.23, 0.50 nats | 0.81 |

  For scale, our fp16 against the bf16 reference agreed on 94 % (90/96). Sampling at temperature 1,
  top-k 30 hides an 8-bit change of KL 0.002; 4 bits shifts the distributions noticeably.
### int8 weights (`int8.py`, `--weights int8`)

- Each weight row is int8 with one fp32 scale per 64 inputs (1.06 bytes per weight). The kernel
  is compiled at first use with NVRTC through `torch.cuda._compile_kernel` (bundled with PyTorch;
  no nvcc). One warp per output row; each lane reads 16 weights per load, dequantizes in
  registers, and the kernel fuses what the fp16 path does in 3-4 kernels: fp32 input, bias,
  fp32 output.
- Single matrices inside a CUDA graph, with another job using the GPU at 91-100 %: 1.3x to 2.3x
  faster than the fp16 path (3072 x 3072: 171 vs 261 us; 8192 x 3072: 420 vs 623 us; one 1024-row
  logits window: 34 vs 80 us). The kernel reached 50-70 GB/s there; its uncontended speed is
  not measured.
- Whole model, same GPU sharing, 250 frames: fp16 102.6 ms per frame, int8 61-65 ms; weights
  4.33 vs 2.40 GiB; load 9.7 vs 4.9 s. Teacher-forced on fp16's tokens, the int8 model picks the
  same argmax at 96.9 % of positions, KL 0.0009 nats, the same as the fake-quantization estimate.
- fp16 stays the default until someone has compared the two by ear.
- Real time would need about 40 ms per frame: less launch overhead (more fusion), or fewer active
  codebooks (the official runtime can skip the last depth levels).

## Why not the MLX build on this machine

- `mlx-cuda-12` 0.32.1 fails on sm_61 with "no kernel image is available". MLX documents SM >= 7.5.
- MLX on the CPU works without AVX2, but the measured matmul speed (about 3 GFLOP/s) puts one frame at
  about 2.5 s, 60x slower than real time.
- jaxlib wheels need AVX2. `tools/make_reference.py` stubs `jax`, which sequence_layers only
  reaches through a type annotation.

## Fine-tuning

Not released for MRT3 as of December 2026. The README says "Future updates will support
supervised fine-tuning", and upstream PR #95 ("Fine-tuning with NNX and MLX pure") is still open.
Until then, an audio clip can steer the style through MusicCoCa: 10 s clips are embedded,
averaged, normalised and quantized to 12 tokens, and the model keeps the first 6.
