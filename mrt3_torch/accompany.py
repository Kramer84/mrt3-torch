"""Generate an accompaniment part (drums, bass, ...) for a WAV file, offline, on one GPU.

    mrt3-accompany input.wav --role drums --role bass --takes 3 [--style-text "funk"]

For every role and seed, writes <out>/<stem>_<role>.wav (the generated part, exactly as long as the
input), <stem>_<role>_mix.wav (part + input) and the codes. Seeds other than 0 are in the file name.
Phases run one after the other so the 8 GB card only holds one model at a time:
codec encode -> depthformer (fp16 weights, 25 frames per second of audio) -> codec decode.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from . import config as C
from .checkpoint import Checkpoint
from .codec import Codec
from .depthformer import Depthformer

OUTPUT_GAIN = 0.5  # magenta_rt.mlx.system._float_samples_to_int16 scales the decoder output by 0.5
CHUNK, CONTEXT = 256, 32  # codec frames per chunk, and causal left context recomputed per chunk


def load_wav(path):
  """[N, 2] float32 at 48 kHz, all of the file."""
  wav, sr = sf.read(str(path), dtype='float32', always_2d=True)
  if wav.shape[1] == 1:
    wav = np.repeat(wav, 2, 1)
  wav = wav[:, :2]
  if sr != C.SAMPLE_RATE:
    g = np.gcd(sr, C.SAMPLE_RATE)
    wav = resample_poly(wav, C.SAMPLE_RATE // g, sr // g, axis=0).astype(np.float32)
  return wav


def pad_to_frames(wav):
  """Zero-pads to whole frames plus one: the decoder's lookahead takes the last frame.

  So the decoded part covers all of `wav` and can be cut to its exact length.
  """
  frames = -(-wav.shape[0] // C.FRAME_SAMPLES) + 1
  return np.pad(wav, ((0, frames * C.FRAME_SAMPLES - wav.shape[0]), (0, 0)))


def encode_chunked(codec, wav, levels=C.INPUT_RVQ):
  """Same codes as codec.encode(wav), in bounded GPU memory."""
  t = wav.shape[0] // C.FRAME_SAMPLES
  f = C.FRAME_SAMPLES
  out = []
  for s in range(0, t, CHUNK):
    e = min(s + CHUNK, t)
    a, b = max(s - CONTEXT, 0), min(e + 1, t)  # one frame on the right: the STFT looks 10 ms ahead
    codes = codec.encode(wav[a * f:b * f], levels)
    out.append(codes[s - a:e - a])
  return torch.cat(out)


def decode_chunked(codec, codes):
  """Same audio as codec.decode(codes): [(T - 1) * 1920, 2]."""
  t = codes.shape[0]
  out = []
  for s in range(0, t - 1, CHUNK):
    e = min(s + CHUNK, t - 1)
    a = max(s - CONTEXT, 0)
    wav = codec.decode(codes[a:e + 1])  # frames a .. e - 1
    out.append(wav[(s - a) * C.FRAME_SAMPLES:])
  return torch.cat(out)


def style_tokens(text=None, audio=None, levels=6):
  if text is None and audio is None:
    return [-1] * C.MUSICCOCA_RVQ
  from .style import MusicCoCa
  mc = MusicCoCa()
  embs = []
  if text:
    embs.append(mc.embed_text(text))
  if audio is not None:
    wav, sr = sf.read(str(audio), dtype='float32', always_2d=True)
    embs.append(mc.embed_audio(wav, sr))
  toks = mc.tokenize(np.mean(embs, 0)).tolist()
  return toks[:levels] + [-1] * (C.MUSICCOCA_RVQ - levels)


def generate(model, audio_codes, style, role, cfg, temperature, top_k, seed, log_every=250):
  """audio_codes [T, 8] -> output tokens [T, 12] as codec codes (0..1023)."""
  g = torch.Generator(device=model.dev).manual_seed(seed)
  role_id = C.ROLE_NAMES.index(role) if role else -1
  model.reset()
  out, t0 = [], time.time()
  for i, frame in enumerate(audio_codes.tolist()):
    tokens = torch.tensor(C.input_tokens(style, frame, role_id, cfg), device=model.dev)
    out.append(model.step(tokens, temperature, top_k, g))
    if log_every and (i + 1) % log_every == 0:
      dt = time.time() - t0
      print(f'  {i + 1}/{len(audio_codes)} frames, {1000 * dt / (i + 1):.1f} ms/frame', flush=True)
  toks = torch.stack(out)
  return (toks - C.NUM_RESERVED_TOKENS) % C.CODEBOOK_SIZE


def output_stem(stem, role, seed):
  """Base name of one take's files; seed 0 keeps the plain name."""
  return f'{stem}_{role.replace("+", "-")}' + (f'_seed{seed}' if seed else '')


def write_part(out, stem, wav, part):
  sf.write(out / f'{stem}.wav', part, C.SAMPLE_RATE, subtype='PCM_16')
  mix = wav + part
  mix /= max(1.0, float(np.abs(mix).max()))
  sf.write(out / f'{stem}_mix.wav', mix, C.SAMPLE_RATE, subtype='PCM_16')


def main(argv=None, dev='cuda'):
  p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  p.add_argument('input', type=Path)
  p.add_argument('--role', action='append', choices=C.ROLE_NAMES,
                 help='default drums; repeat it for several parts, each generated from the input alone')
  p.add_argument('--style-text')
  p.add_argument('--style-audio', type=Path)
  p.add_argument('--style-levels', type=int, default=6, help='MusicCoCa RVQ levels kept (official default 6)')
  p.add_argument('--cfg-musiccoca', type=float, default=C.DEFAULT_CFG['musiccoca'])
  p.add_argument('--cfg-audio', type=float, default=C.DEFAULT_CFG['audio'])
  p.add_argument('--cfg-role', type=float, default=C.DEFAULT_CFG['role'])
  p.add_argument('--temperature', type=float, default=1.0)
  p.add_argument('--top-k', type=int, default=30)
  p.add_argument('--weights', choices=('fp16', 'int8'), default='fp16',
                 help='int8: about 1.5x faster, 2.3 GiB instead of 4.3; 97 %% of choices equal fp16 (docs/NOTES.md)')
  p.add_argument('--seed', type=int, default=0)
  p.add_argument('--takes', type=int, default=1, help='takes per role, with seeds --seed, --seed + 1, ...')
  p.add_argument('--seconds', type=float, help='only the first N seconds')
  p.add_argument('--checkpoint', type=Path)
  p.add_argument('--out', type=Path, default=Path('out'))
  a = p.parse_args(argv)
  if a.takes < 1:
    p.error('--takes must be at least 1')

  wav = load_wav(a.input)
  if a.seconds is not None:
    wav = wav[:round(a.seconds * C.SAMPLE_RATE)]
  if not len(wav):
    p.error('no audio to accompany')
  style = style_tokens(a.style_text, a.style_audio, a.style_levels)
  cfg = {'musiccoca': a.cfg_musiccoca, 'audio': a.cfg_audio, 'role': a.cfg_role}

  t0 = time.time()
  codec = Codec(Checkpoint(a.checkpoint, dev))
  codes = encode_chunked(codec, torch.from_numpy(pad_to_frames(wav)).to(dev))
  del codec
  torch.cuda.empty_cache()
  print(f'encoded {codes.shape[0]} frames in {time.time() - t0:.1f} s; style tokens {style}', flush=True)

  t0 = time.time()
  model = Depthformer(Checkpoint(a.checkpoint, dev), int8=a.weights == 'int8')
  print(f'depthformer loaded in {time.time() - t0:.1f} s, '
        f'{torch.cuda.memory_allocated() / 2**30:.2f} GiB on the GPU', flush=True)
  a.out.mkdir(parents=True, exist_ok=True)
  if dev == 'cuda':
    torch.cuda.reset_peak_memory_stats()
  parts = {}
  for role in dict.fromkeys(a.role or ['drums']):
    for seed in range(a.seed, a.seed + a.takes):
      stem = output_stem(a.input.stem, role, seed)
      print(f'{role}, seed {seed}:', flush=True)
      t0 = time.time()
      parts[stem] = generate(model, codes, style, role, cfg, a.temperature, a.top_k, seed)
      np.save(a.out / f'{stem}_codes.npy', parts[stem].cpu().numpy())
      dt = time.time() - t0
      print(f'generated {len(codes)} frames in {dt:.1f} s ({1000 * dt / len(codes):.1f} ms/frame, '
            f'{dt / (len(codes) / 25):.2f} s per second of audio), peak '
            f'{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB', flush=True)
  del model
  torch.cuda.empty_cache()

  codec = Codec(Checkpoint(a.checkpoint, dev))
  for stem, out_codes in parts.items():
    part = (decode_chunked(codec, out_codes) * OUTPUT_GAIN).clamp(-1, 1).cpu().numpy()[:len(wav)]
    write_part(a.out, stem, wav, part)
    print(f'wrote {a.out / stem}.wav and _mix.wav', flush=True)


if __name__ == '__main__':
  main()
