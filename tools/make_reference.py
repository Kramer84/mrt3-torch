"""Reference outputs from Google's MLX implementation (CPU, float32, raw checkpoint) for tests/.

Runs in a separate environment with magenta-rt 3.0.0 and mlx (CPU build), not in this project's:

    MAGENTA_HOME=/path/above/magenta-rt-v3 ~/.venvs/mrt/bin/python tools/make_reference.py IN.wav OUT.npz

Saves, for the first --frames frames of IN.wav (48 kHz stereo):
  wav       the input samples used
  codes     SpectroStream codes of the input (layer encoder, 8 levels)
  decoded   decoder output for `codes` (layer mode, before the 0.5 output gain)
  style, role, cfg   the conditioning used
  tokens    greedy (top_k=1) depthformer output tokens, one row of 12 per frame
Only a few frames: 2.3B parameters in float32 on a CPU take seconds per frame.
"""
import argparse
import sys
import types

import numpy as np

def unflatten_dict(flat):
  out = {}
  for path, v in flat.items():
    d = out
    for k in path[:-1]:
      d = d.setdefault(k, {})
    d[path[-1]] = v
  return out


# jaxlib needs AVX2; sequence_layers only reaches jax through a jaxtyping annotation.
try:
  import jax  # noqa: F401
except Exception:
  stub = types.ModuleType('jax')
  stub.__path__ = []
  stub.tree_util = types.ModuleType('jax.tree_util')
  sys.modules['jax'], sys.modules['jax.tree_util'] = stub, stub.tree_util
  # load_weights reads the checkpoint with safetensors.flax, which imports jax.numpy; numpy arrays do too.
  import safetensors.numpy
  sys.modules['safetensors.flax'] = safetensors.numpy

  flax = types.ModuleType('flax')
  flax.__path__ = []
  flax.traverse_util = types.ModuleType('flax.traverse_util')
  flax.traverse_util.unflatten_dict = unflatten_dict
  sys.modules['flax'], sys.modules['flax.traverse_util'] = flax, flax.traverse_util
  # SpectroStream loading uses only _unbox_params; numpy checkpoint arrays carry no Flax boxes.
  conv = types.ModuleType('sequence_layers.converters.jax_to_mlx')
  conv._unbox_params = lambda params: params
  sys.modules['sequence_layers.converters.jax_to_mlx'] = conv

import mlx.core as mx  # noqa: E402
import sequence_layers.mlx as sl  # noqa: E402
from magenta_rt import config as mcfg  # noqa: E402
from magenta_rt import paths  # noqa: E402
from magenta_rt.mlx import spectrostream  # noqa: E402
from magenta_rt.mlx.spectrostream.load_weights import _load_spectrostream_encoder, load_spectrostream_weights  # noqa: E402
from magenta_rt.mlx.spectrostream import encode as ss_encode  # noqa: E402
from magenta_rt.mlx.system import MagentaRTSystem  # noqa: E402

STYLE = [3, 517, 88, 1000, 12, 640, -1, -1, -1, -1, -1, -1]  # arbitrary fixed tokens
ROLE = 1  # drums
CFG = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}


CHECKPOINT = 'mrt3_base.safetensors'


def load_encoder(ss):
  """Loads the SpectroStream encoder from the main checkpoint.

  magenta-rt 3.0.0 reads it only from a separate encoder.safetensors, which the release does not
  ship, and otherwise leaves the layer encoder with random weights (it encodes with an exported
  .mlxfn instead). The weights are in the checkpoint under params/soundstream/encoder.
  """
  from safetensors import safe_open
  pre = 'params/soundstream/encoder/'
  with safe_open(str(paths.checkpoints_dir() / CHECKPOINT), 'numpy') as f:
    params = unflatten_dict({tuple(k[len(pre):].split('/')): f.get_tensor(k) for k in f.keys() if k.startswith(pre)})
  c = ss.config  # build the lazily created conv layers first, as load_spectrostream_weights does
  ss.encoder.layer(sl.Sequence(mx.zeros((1, 2, c.num_bins, c.num_channels)), mx.ones((1, 2), dtype=mx.bool_)), training=False)
  _load_spectrostream_encoder(ss.encoder, params)


def encode(ss, wav):
  codes = ss.waveform_to_codes_layer.layer(sl.Sequence.from_values(mx.array(wav[None])), training=False).values
  return np.array(codes[0])[:, :8]


def codec_only(a):
  """Encoder reference on a longer clip, added to an existing reference file as enc_wav, enc_codes."""
  from safetensors import safe_open
  from magenta_rt.mlx import model as model_configs
  rvq = model_configs.get_model_class('mrt3_base')().spectrostream.rvq_truncation_level  # as MagentaRTSystem does
  cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(rvq_truncation_level=rvq, use_unique_codes=False)
  ss = spectrostream.SpectroStream(cfg)
  pre = 'params/soundstream/'
  with safe_open(str(paths.checkpoints_dir() / CHECKPOINT), 'numpy') as f:
    params = unflatten_dict({tuple(k[len(pre):].split('/')): f.get_tensor(k)
                             for k in f.keys() if k.startswith(pre) and '/encoder/' not in k})
  load_spectrostream_weights(ss, '/nonexistent', soundstream_params=params)
  load_encoder(ss)
  wav = ss_encode.load_audio(a.input)[:a.codec_frames * ss_encode.FRAME_SAMPLES]
  old = dict(np.load(a.output))
  np.savez(a.output, **old, enc_wav=wav, enc_codes=encode(ss, wav))


def main():
  p = argparse.ArgumentParser()
  p.add_argument('input')
  p.add_argument('output')
  p.add_argument('--frames', type=int, default=8)
  p.add_argument('--codec-only', action='store_true', help='add the encoder reference to OUT.npz')
  p.add_argument('--codec-frames', type=int, default=250)
  a = p.parse_args()
  if a.codec_only:
    return codec_only(a)

  wav = ss_encode.load_audio(a.input)[:(a.frames + 1) * ss_encode.FRAME_SAMPLES]
  system = MagentaRTSystem(size='mrt3_base', bits=None, temperature=1.0, top_k=1, cfg_scales=CFG)
  ss = system._sampler.spectrostream
  load_encoder(ss)
  codes = encode(ss, wav)
  decoded = ss.codes_to_waveform_layer.layer(
      sl.Sequence.from_values(mx.array(codes[None].astype(np.int32))), training=False).values
  decoded = np.array(decoded[0])

  sampler = system._sampler.layers[0]
  spec = sl.ChannelSpec(shape=(system._num_channels,), dtype=mx.int32)
  state = sampler.get_initial_state(1, spec, constants={}, training=False)
  tokens = []
  for t in range(a.frames):
    block, constants = system._build_conditioning({
        mcfg.MUSICCOCA.key: STYLE,
        mcfg.INPUT_SPECTROSTREAM.key: codes[t].tolist(),
        mcfg.ROLE.key: [ROLE],
    })
    out, state = sampler.step(block, state, training=False, constants=constants)
    tokens.append(np.array(out.values)[0, 0])
    print(t, tokens[-1].tolist(), flush=True)
  np.savez(a.output, wav=wav, codes=codes, decoded=decoded, tokens=np.array(tokens),
           style=np.array(STYLE), role=ROLE, cfg=np.array([CFG['musiccoca'], CFG['audio'], CFG['role']]))


if __name__ == '__main__':
  main()
