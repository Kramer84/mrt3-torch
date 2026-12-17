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

# jaxlib needs AVX2; sequence_layers only reaches jax through a jaxtyping annotation.
try:
  import jax  # noqa: F401
except Exception:
  stub = types.ModuleType('jax')
  stub.__path__ = []
  stub.tree_util = types.ModuleType('jax.tree_util')
  sys.modules['jax'], sys.modules['jax.tree_util'] = stub, stub.tree_util

import mlx.core as mx  # noqa: E402
import sequence_layers.mlx as sl  # noqa: E402
from magenta_rt import config as mcfg  # noqa: E402
from magenta_rt.mlx.spectrostream import encode as ss_encode  # noqa: E402
from magenta_rt.mlx.system import MagentaRTSystem  # noqa: E402

STYLE = [3, 517, 88, 1000, 12, 640, -1, -1, -1, -1, -1, -1]  # arbitrary fixed tokens
ROLE = 1  # drums
CFG = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}


def main():
  p = argparse.ArgumentParser()
  p.add_argument('input')
  p.add_argument('output')
  p.add_argument('--frames', type=int, default=8)
  a = p.parse_args()

  wav = ss_encode.load_audio(a.input)[:(a.frames + 1) * ss_encode.FRAME_SAMPLES]
  system = MagentaRTSystem(size='mrt3_base', bits=None, temperature=1.0, top_k=1, cfg_scales=CFG)
  ss = system._sampler.spectrostream
  codes = ss.waveform_to_codes_layer.layer(
      sl.Sequence.from_values(mx.array(wav[None])), training=False).values
  codes = np.array(codes[0])[:, :8]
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
