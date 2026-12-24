"""Google's MLX depthformer on the tiny random checkpoint of tests/tiny.py -> tests/tiny_reference.json.

No Google weights and no GPU: a few seconds on any CPU with AVX2. Runs in a separate environment
with magenta-rt 3.0.0, sequence-layers 0.3, mlx 0.32.1 (mlx-cpu) and flax:

    <mlx-venv>/bin/python tools/make_tiny_reference.py

The model is upstream's own MagentaRTA2A configuration with smaller sizes and float32 arithmetic,
so the output does not hinge on bf16 near-ties. The JSON holds the greedy tokens of every frame.
"""
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
import sequence_layers.mlx as sl  # noqa: E402
from magenta_rt.mlx import load_weights as lw  # noqa: E402
from magenta_rt.mlx import model as model_configs  # noqa: E402

import tiny  # noqa: E402
from mrt3_torch import config as C  # noqa: E402


def nested(flat):
  out = {}
  for path, v in flat.items():
    *parents, leaf = path.split('/')
    d = out
    for k in parents:
      d = d.setdefault(k, {})
    d[leaf] = v
  return out


def tiny_spec(base, s):
  return dataclasses.replace(base, num_layers=s['layers'], model_dims=s['dim'], hidden_dims=s['ffn'],
                             num_heads=s['heads'], dim_per_head=tiny.HEAD_DIM)


class TinyA2A(model_configs.MagentaRTA2A):
  encoder_size = tiny_spec(model_configs.MagentaRTA2A.encoder_size, tiny.TEMPORAL)
  decoder_temporal_size = tiny_spec(model_configs.MagentaRTA2A.decoder_temporal_size, tiny.TEMPORAL)
  decoder_depth_size = tiny_spec(model_configs.MagentaRTA2A.decoder_depth_size, tiny.DEPTH)
  compute_dtype = mx.float32

  @property
  def input_configs(self):
    first, *rest = super().input_configs
    return (dataclasses.replace(first, embedding_size=tiny.MULAN_DIM), *rest)


def build():
  """Upstream's depthformer with the tiny weights, through upstream's own weight loader."""
  model = TinyA2A()

  class Holder:  # what load_weights touches of MagentaRTSampler
    depthformer = model.depthformer_config().make()
    spectrostream = None

    def parameters(self):
      return self.depthformer.parameters()

  holder = Holder()
  sampler = holder.depthformer.get_sampler_sequence_layer()
  spec = sl.ChannelSpec(shape=(model.input_num_channels,), dtype=mx.int32)
  constants = {'temperature': mx.array([1.0]), 'top_k': mx.array([1], dtype=mx.int32)}
  lw.materialize_deferred = lambda *a, **k: None  # done here: it steps the whole sampler, codec included
  x = sl.Sequence(mx.zeros((1, 1, model.input_num_channels), mx.int32), mx.ones((1, 1), dtype=mx.bool_))
  sampler.step(x, sampler.get_initial_state(1, spec, constants={}, training=False), training=False, constants=constants)
  tree = nested(tiny.params())
  tree['params']['soundstream'] = {}
  lw._load_jax_params = lambda path: tree
  lw.load_spectrostream_weights = lambda *a, **k: 0
  lw.convert_to_bf16 = lambda m: None
  lw.load_weights(holder, 'tiny', model.input_num_channels)
  return sampler, spec, constants


def main():
  sampler, spec, constants = build()
  state = sampler.get_initial_state(1, spec, constants={}, training=False)
  tokens = []
  for codes in tiny.input_codes().tolist():
    ids = C.input_tokens(tiny.STYLE, codes, tiny.ROLE, C.DEFAULT_CFG)
    block = sl.Sequence(mx.array([[ids]], dtype=mx.int32), mx.ones((1, 1), dtype=mx.bool_))
    out, state = sampler.step(block, state, training=False, constants=constants)
    tokens.append(out.values[0, 0].tolist())
  path = ROOT / 'tests/tiny_reference.json'
  path.write_text('[\n' + ',\n'.join(json.dumps(t) for t in tokens) + '\n]\n')
  print(f'wrote {len(tokens)} frames to {path}')


if __name__ == '__main__':
  main()
