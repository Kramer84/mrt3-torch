"""A tiny random depthformer checkpoint: the real parameter names, small matrices, no Google weights.

Both the port (tests/test_long_stream.py) and Google's MLX code (tools/make_tiny_reference.py) load
it, so every step-to-step mechanism can be compared on a CPU, over streams longer than the window.
"""
import numpy as np

HEAD_DIM = 128
TEMPORAL = dict(layers=2, dim=128, ffn=192, heads=2)  # encoder and temporal decoder
DEPTH = dict(layers=2, dim=64, ffn=128, heads=1)  # narrower than TEMPORAL, or upstream drops the adapter
MULAN_DIM = 64
FRAMES = 160  # over three windows of 51 frames
STYLE = [3, 517, 88, 1000, 12, 640] + [-1] * 6
ROLE = 1


def params(seed=0):
  """{checkpoint key: float32 array}, drawn from numpy's frozen RandomState stream."""
  rng = np.random.RandomState(seed)
  out = {}

  def normal(key, *shape, std):
    out['params/depthformer/' + key] = (rng.standard_normal(shape) * std).astype(np.float32)

  def dense(key, i, o, bias=True):
    normal(key + '/kernel', i, o, std=i ** -0.5)
    if bias:
      normal(key + '/bias', o, std=0.1)

  def scale(key, dim, bias=False):
    out[f'params/depthformer/{key}/scale'] = (1 + 0.2 * rng.standard_normal(dim)).astype(np.float32)
    if bias:
      normal(key + '/bias', dim, std=0.1)

  def attention(key, dim, heads, sink):
    scale(key + '/pre_norm', dim)
    scale(key + '/post_norm', dim)
    for name in ('query', 'key', 'value'):
      # Wide queries and keys: sharp attention, so that a wrong key, position or mask shows.
      normal(f'{key}/attention/{name}_projection/kernel', dim, heads, HEAD_DIM, std=2.5 * dim ** -0.5)
    normal(key + '/output_projection/kernel', dim, heads, HEAD_DIM, std=HEAD_DIM ** -0.5)
    if sink:
      normal(key + '/attention/sink_scalars', heads, std=1.0)

  def transformer(key, spec, sink, cross=False):
    for i in range(spec['layers']):
      p = f'{key}/transformer/x_layers_{i}/'
      attention(p + 'self_attention', spec['dim'], spec['heads'], sink)
      if cross:
        attention(p + 'cross_attention', spec['dim'], spec['heads'], sink)
      scale(p + 'ffn/pre_norm', spec['dim'])
      scale(p + 'ffn/post_norm', spec['dim'])
      dense(p + 'ffn/ffn_layer1', spec['dim'], spec['ffn'])
      dense(p + 'ffn/ffn_layer2', spec['ffn'], spec['dim'])

  dim = TEMPORAL['dim']
  enc = 'encoder/body/'
  normal(enc + 'layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding',
         12 * 1031, MULAN_DIM, std=1.0)
  dense(enc + 'layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter', MULAN_DIM, dim, bias=False)
  normal(enc + 'layers_1/branched_regular_embedder/regular_embedder/embedding', 8448, dim, std=5.0)
  transformer('encoder/body', TEMPORAL, sink=True)
  scale(enc + 'encoder_ln', dim, bias=True)
  normal('decoder/decoder_embedding/embedding/embedding', 12294, dim, std=dim ** -0.5)
  transformer('decoder/temporal_body', TEMPORAL, sink=True, cross=True)
  dense('decoder/depth_body/depth_input_adapter', dim, DEPTH['dim'], bias=False)
  transformer('decoder/depth_body', DEPTH, sink=False)
  scale('decoder/depth_body/final_ln', DEPTH['dim'], bias=True)
  dense('decoder/depth_body/to_logits', DEPTH['dim'], 12294)
  return out


def input_codes(frames=FRAMES, seed=1):
  """[frames, 8] input codec codes."""
  return np.random.RandomState(seed).randint(0, 1024, (frames, 8))


class TinyCheckpoint:
  """Stands in for mrt3_torch.checkpoint.Checkpoint."""

  def __init__(self, device='cpu', dtype=None, seed=0):
    import torch  # not needed by tools/make_tiny_reference.py, whose environment has no torch
    self.params = params(seed)
    self.device, self.dtype = torch.device(device), dtype or torch.float32

  def get(self, key):
    import torch
    return torch.from_numpy(self.params[key])

  def keys(self):
    return self.params.keys()
