"""MRT3 depthformer (2.3B encoder / temporal decoder / depth decoder), step mode, batch 1.

Semantics follow magenta_rt/mlx (MagentaRTA2A config, sequence_layers):
- primer_hybrid norms: x + post_norm(block(pre_norm(x))), RMSNorm eps 1e-6 with scale.
- attention: no bias, q scaled by 1/sqrt(128), RoPE (half split, wavelength 1e4) on q and k,
  window of the current key plus 50 past keys, one learned sink logit per head (zero value).
- temporal self-attention: distance-aware dropout kept at inference
  (probabilities times 1 - max(0, 0.999 - 0.9**distance), no renormalisation).
- FFN: dense+bias, gelu (tanh), dense+bias.
Weights are stored in fp16 (the 1070 has 8 GB); norms, softmax and the residual stream are fp32.

On CUDA, `step` replays one CUDA graph per frame: eager PyTorch launches ~7700 small kernels per
frame, and on an old CPU the launches cost 3x the GPU time. So every state update is in place,
and nothing in a step reads a GPU value back to the CPU.
"""
import math

import torch
import torch.nn.functional as F

from .int8 import Q8Linear
from .config import (CODEBOOK_SIZE, DAD_ALPHA, DAD_RATE, MULAN_VOCAB, NUM_CODEBOOKS,
                     NUM_RESERVED_TOKENS, REGULAR_CHANNEL_SIZES, WINDOW)

P = 'params/depthformer/'


class Dense:
  """y = x @ w + b for one vector, w in fp16 (cuBLAS) or int8 (`int8.py`)."""

  def __init__(self, ck, prefix, bias=True, shape=None, int8=False, w=None):
    if w is None:
      w = ck.get(prefix + '/kernel')
    if shape is not None:
      w = w.reshape(shape)
    b = ck.get(prefix + '/bias').to(ck.device) if bias else None
    self.q8 = Q8Linear(w.to(ck.device), b) if int8 else None
    if int8:
      return
    # cuBLAS gemv on the 1070: x @ W is fastest for wide matrices, F.linear on W^T for tall ones
    # (FFN output 8192 -> 3072: 0.42 vs 0.70 ms).
    self.tall = w.shape[0] > w.shape[1]
    self.w = (w.T.contiguous() if self.tall else w).to(ck.device, ck.dtype)
    self.b = b

  def window(self, x, lo, hi):
    """Output columns lo..hi only (one codebook's logits)."""
    if self.q8 is not None:
      return self.q8(x, lo, hi)
    assert not self.tall
    return (x.to(self.w.dtype) @ self.w[:, lo:hi]).float() + self.b[lo:hi]

  def __call__(self, x):
    if self.q8 is not None:
      return self.q8(x)
    x = x.to(self.w.dtype)
    y = (F.linear(x, self.w) if self.tall else x @ self.w).float()
    return y if self.b is None else y + self.b


def rms_norm(x, scale, eps=1e-6):
  return F.rms_norm(x, x.shape[-1:], scale, eps)


def layer_norm(x, scale, bias, eps=1e-6):
  return F.layer_norm(x, x.shape[-1:], scale, bias, eps)


class Rope:
  def __init__(self, head_dim, device):
    half = head_dim // 2
    self.inv = 1.0e4 ** (-torch.arange(half, dtype=torch.float32, device=device) * 2 / head_dim)

  def angles(self, pos):
    """(cos, sin) for one position; computed once and shared by every attention at that position."""
    ang = pos * self.inv
    return torch.cos(ang), torch.sin(ang)

  def __call__(self, x, cs):  # x [H, hd], cs from angles()
    c, s = cs
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


class KVCache:
  """The last `size` keys and values, oldest first; empty slots are masked. Updated in place."""

  def __init__(self, heads, size, head_dim, device):
    self.k = torch.zeros(heads, size, head_dim, device=device)
    self.v = torch.zeros_like(self.k)
    self.valid = torch.zeros(size, dtype=torch.bool, device=device)

  def push(self, k, v):  # k, v [H, hd]
    for buf, new in ((self.k, k), (self.v, v)):
      buf[:, :-1] = buf[:, 1:].clone()
      buf[:, -1] = new
    self.valid[:-1] = self.valid[1:].clone()
    self.valid[-1:].fill_(True)

  def put(self, slot, k, v):
    """Writes slot `slot` (caches whose fill order is fixed, like the depth decoder's)."""
    self.k[:, slot], self.v[:, slot] = k, v
    self.valid[slot:slot + 1].fill_(True)

  def clear(self):
    self.k.zero_(), self.v.zero_(), self.valid.zero_()

  def tensors(self):
    return [self.k, self.v, self.valid]


class Attention:
  def __init__(self, ck, prefix, sink, rope, dad_keep=None, int8=False):
    dim, heads, hd = ck.get(prefix + '/attention/query_projection/kernel').shape
    shp = (dim, heads * hd)
    # Separate q, k, v: one fused [dim, 3 * dim] gemv is slower on the 1070 than three square ones.
    self.q = Dense(ck, prefix + '/attention/query_projection', bias=False, shape=shp, int8=int8)
    self.k = Dense(ck, prefix + '/attention/key_projection', bias=False, shape=shp, int8=int8)
    self.v = Dense(ck, prefix + '/attention/value_projection', bias=False, shape=shp, int8=int8)
    self.o = Dense(ck, None, bias=False, int8=int8,
                   w=ck.get(prefix + '/output_projection/kernel').reshape(shp).T.contiguous())
    self.sink = ck.get(prefix + '/attention/sink_scalars').to(ck.device) if sink else None
    self.heads, self.hd, self.rope, self.dad_keep = heads, hd, rope, dad_keep

  def push_kv(self, cache, src, cs, slot=None):
    k = self.rope(self.k(src).view(self.heads, self.hd), cs)
    v = self.v(src).view(self.heads, self.hd)
    cache.push(k, v) if slot is None else cache.put(slot, k, v)

  def self_attend(self, x, cache, cs, slot=None):
    self.push_kv(cache, x, cs, slot)
    return self.attend(x, cache, cs)

  def attend(self, x, cache, cs):
    q = self.rope(self.q(x).view(self.heads, self.hd), cs) / math.sqrt(self.hd)
    logits = torch.einsum('hd,hkd->hk', q, cache.k).masked_fill(~cache.valid, -1e9)
    if self.sink is not None:
      logits = torch.cat([self.sink[:, None], logits], 1)
    p = torch.softmax(logits.float(), -1)
    if self.dad_keep is not None:
      p = p * self.dad_keep
    if self.sink is not None:
      p = p[:, 1:]
    out = torch.einsum('hk,hkd->hd', p, cache.v).reshape(-1)
    return self.o(out)


class FFN:
  def __init__(self, ck, prefix, int8=False):
    self.l1 = Dense(ck, prefix + '/ffn_layer1', int8=int8)
    self.l2 = Dense(ck, prefix + '/ffn_layer2', int8=int8)

  def __call__(self, x):
    return self.l2(F.gelu(self.l1(x), approximate='tanh'))


class Block:
  """One sub-block with its primer_hybrid norms."""

  def __init__(self, ck, prefix):
    self.pre = ck.get(prefix + '/pre_norm/scale').to(ck.device)
    self.post = ck.get(prefix + '/post_norm/scale').to(ck.device)

  def __call__(self, x, fn):
    return x + rms_norm(fn(rms_norm(x, self.pre)), self.post)


def dad_keep(alpha, device):
  # Columns: sink, then keys oldest..newest; the newest key has distance 0, the sink WINDOW + 1.
  d = torch.arange(WINDOW + 1, -1, -1, dtype=torch.float32, device=device)
  return 1.0 - torch.clamp(DAD_RATE - alpha ** d, min=0.0)


def layer_count(ck, prefix):
  """How many transformer layers `<prefix>x_layers_<i>/` the checkpoint holds."""
  n = len(prefix + 'x_layers_')
  return 1 + max(int(k[n:].split('/')[0]) for k in ck.keys() if k.startswith(prefix + 'x_layers_'))


class Depthformer:
  """Layer counts and widths come from the checkpoint, so a small random one can test the code."""

  def __init__(self, ck, dad_alpha=DAD_ALPHA, int8=False):
    """int8: weight matrices in 8 bits (int8.py), about 1.5x faster; embedding tables stay fp16."""
    dev = ck.device
    self.dev = dev
    self.rope = rope = Rope(128, dev)
    self.depth_cs = [rope.angles(torch.tensor(float(i), device=dev)) for i in range(NUM_CODEBOOKS)]
    enc = P + 'encoder/body/'
    self.mulan = ck.get(enc + 'layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding').to(dev, ck.dtype)
    self.mulan_adapter = Dense(ck, enc + 'layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter', bias=False, int8=int8)
    self.regular = ck.get(enc + 'layers_1/branched_regular_embedder/regular_embedder/embedding').to(dev, ck.dtype)
    self.reg_offsets = torch.tensor([0] + REGULAR_CHANNEL_SIZES[:-1], device=dev).cumsum(0)
    self.mulan_offsets = torch.arange(NUM_CODEBOOKS, device=dev) * MULAN_VOCAB
    self.enc_layers = []
    for i in range(layer_count(ck, enc + 'transformer/')):
      p = f'{enc}transformer/x_layers_{i}/'
      self.enc_layers.append((Block(ck, p + 'self_attention'),
                              Attention(ck, p + 'self_attention', True, rope, int8=int8),
                              Block(ck, p + 'ffn'), FFN(ck, p + 'ffn', int8)))
    self.enc_ln = (ck.get(enc + 'encoder_ln/scale').to(dev), ck.get(enc + 'encoder_ln/bias').to(dev))

    dec = P + 'decoder/'
    self.dec_emb = ck.get(dec + 'decoder_embedding/embedding/embedding').to(dev, ck.dtype)
    self.emb_scale = math.sqrt(self.dec_emb.shape[1])
    keep = dad_keep(dad_alpha, dev)
    self.tmp_layers = []
    for i in range(layer_count(ck, dec + 'temporal_body/transformer/')):
      p = f'{dec}temporal_body/transformer/x_layers_{i}/'
      self.tmp_layers.append((Block(ck, p + 'self_attention'),
                              Attention(ck, p + 'self_attention', True, rope, keep, int8),
                              Block(ck, p + 'cross_attention'),
                              Attention(ck, p + 'cross_attention', True, rope, int8=int8),
                              Block(ck, p + 'ffn'), FFN(ck, p + 'ffn', int8)))
    dp = dec + 'depth_body/'
    self.depth_adapter = Dense(ck, dp + 'depth_input_adapter', bias=False, int8=int8)
    self.depth_layers = []
    for i in range(layer_count(ck, dp + 'transformer/')):
      p = f'{dp}transformer/x_layers_{i}/'
      self.depth_layers.append((Block(ck, p + 'self_attention'),
                                Attention(ck, p + 'self_attention', False, rope, int8=int8),
                                Block(ck, p + 'ffn'), FFN(ck, p + 'ffn', int8)))
    self.final_ln = (ck.get(dp + 'final_ln/scale').to(dev), ck.get(dp + 'final_ln/bias').to(dev))
    self.to_logits = Dense(ck, dp + 'to_logits', int8=int8)

    new = lambda att, size=WINDOW + 1: KVCache(att.heads, size, att.hd, dev)
    self.enc_cache = [new(layer[1]) for layer in self.enc_layers]
    self.self_cache = [new(layer[1]) for layer in self.tmp_layers]
    self.cross_cache = [new(layer[3]) for layer in self.tmp_layers]
    self.depth_cache = [new(layer[1], NUM_CODEBOOKS) for layer in self.depth_layers]
    self.prev = torch.zeros(NUM_CODEBOOKS, dtype=torch.long, device=dev)  # SOS id 0
    self.pos = torch.zeros((), device=dev)  # frame index, for RoPE
    self.use_graph = torch.device(dev).type == 'cuda'
    self.graph = None
    self.reset()

  def state(self):
    """Every tensor a step changes (frame to frame)."""
    caches = self.enc_cache + self.self_cache + self.cross_cache
    return [t for c in caches for t in c.tensors()] + [self.prev, self.pos]

  def reset(self):
    for c in self.enc_cache + self.self_cache + self.cross_cache:
      c.clear()
    self.prev.zero_(), self.pos.zero_()
    self.t = 0

  def embed_inputs(self, tokens):
    """tokens [24] already offset (musiccoca 12, audio 8, role 1, cfg 3) -> [3072]."""
    mc = self.mulan[tokens[:12] + self.mulan_offsets].float().sum(0)
    mc = self.mulan_adapter(mc)
    reg = self.regular[tokens[12:] + self.reg_offsets].float().mean(0)
    return (mc + reg) / 2

  def encode(self, tokens):
    x = self.embed_inputs(tokens)
    for (b1, att, b2, ffn), cache in zip(self.enc_layers, self.enc_cache):
      x = b1(x, lambda h, att=att, cache=cache: att.self_attend(h, cache, self.cs))
      x = b2(x, ffn)
    return layer_norm(x, *self.enc_ln)

  def temporal(self, enc_out):
    x = (self.dec_emb[self.prev].float() * self.emb_scale).mean(0)
    for (b1, sa_att, b2, ca_att, b3, ffn), sc, cc in zip(self.tmp_layers, self.self_cache, self.cross_cache):
      x = b1(x, lambda h, att=sa_att, cache=sc: att.self_attend(h, cache, self.cs))
      ca_att.push_kv(cc, enc_out, self.cs)
      x = b2(x, lambda h, att=ca_att, cache=cc: att.attend(h, cache, self.cs))
      x = b3(x, ffn)
    return x

  def depth(self, h, temperature, top_k, noise, forced):
    """noise [12, 1024] uniform draws; forced [12] codebook indices, -1 to sample."""
    for c in self.depth_cache:
      c.clear()
    out, self.logits = [], []  # logits kept for inspection (tests): one [1024] window per level
    for level in range(NUM_CODEBOOKS):
      x = self.depth_adapter(h)
      for (b1, att, b2, ffn), cache in zip(self.depth_layers, self.depth_cache):
        x = b1(x, lambda y, att=att, cache=cache, level=level:
               att.self_attend(y, cache, self.depth_cs[level], slot=level))
        x = b2(x, ffn)
      lo = NUM_RESERVED_TOKENS + level * CODEBOOK_SIZE
      x = layer_norm(x, *self.final_ln)
      logits = self.to_logits.window(x, lo, lo + CODEBOOK_SIZE)
      logits = torch.tanh(logits / 30.0) * 30.0
      self.logits.append(logits)
      idx = torch.where(forced[level] >= 0, forced[level], sample(logits, temperature, top_k, noise[level]))
      tok = lo + idx
      out.append(tok)
      h = self.dec_emb.index_select(0, tok.view(1))[0].float() * self.emb_scale  # a 0-d index would sync
    return torch.stack(out)

  def _step(self, tokens, temperature, top_k, noise, forced):
    self.cs = self.rope.angles(self.pos)
    out = self.depth(self.temporal(self.encode(tokens)), temperature, top_k, noise, forced)
    self.prev.copy_(out)
    self.pos.add_(1)
    return out

  def _capture(self, temperature, top_k):
    saved = [t.clone() for t in self.state()]
    self.g_tokens = torch.zeros(24, dtype=torch.long, device=self.dev)
    self.g_noise = torch.rand(NUM_CODEBOOKS, CODEBOOK_SIZE, device=self.dev)
    self.g_forced = torch.full((NUM_CODEBOOKS,), -1, dtype=torch.long, device=self.dev)
    args = (self.g_tokens, temperature, top_k, self.g_noise, self.g_forced)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm-up, as torch.cuda.graph requires
      for _ in range(2):
        self._step(*args)
    torch.cuda.current_stream().wait_stream(side)
    self.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(self.graph):
      self.g_out = self._step(*args)
    self.graph_key = (temperature, top_k)
    for t, v in zip(self.state(), saved):  # undo the warm-up and capture steps
      t.copy_(v)

  @torch.inference_mode()
  def step(self, tokens, temperature=1.0, top_k=30, generator=None, forced=None):
    """One 40 ms frame: input tokens [24] -> output tokens [12] (vocabulary ids).

    forced: [12] codebook indices to output instead of sampling (-1: sample).
    """
    if forced is None:
      forced = torch.full((NUM_CODEBOOKS,), -1, dtype=torch.long, device=self.dev)
    noise = torch.rand(NUM_CODEBOOKS, CODEBOOK_SIZE, device=self.dev, generator=generator)
    self.t += 1
    if not self.use_graph:
      return self._step(tokens, temperature, top_k, noise, forced)
    if self.graph is None or self.graph_key != (temperature, top_k):
      self._capture(temperature, top_k)
    self.g_tokens.copy_(tokens), self.g_noise.copy_(noise), self.g_forced.copy_(forced)
    self.graph.replay()
    return self.g_out.clone()


def sample(logits, temperature, top_k, u):
  """Gumbel-max over the top-k logits; u: uniform draws shaped like logits."""
  logits = logits / max(temperature, 1e-6)
  if top_k:
    kth = torch.topk(logits, top_k).values[-1]
    logits = logits.masked_fill(logits < kth, float('-inf'))
  return torch.argmax(logits - torch.log(-torch.log(u.clamp(1e-20, 1.0))))
