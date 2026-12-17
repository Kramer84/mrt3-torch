"""MRT3 depthformer (2.3B encoder / temporal decoder / depth decoder), step mode, batch 1.

Semantics follow magenta_rt/mlx (MagentaRTA2A config, sequence_layers):
- primer_hybrid norms: x + post_norm(block(pre_norm(x))), RMSNorm eps 1e-6 with scale.
- attention: no bias, q scaled by 1/sqrt(128), RoPE (half split, wavelength 1e4) on q and k,
  window of the current key plus 50 past keys, one learned sink logit per head (zero value).
- temporal self-attention: distance-aware dropout kept at inference
  (probabilities times 1 - max(0, 0.999 - 0.9**distance), no renormalisation).
- FFN: dense+bias, gelu (tanh), dense+bias.
Weights are stored in fp16 (the 1070 has 8 GB); norms, softmax and the residual stream are fp32.
"""
import math

import torch
import torch.nn.functional as F

from .config import (CODEBOOK_SIZE, DAD_ALPHA, DAD_RATE, MULAN_VOCAB, NUM_CODEBOOKS,
                     NUM_RESERVED_TOKENS, REGULAR_CHANNEL_SIZES, WINDOW)

P = 'params/depthformer/'


class Dense:
  def __init__(self, ck, prefix, bias=True, shape=None):
    w = ck.get(prefix + '/kernel')
    if shape is not None:
      w = w.reshape(shape)
    self.w = w.to(ck.device, ck.dtype)
    self.b = ck.get(prefix + '/bias').to(ck.device) if bias else None

  def __call__(self, x):
    y = (x.to(self.w.dtype) @ self.w).float()
    return y if self.b is None else y + self.b


def rms_norm(x, scale, eps=1e-6):
  return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * scale


def layer_norm(x, scale, bias, eps=1e-6):
  return F.layer_norm(x, x.shape[-1:], scale, bias, eps)


class Rope:
  def __init__(self, head_dim, device):
    half = head_dim // 2
    self.inv = 1.0e4 ** (-torch.arange(half, dtype=torch.float32, device=device) * 2 / head_dim)

  def __call__(self, x, pos):  # x [H, hd]
    ang = pos * self.inv
    s, c = torch.sin(ang), torch.cos(ang)
    x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


class KVCache:
  """The last `size` keys and values, oldest first; empty slots are masked."""

  def __init__(self, heads, size, head_dim, device):
    self.k = torch.zeros(heads, size, head_dim, device=device)
    self.v = torch.zeros_like(self.k)
    self.n = 0

  def push(self, k, v):  # k, v [H, hd]
    self.k = torch.cat([self.k[:, 1:], k[:, None]], 1)
    self.v = torch.cat([self.v[:, 1:], v[:, None]], 1)
    self.n = min(self.n + 1, self.k.shape[1])


class Attention:
  def __init__(self, ck, prefix, dim, heads, sink, rope, dad_keep=None):
    hd = 128
    shp = (dim, heads * hd)
    self.q = Dense(ck, prefix + '/attention/query_projection', bias=False, shape=shp)
    self.k = Dense(ck, prefix + '/attention/key_projection', bias=False, shape=shp)
    self.v = Dense(ck, prefix + '/attention/value_projection', bias=False, shape=shp)
    self.o = ck.get(prefix + '/output_projection/kernel').reshape(shp).T.contiguous().to(ck.device, ck.dtype)
    self.sink = ck.get(prefix + '/attention/sink_scalars').to(ck.device) if sink else None
    self.heads, self.hd, self.rope, self.dad_keep = heads, hd, rope, dad_keep

  def push_kv(self, cache, src, pos):
    k = self.rope(self.k(src).view(self.heads, self.hd), pos)
    cache.push(k, self.v(src).view(self.heads, self.hd))

  def attend(self, x, cache, pos):
    q = self.rope(self.q(x).view(self.heads, self.hd), pos) / math.sqrt(self.hd)
    logits = torch.einsum('hd,hkd->hk', q, cache.k)
    size = cache.k.shape[1]
    if cache.n < size:
      logits[:, :size - cache.n] = -1e9
    if self.sink is not None:
      logits = torch.cat([self.sink[:, None], logits], 1)
    p = torch.softmax(logits.float(), -1)
    if self.dad_keep is not None:
      p = p * self.dad_keep
    if self.sink is not None:
      p = p[:, 1:]
    out = torch.einsum('hk,hkd->hd', p, cache.v).reshape(-1)
    return (out.to(self.o.dtype) @ self.o).float()


class FFN:
  def __init__(self, ck, prefix):
    self.l1 = Dense(ck, prefix + '/ffn_layer1')
    self.l2 = Dense(ck, prefix + '/ffn_layer2')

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


class Depthformer:
  def __init__(self, ck, dad_alpha=DAD_ALPHA):
    dev = ck.device
    self.dev = dev
    rope = Rope(128, dev)
    enc = P + 'encoder/body/'
    self.mulan = ck.get(enc + 'layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding').to(dev, ck.dtype)
    self.mulan_adapter = Dense(ck, enc + 'layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter', bias=False)
    self.regular = ck.get(enc + 'layers_1/branched_regular_embedder/regular_embedder/embedding').to(dev, ck.dtype)
    self.reg_offsets = torch.tensor([0] + REGULAR_CHANNEL_SIZES[:-1], device=dev).cumsum(0)
    self.mulan_offsets = torch.arange(NUM_CODEBOOKS, device=dev) * MULAN_VOCAB
    self.enc_layers = []
    for i in range(10):
      p = f'{enc}transformer/x_layers_{i}/'
      self.enc_layers.append((Block(ck, p + 'self_attention'),
                              Attention(ck, p + 'self_attention', 3072, 24, True, rope),
                              Block(ck, p + 'ffn'), FFN(ck, p + 'ffn')))
    self.enc_ln = (ck.get(enc + 'encoder_ln/scale').to(dev), ck.get(enc + 'encoder_ln/bias').to(dev))

    dec = P + 'decoder/'
    self.dec_emb = ck.get(dec + 'decoder_embedding/embedding/embedding').to(dev, ck.dtype)
    keep = dad_keep(dad_alpha, dev)
    self.tmp_layers = []
    for i in range(10):
      p = f'{dec}temporal_body/transformer/x_layers_{i}/'
      self.tmp_layers.append((Block(ck, p + 'self_attention'),
                              Attention(ck, p + 'self_attention', 3072, 24, True, rope, keep),
                              Block(ck, p + 'cross_attention'),
                              Attention(ck, p + 'cross_attention', 3072, 24, True, rope),
                              Block(ck, p + 'ffn'), FFN(ck, p + 'ffn')))
    dp = dec + 'depth_body/'
    self.depth_adapter = Dense(ck, dp + 'depth_input_adapter', bias=False)
    self.depth_layers = []
    for i in range(6):
      p = f'{dp}transformer/x_layers_{i}/'
      self.depth_layers.append((Block(ck, p + 'self_attention'),
                                Attention(ck, p + 'self_attention', 1024, 8, False, rope),
                                Block(ck, p + 'ffn'), FFN(ck, p + 'ffn')))
    self.final_ln = (ck.get(dp + 'final_ln/scale').to(dev), ck.get(dp + 'final_ln/bias').to(dev))
    self.to_logits = Dense(ck, dp + 'to_logits')
    self.reset()

  def reset(self):
    new = lambda: KVCache(24, WINDOW + 1, 128, self.dev)
    self.enc_cache = [new() for _ in self.enc_layers]
    self.self_cache = [new() for _ in self.tmp_layers]
    self.cross_cache = [new() for _ in self.tmp_layers]
    self.t = 0
    self.prev = torch.zeros(NUM_CODEBOOKS, dtype=torch.long, device=self.dev)  # SOS id 0

  def embed_inputs(self, tokens):
    """tokens [24] already offset (musiccoca 12, audio 8, role 1, cfg 3) -> [3072]."""
    mc = self.mulan[tokens[:12] + self.mulan_offsets].float().sum(0)
    mc = self.mulan_adapter(mc)
    reg = self.regular[tokens[12:] + self.reg_offsets].float().mean(0)
    return (mc + reg) / 2

  def encode(self, tokens):
    x = self.embed_inputs(tokens)
    for (b1, att, b2, ffn), cache in zip(self.enc_layers, self.enc_cache):
      def sa(h, att=att, cache=cache):
        att.push_kv(cache, h, self.t)
        return att.attend(h, cache, self.t)
      x = b1(x, sa)
      x = b2(x, ffn)
    return layer_norm(x, *self.enc_ln)

  def temporal(self, enc_out):
    x = (self.dec_emb[self.prev].float() * math.sqrt(3072)).mean(0)
    for (b1, sa_att, b2, ca_att, b3, ffn), sc, cc in zip(self.tmp_layers, self.self_cache, self.cross_cache):
      def sa(h, att=sa_att, cache=sc):
        att.push_kv(cache, h, self.t)
        return att.attend(h, cache, self.t)
      x = b1(x, sa)
      ca_att.push_kv(cc, enc_out, self.t)
      x = b2(x, lambda h, att=ca_att, cache=cc: att.attend(h, cache, self.t))
      x = b3(x, ffn)
    return x

  def depth(self, h, temperature, top_k, generator, forced=None):
    caches = [KVCache(8, NUM_CODEBOOKS, 128, self.dev) for _ in self.depth_layers]
    out = []
    for level in range(NUM_CODEBOOKS):
      x = self.depth_adapter(h)
      for (b1, att, b2, ffn), cache in zip(self.depth_layers, caches):
        def sa(y, att=att, cache=cache, level=level):
          att.push_kv(cache, y, level)
          return att.attend(y, cache, level)
        x = b1(x, sa)
        x = b2(x, ffn)
      lo = NUM_RESERVED_TOKENS + level * CODEBOOK_SIZE
      x = layer_norm(x, *self.final_ln)
      w, b = self.to_logits.w[:, lo:lo + CODEBOOK_SIZE], self.to_logits.b[lo:lo + CODEBOOK_SIZE]
      logits = (x.to(w.dtype) @ w).float() + b
      logits = torch.tanh(logits / 30.0) * 30.0
      if forced is not None and forced[level] >= 0:
        idx = forced[level]
      else:
        idx = sample(logits, temperature, top_k, generator)
      tok = lo + idx
      out.append(tok)
      h = self.dec_emb[tok].float() * math.sqrt(3072)
    return torch.stack(out)

  @torch.inference_mode()
  def step(self, tokens, temperature=1.0, top_k=30, generator=None, forced=None):
    """One 40 ms frame: input tokens [24] -> output tokens [12] (vocabulary ids)."""
    enc_out = self.encode(tokens)
    h = self.temporal(enc_out)
    out = self.depth(h, temperature, top_k, generator, forced)
    self.prev = out
    self.t += 1
    return out


def sample(logits, temperature, top_k, generator):
  logits = logits / max(temperature, 1e-6)
  if top_k:
    kth = torch.topk(logits, top_k).values[-1]
    logits = logits.masked_fill(logits < kth, float('-inf'))
  u = torch.rand(logits.shape, device=logits.device, generator=generator).clamp_(1e-20, 1.0)
  return torch.argmax(logits - torch.log(-torch.log(u)))
