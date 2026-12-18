"""SpectroStream codec (48 kHz stereo <-> 25 Hz RVQ codes), whole-sequence ("layer") mode.

Layout inside the conv stacks is NCHW with H = time (STFT frames, 4 per code frame) and
W = frequency. Padding follows sequence_layers: time 'semicausal' = (max(k - s, 0), rest),
frequency as configured in magenta_rt/mlx/spectrostream/modeling.py
(stft_spectrostream_40ms_generic_48khz_stereo_config).

The decoder, inverse STFT and quantizer lookup are adapted from the PyTorch MRT2 backend in
magenta/magenta-realtime PR #117 (Apache-2.0). The encoder, STFT and RVQ encoding are new.
"""
import math

import torch
import torch.nn.functional as F

HOP, FRAME = 480, 960
RATIOS = ((1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1))
ENC_CHANNELS = (32, 64, 64, 128, 128, 128, 256, 256)  # base conv, then after each encoder block
LOOKAHEAD = 1    # decoder lookahead in code frames
TIME_STRIDE = 4  # STFT frames per code frame
S = 'params/soundstream/'


def _w(ck, key):  # HWIO -> OIHW
  return ck.get(key).permute(3, 2, 0, 1).contiguous().to(ck.device)


class Conv:
  """Conv2D, time 'semicausal', frequency padded (fl, fr)."""

  def __init__(self, ck, prefix, strides=(1, 1), freq_pad=None):
    self.w, self.b = _w(ck, prefix + '/kernel'), ck.get(prefix + '/bias').to(ck.device)
    kt, kf = self.w.shape[2:]
    st, sf = strides
    tl = max(kt - st, 0)
    if freq_pad is None:
      pf = max(kf - sf, 0)
      freq_pad = (pf // 2, pf - pf // 2)
    self.pad = (*freq_pad, tl, kt - 1 - tl)
    self.strides = strides

  def __call__(self, x):
    return F.conv2d(F.pad(x, self.pad), self.w, self.b, stride=self.strides)


class TConv:
  """sequence_layers Conv2DTranspose (time causal, freq same)."""

  def __init__(self, ck, prefix, strides):
    self.w, self.b = _w(ck, prefix + '/kernel'), ck.get(prefix + '/bias').to(ck.device)
    self.s = strides
    kt, kf = self.w.shape[2:]
    tl, tr = kt - 1, strides[0] - 1
    total = kf + strides[1] - 2
    fl = kf - 1 if strides[1] > kf - 1 else math.ceil(total / 2)
    self.pad = (fl, total - fl, tl, tr)

  def __call__(self, x):
    b, c, t, f = x.shape
    st, sf = self.s
    if st > 1 or sf > 1:
      y = x.new_zeros(b, c, (t - 1) * st + 1, (f - 1) * sf + 1)
      y[:, :, ::st, ::sf] = x
      x = y
    return F.conv2d(F.pad(x, self.pad), self.w, self.b)


class EncUnit:
  """elu -> conv 3x3 -> elu -> strided conv, plus avgpool / 1x1 shortcut."""

  def __init__(self, ck, prefix, cin, cout, strides):
    kt, kf = max(3, 2 * strides[0]), max(3, 2 * strides[1])
    self.a = Conv(ck, f'{prefix}/conv2d_3x3/conv')
    name = f'conv2d_{kt}x{kf}_a' if strides != (1, 1) else 'conv2d_3x3_a'
    self.b = Conv(ck, f'{prefix}/{name}/conv', strides)
    self.strides = strides
    self.short = Conv(ck, f'{prefix}/shortcut_layer/conv1x1/conv') if cin != cout else None

  def __call__(self, x):
    y = self.b(F.elu(self.a(F.elu(x))))
    s = x
    if self.strides != (1, 1):
      st, sf = self.strides
      s = F.avg_pool2d(F.pad(s, (0, 0, 0, st - 1)) if st > 1 else s, self.strides)
      s = s[:, :, :y.shape[2]]
    if self.short is not None:
      s = self.short(s)
    return y + s


class DecUnit:
  """Transposed residual unit (spectrostream.conv2d_residual_unit, transposed=True)."""

  def __init__(self, ck, prefix, cin, cout, strides):
    self.strides = tuple(strides)
    kt, kf = max(3, 2 * strides[0]), max(3, 2 * strides[1])
    if self.strides == (1, 1):
      self.first = Conv(ck, f'{prefix}/conv2d_3x3_a/conv')
    else:
      self.first = TConv(ck, f'{prefix}/conv2dtranspose_{kt}x{kf}/conv', strides)
    self.second = Conv(ck, f'{prefix}/conv2d_3x3/conv')
    self.short = Conv(ck, f'{prefix}/shortcut_layer/conv1x1/conv') if cin != cout else None

  def __call__(self, x):
    y = self.second(F.elu(self.first(F.elu(x))))
    s = x if self.short is None else self.short(x)
    if self.strides != (1, 1):
      s = s.repeat_interleave(self.strides[0], 2).repeat_interleave(self.strides[1], 3)
    return y + s


def stft(wav):
  """[N, 2] float -> [1, 4, T*4, 480]: channels (L re, L im, R re, R im), Nyquist dropped.

  'reverse_causal' framing: frame i covers samples [480 i, 480 i + 960), zero padded at the end.
  """
  x = F.pad(wav.T, (0, FRAME - HOP))
  frames = x.unfold(-1, FRAME, HOP)[:, :wav.shape[0] // HOP]  # [2, T4, 960]
  window = torch.hann_window(FRAME, periodic=True, device=wav.device)
  z = torch.fft.rfft(frames * window, n=FRAME)[..., :HOP]  # [2, T4, 480]
  return torch.stack([z.real, z.imag], 1).reshape(1, 4, z.shape[1], HOP)


def istft_window(device):
  n = torch.arange(FRAME, dtype=torch.float64)
  w = 0.5 - 0.5 * torch.cos(2 * math.pi * n / FRAME)
  denom = (w ** 2).view(-1, HOP).sum(0).repeat(FRAME // HOP)
  return (w / denom).float().to(device)


def istft(feats):
  """[T4, 480, 4] -> [T4 * 480, 2] (causal overlap-add)."""
  f = F.pad(feats.float(), (0, 0, 0, 1))
  z = torch.complex(f[..., 0::2], f[..., 1::2])  # [T4, 481, 2]
  frames = torch.fft.irfft(z, n=FRAME, dim=1).permute(2, 0, 1) * istft_window(feats.device)
  out = frames[..., :HOP].clone()
  out[:, 1:] += frames[:, :-1, HOP:]
  return out.reshape(2, -1).T


class Encoder:
  def __init__(self, ck):
    e = S + 'encoder/'
    self.base = Conv(ck, e + 'base_conv_first/conv')
    self.blocks = [EncUnit(ck, f'{e}encoder_{i}', ENC_CHANNELS[i], ENC_CHANNELS[i + 1], RATIOS[i])
                   for i in range(6)]
    self.block6 = EncUnit(ck, e + 'encoder_6', 512, 256, RATIOS[6])
    self.bottleneck = EncUnit(ck, e + 'bottleneck', 256, 256, (1, 1))
    self.last = Conv(ck, e + 'output_convs/conv1x1_last/conv')
    self.b1 = Conv(ck, e + 'output_convs/shortcut_layer/conv1x1_b1/conv')
    self.b2 = Conv(ck, e + 'output_convs/shortcut_layer/conv1x1_b2/conv')

  def __call__(self, spec):
    """[1, 4, T4, 480] -> [T, 256] embeddings."""
    x = torch.cat([spec[:, :2], spec[:, 2:]], 0)  # two channel groups, shared weights
    x = self.base(x)
    for blk in self.blocks:
      x = blk(x)
    x = torch.cat([x[:1], x[1:]], 1)  # [1, 512, T, 5]
    x = self.bottleneck(self.block6(x))
    t = x.shape[2]
    x = x.permute(0, 2, 3, 1).reshape(1, t, -1)  # flatten (freq, channel) row-major
    x = x.permute(0, 2, 1)[..., None]  # 1x1 convs as dense: [1, 1280, T, 1]
    y = self.last(x) + self.b2(F.elu(self.b1(F.elu(x))))
    return y[0, :, :, 0].T


class Decoder:
  def __init__(self, ck):
    d = S + 'decoder/'
    self.in_main = Conv(ck, d + 'input_layer/conv1x1_first/conv')
    self.in_b1 = Conv(ck, d + 'input_layer/shortcut_layer/conv1x1_b1/conv')
    self.in_b2 = Conv(ck, d + 'input_layer/shortcut_layer/conv1x1_b2/conv')
    self.in_res = DecUnit(ck, d + 'input_layers_residual_unit', 512, 512, (1, 1))
    chans = [512, 1024, 256, 256, 256, 128, 128, 64]
    self.blocks, cin = [], 512
    for i, st in enumerate(RATIOS[::-1]):
      self.blocks.append(DecUnit(ck, f'{d}decoder_{i}', cin, chans[i + 1], st))
      cin = chans[i + 1] if i > 0 else chans[i + 1] // 2
    self.out = Conv(ck, d + 'output_layer/base_conv_last/conv')

  def __call__(self, emb):
    """[T, 256] -> [T * 4, 480, 4] spectrogram features."""
    t = emb.shape[0]
    x = emb.T[None, :, :, None]
    x = self.in_main(x) + self.in_b2(F.elu(self.in_b1(x)))  # [1, 2560, T, 1]
    x = x[..., 0].view(1, 5, 512, t).permute(0, 2, 3, 1)  # [1, 512, T, 5]
    x = self.blocks[0](self.in_res(x))
    g = x.shape[1] // 2
    x = torch.cat([x[:, :g], x[:, g:]], 0)
    for blk in self.blocks[1:]:
      x = blk(x)
    x = self.out(F.elu(x))  # [2, 2, T4, 480]
    return torch.cat([x[:1], x[1:]], 1)[0].permute(1, 2, 0)


class Codec:
  def __init__(self, ck):
    self.codebooks = ck.get(S + 'quantizer/embedding').to(ck.device)  # [64, 1024, 256]
    self.encoder = Encoder(ck)
    self.decoder = Decoder(ck)

  def quantize(self, emb, levels):
    codes, r = [], emb
    for cb in self.codebooks[:levels]:
      d = (r * r).sum(-1, keepdim=True) - 2 * r @ cb.T + (cb * cb).sum(-1)
      c = d.argmin(-1)
      r = r - cb[c]
      codes.append(c)
    return torch.stack(codes, -1)

  @torch.inference_mode()
  def encode(self, wav, levels=8):
    """[N, 2] 48 kHz, N a multiple of 1920 -> codes [N / 1920, levels]."""
    return self.quantize(self.encoder(stft(wav)), levels)

  @torch.inference_mode()
  def decode(self, codes):
    """codes [T, L] -> [(T - 1) * 1920, 2]; output frame i is aligned with code frame i."""
    emb = self.codebooks[torch.arange(codes.shape[1], device=codes.device), codes.long()].sum(-2)
    feats = self.decoder(emb)[LOOKAHEAD * TIME_STRIDE:]
    return istft(feats)
