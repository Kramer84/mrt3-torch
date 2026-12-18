"""How much quality lower-precision weights would cost: fake-quantize, compare logits with fp16.

The fp16 model samples 250 frames (drums, 10 s of the reference clip); each quantized variant is
then teacher-forced on the same tokens. Weights are rounded and stored back in fp16, so this
measures quality only, not speed. Needs MRT3_HOME and tests/data/reference.npz (with enc_codes):

    MRT3_HOME=... uv run python tools/quant_eval.py
"""
import gc, sys, numpy as np, torch
from mrt3_torch import config as C, depthformer as D
from mrt3_torch.checkpoint import Checkpoint
r = np.load('tests/data/reference.npz')
m = D.Depthformer(Checkpoint(device='cuda'))
cfg = C.DEFAULT_CFG
T = 250
frames = [torch.tensor(C.input_tokens(r['style'].tolist(), f.tolist(), 1, cfg), device='cuda') for f in r['enc_codes'][:T]]

def run(forced_seq=None, seed=0):
  m.reset(); g = torch.Generator(device='cuda').manual_seed(seed)
  toks, logits = [], []
  for t, f in enumerate(frames):
    out = m.step(f, 1.0, 30, g, None if forced_seq is None else forced_seq[t])
    toks.append(out - C.NUM_RESERVED_TOKENS - torch.arange(12, device='cuda') * C.CODEBOOK_SIZE)
    logits.append(torch.stack(m.logits).clone())
  return torch.stack(toks), torch.stack(logits)  # [T,12], [T,12,1024]

def compare(name, base_tok, base_lg, lg):
  p, q = torch.log_softmax(base_lg / 1.0, -1), torch.log_softmax(lg, -1)
  kl = (p.exp() * (p - q)).sum(-1)                                     # nats, per position
  top1 = (base_lg.argmax(-1) == lg.argmax(-1)).float()
  # how likely the quantized model finds the tokens fp16 actually sampled (top-k 30 sampling)
  def topk_p(l):
    l = l.masked_fill(l < l.topk(30, -1).values[..., -1:], float('-inf'))
    return torch.softmax(l, -1).gather(-1, base_tok[..., None])[..., 0]
  ratio = (topk_p(lg) / topk_p(base_lg))
  print(f'{name:22s} top-1 agree {top1.mean():.3f} | KL mean {kl.mean():.4f} nats, p99 {kl.flatten().quantile(.99):.3f} '
        f'| coarse levels 0-3 top-1 {top1[:, :4].mean():.3f} KL {kl[:, :4].mean():.4f} | p(sampled) ratio median {ratio.median():.3f}')

def weights():
  """(tensor, input axis) for every matrix in the model."""
  out = []
  for o in gc.get_objects():
    if isinstance(o, D.Dense):
      out.append((o, 'w', 1 if o.tall else 0))
    elif isinstance(o, D.Attention):
      out.append((o, 'o', 0))
  return out

def fake_quant(w, axis, bits, group):
  x = w.float().transpose(0, axis) if axis else w.float()  # input dim first
  i, o = x.shape
  g = i if group is None else group
  x = x.reshape(i // g, g, o)
  qmax = 2 ** (bits - 1) - 1
  s = x.abs().amax(1, keepdim=True).clamp_min(1e-8) / qmax
  y = (torch.round(x / s).clamp(-qmax - 1, qmax) * s).reshape(i, o)
  return (y.transpose(0, axis) if axis else y).to(w.dtype).contiguous()

base_tok, base_lg = run()
_, again = run(base_tok)
compare('fp16 vs itself (check)', base_tok, base_lg, again)
orig = {id(o): getattr(o, a).cpu() for o, a, _ in weights()}  # CPU: no room for a second copy on the GPU
for bits, group in ((8, None), (8, 64), (4, 64), (4, 32)):
  for o, a, ax in weights():
    getattr(o, a).copy_(fake_quant(orig[id(o)].cuda(), ax, bits, group))
  _, lg = run(base_tok)
  compare(f'int{bits} ' + ('per-channel' if group is None else f'group {group}'), base_tok, base_lg, lg)
  for o, a, _ in weights():
    getattr(o, a).copy_(orig[id(o)])
