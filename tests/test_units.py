import math

import torch

from mrt3_torch import config as C
from mrt3_torch.codec import istft, stft


def test_stft_istft_round_trip():
  # 'reverse_causal' analysis + causal overlap-add is exact (no delay) once Nyquist is absent.
  n = 8 * C.FRAME_SAMPLES
  t = torch.arange(n) / C.SAMPLE_RATE
  wav = torch.stack([torch.sin(2 * math.pi * 440 * t), 0.5 * torch.sin(2 * math.pi * 1000 * t)], 1)
  spec = stft(wav)  # [1, 4, T4, 480]
  assert spec.shape == (1, 4, n // 480, 480)
  out = istft(spec[0].permute(1, 2, 0))
  # The first and last hops lack an overlapping neighbour frame.
  assert torch.allclose(out[480:-480], wav[480:-480], atol=1e-4)


def test_cfg_tokens_follow_the_official_bins():
  # magenta_rt.mlx.system.discretize_cfg: round((clamp(v) - min) / step), plus offset 6.
  assert C.cfg_token('musiccoca', 1.4) == 12 + 6
  assert C.cfg_token('audio', 0.6) == 6 + 6
  assert C.cfg_token('role', 3.6) == 23 + 6
  assert C.cfg_token('role', 99) == 25 + 6
  assert C.cfg_token('audio', -5) == 0 + 6


def test_input_tokens_layout():
  toks = C.input_tokens([-1] * 12, list(range(8)), 1, C.DEFAULT_CFG)
  assert len(toks) == 24
  assert toks[:12] == [6] * 12            # masked style -> dropout row
  assert toks[12:20] == list(range(7, 15))
  assert toks[20] == 8                    # drums
