"""The step-to-step code against Google's MLX code on a tiny random model (CPU, no Google weights).

tests/test_parity.py compares the real model for 8 frames only; the attention window is 51 frames.
This covers 160: eviction from the key/value windows, positions, sinks, distance-aware dropout,
the feedback of output tokens and `reset()`. Reference: tools/make_tiny_reference.py.
"""
import json
from pathlib import Path

import pytest
import tiny
import torch

from mrt3_torch import config as C
from mrt3_torch.depthformer import Depthformer

LEVEL_START = C.NUM_RESERVED_TOKENS + C.CODEBOOK_SIZE * torch.arange(C.NUM_CODEBOOKS)


@pytest.fixture(scope='module')
def model():
  torch.manual_seed(0)
  return Depthformer(tiny.TinyCheckpoint())


@pytest.fixture(scope='module')
def reference():
  return torch.tensor(json.loads((Path(__file__).parent / 'tiny_reference.json').read_text()))


def inputs():
  return [torch.tensor(C.input_tokens(tiny.STYLE, codes, tiny.ROLE, C.DEFAULT_CFG))
          for codes in tiny.input_codes().tolist()]


def test_every_frame_picks_the_reference_tokens(model, reference):
  assert len(reference) == tiny.FRAMES > 3 * (C.WINDOW + 1)
  model.reset()
  gaps = []  # how far the reference's token is below our best logit
  for tokens, want in zip(inputs(), reference):
    idx = want - LEVEL_START
    model.step(tokens, 1.0, 1, forced=idx)
    logits = torch.stack(model.logits)
    gaps.append(logits.amax(-1) - logits.gather(-1, idx[:, None])[:, 0])
  gaps = torch.stack(gaps)
  assert gaps.max() < 1e-3, f'first differing frame: {int((gaps.amax(1) >= 1e-3).nonzero()[0])}'


def test_reset_starts_a_fresh_stream(model):
  """The command line makes several parts with one model: none may hear the previous one."""
  def run(frames=60):
    model.reset()
    g = torch.Generator().manual_seed(0)
    return torch.stack([model.step(t, 1.0, 30, g) for t in inputs()[:frames]])
  first = run()
  assert torch.equal(run(), first)
