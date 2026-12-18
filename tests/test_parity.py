"""Parity with Google's MLX implementation (reference from tools/make_reference.py).

Needs the checkpoint (MRT3_HOME), a CUDA GPU and the reference file (MRT3_REFERENCE,
default tests/data/reference.npz, not committed: it holds 40 ms of audio from GuitarSet).
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from mrt3_torch import config as C

REF = Path(os.environ.get('MRT3_REFERENCE', Path(__file__).parent / 'data/reference.npz'))
pytestmark = pytest.mark.skipif(not (REF.exists() and torch.cuda.is_available()),
                                reason='needs the reference file and a GPU')


@pytest.fixture(scope='module')
def ref():
  return np.load(REF)


@pytest.fixture(scope='module')
def codec():
  from mrt3_torch.checkpoint import Checkpoint
  from mrt3_torch.codec import Codec
  return Codec(Checkpoint(device='cuda'))


def test_encoder_codes_match(ref, codec):
  codes = codec.encode(torch.from_numpy(ref['enc_wav']).cuda()).cpu().numpy()
  want = ref['enc_codes']  # 10 s, encoder loaded from the checkpoint (make_reference.py --codec-only)
  t = min(len(codes), len(want))
  # Coarse levels decide everything downstream; fine levels may flip on float noise.
  assert (codes[:t, :4] == want[:t, :4]).mean() > 0.95
  assert (codes[:t] == want[:t]).mean() > 0.8


def test_decoder_matches(ref, codec):
  out = codec.decode(torch.from_numpy(ref['codes']).cuda()).cpu().numpy()
  want = ref['decoded']  # the layer decoder also drops the lookahead frame: same length, same alignment
  assert out.shape == want.shape
  assert np.abs(out - want).max() / np.abs(want).max() < 1e-2  # measured 1e-3


@pytest.mark.parametrize('int8', [False, True], ids=['fp16', 'int8'])
def test_reference_tokens_rank_top(ref, int8):
  """Teacher-forced on the reference tokens, our logits should pick the same token.

  Free-running greedy output is not compared: the reference runs in bfloat16, so a near-tie
  flips once and every later token differs.
  """
  from mrt3_torch.checkpoint import Checkpoint
  from mrt3_torch.depthformer import Depthformer
  model = Depthformer(Checkpoint(device='cuda'), int8=int8)
  cfg = dict(zip(('musiccoca', 'audio', 'role'), ref['cfg'].tolist()))
  ranks = []
  for frame, want in zip(ref['codes'], ref['tokens']):
    idx = torch.tensor([int(w) - C.NUM_RESERVED_TOKENS - i * C.CODEBOOK_SIZE for i, w in enumerate(want)], device='cuda')
    toks = torch.tensor(C.input_tokens(ref['style'].tolist(), frame.tolist(), int(ref['role']), cfg), device='cuda')
    model.step(toks, 1.0, 1, forced=idx)
    ranks += [int((lg > lg[i]).sum()) for lg, i in zip(model.logits, idx)]
  ranks = np.array(ranks)
  assert (ranks == 0).mean() > 0.85  # measured 90/96 on GuitarSet 00_Rock2-85-F
  assert ranks.max() < 5


def test_chunked_codec_matches_whole(codec):
  from mrt3_torch.accompany import decode_chunked, encode_chunked
  g = torch.Generator().manual_seed(0)
  wav = (0.1 * torch.randn(300 * C.FRAME_SAMPLES, 2, generator=g)).cuda()
  whole = codec.encode(wav)
  assert (encode_chunked(codec, wav) == whole).float().mean() > 0.99
  a, b = decode_chunked(codec, whole), codec.decode(whole)
  assert a.shape == b.shape
  assert (a - b).abs().max() < 1e-3 * b.abs().max()
