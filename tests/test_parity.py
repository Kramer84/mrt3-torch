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
  codes = codec.encode(torch.from_numpy(ref['wav']).cuda()).cpu().numpy()
  t = len(ref['codes'])
  # Coarse levels decide everything downstream; fine levels may flip on float noise.
  assert (codes[:t, :4] == ref['codes'][:, :4]).mean() > 0.95
  assert (codes[:t] == ref['codes']).mean() > 0.8


def test_decoder_matches(ref, codec):
  out = codec.decode(torch.from_numpy(ref['codes']).cuda()).cpu().numpy()
  want = ref['decoded'][C.FRAME_SAMPLES:C.FRAME_SAMPLES + len(out)]  # layer mode keeps the lookahead frame
  n = min(len(out), len(want))
  err = np.abs(out[:n] - want[:n]).max() / (np.abs(want[:n]).max() + 1e-9)
  assert err < 1e-2


def test_greedy_tokens_match(ref):
  from mrt3_torch.checkpoint import Checkpoint
  from mrt3_torch.depthformer import Depthformer
  model = Depthformer(Checkpoint(device='cuda'))
  cfg = dict(zip(('musiccoca', 'audio', 'role'), ref['cfg'].tolist()))
  got = []
  for frame in ref['codes'][:len(ref['tokens'])]:
    toks = torch.tensor(C.input_tokens(ref['style'].tolist(), frame.tolist(), int(ref['role']), cfg), device='cuda')
    got.append(model.step(toks, 1.0, 1).cpu().numpy())
  got = np.array(got)
  # fp16 weights vs fp32 reference: an argmax tie can flip and the paths then diverge,
  # so compare the first frame fully and the rest loosely.
  assert (got[0] == ref['tokens'][0]).all()
  assert (got == ref['tokens']).mean() > 0.7


def test_chunked_codec_matches_whole(codec):
  from mrt3_torch.accompany import decode_chunked, encode_chunked
  g = torch.Generator().manual_seed(0)
  wav = (0.1 * torch.randn(300 * C.FRAME_SAMPLES, 2, generator=g)).cuda()
  whole = codec.encode(wav)
  assert (encode_chunked(codec, wav) == whole).float().mean() > 0.99
  a, b = decode_chunked(codec, whole), codec.decode(whole)
  assert a.shape == b.shape
  assert (a - b).abs().max() < 1e-3 * b.abs().max()
