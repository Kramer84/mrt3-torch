"""The command line end to end on the CPU: tiny random depthformer, stand-in codec."""
import numpy as np
import pytest
import soundfile as sf
import tiny
import torch

from mrt3_torch import accompany
from mrt3_torch import config as C


class FrameCodec:
  """Codes hold the frame's level; decode drops the lookahead frame, as codec.Codec does."""

  def __init__(self, ck):
    pass

  def encode(self, wav, levels):
    level = wav.view(-1, C.FRAME_SAMPLES * 2).abs().amax(1)
    return (level * 1000).round().long()[:, None].expand(-1, levels)

  def decode(self, codes):
    return (codes[:-1, :1] / 1000).repeat_interleave(C.FRAME_SAMPLES, 0).expand(-1, 2).float()


@pytest.fixture
def run(monkeypatch, tmp_path):
  monkeypatch.setattr(accompany, 'Checkpoint', lambda path, dev: tiny.TinyCheckpoint(dev))
  monkeypatch.setattr(accompany, 'Codec', FrameCodec)
  loads = []

  class Model(accompany.Depthformer):
    def __init__(self, *args, **kwargs):
      loads.append(1)
      super().__init__(*args, **kwargs)
  monkeypatch.setattr(accompany, 'Depthformer', Model)

  def go(wav, *args, sr=C.SAMPLE_RATE):
    sf.write(tmp_path / 'take.wav', wav, sr)
    accompany.main([str(tmp_path / 'take.wav'), '--out', str(tmp_path / 'out'), *args], dev='cpu')
    return tmp_path / 'out', loads
  return go


@pytest.mark.parametrize('samples', [1, 1919, 1920, 1921, 5 * 1920 + 700])
def test_part_and_mix_are_as_long_as_the_input(run, samples):
  out, _ = run(np.full(samples, 0.1))
  for name in ('take_drums.wav', 'take_drums_mix.wav'):
    assert sf.info(out / name).frames == samples


def test_resampled_and_shortened_input(run):
  out, _ = run(np.full(44100, 0.1), '--seconds', '0.55', sr=44100)
  assert sf.info(out / 'take_drums.wav').frames == 26400


def test_last_partial_frame_is_heard(run, monkeypatch):
  """A hit in the last 40 ms reaches the model, at its own frame."""
  seen = []
  monkeypatch.setattr(accompany, 'generate', lambda model, codes, *a: seen.append(codes) or codes.repeat(1, 2)[:, :12])
  wav = np.zeros(3 * 1920 + 500)
  wav[-100:] = 0.5
  out, _ = run(wav)
  assert seen[0][:, 0].tolist() == [0, 0, 0, 500, 0]
  part = sf.read(out / 'take_drums.wav')[0]
  assert np.abs(part[:3 * 1920]).max() == 0 and np.abs(part[3 * 1920:]).min() > 0.2


def test_roles_and_takes_share_one_model_and_keep_every_file(run):
  wav = np.random.RandomState(0).uniform(-0.3, 0.3, 6 * 1920)
  out, loads = run(wav, '--role', 'drums', '--role', 'bass', '--takes', '2')
  stems = ['take_drums', 'take_drums_seed1', 'take_bass', 'take_bass_seed1']
  assert sorted(p.name for p in out.iterdir()) == sorted(
      s + end for s in stems for end in ('.wav', '_mix.wav', '_codes.npy'))
  assert len(loads) == 1
  codes = {s: np.load(out / f'{s}_codes.npy') for s in stems}
  assert len({c.tobytes() for c in codes.values()}) == 4

  # A part does not depend on what the same run generated before it.
  run(wav, '--role', 'bass', '--seed', '1')
  np.testing.assert_array_equal(np.load(out / 'take_bass_seed1_codes.npy'), codes['take_bass_seed1'])


def test_combined_role_names_make_plain_file_names():
  assert accompany.output_stem('riff', 'bass+drums', 0) == 'riff_bass-drums'
  assert accompany.output_stem('riff', 'bass+drums', 4) == 'riff_bass-drums_seed4'


def test_decode_chunks_join_without_gaps():
  codes = torch.arange(700)[:, None].expand(-1, 12)
  whole = FrameCodec(None).decode(codes)
  assert torch.equal(accompany.decode_chunked(FrameCodec(None), codes), whole)
