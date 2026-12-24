"""MusicCoCa text path with stand-in models: which arrays reach which TFLite file (no downloads)."""
import sys
import types

import numpy as np
import pytest

from mrt3_torch import style

DIM = 768


class FakeInterpreter:
  """Has the input signature of one TFLite file; records its inputs, returns a fixed output."""

  def __init__(self, dtypes, output):
    self.dtypes, self.output, self.inputs = dtypes, output, {}

  def get_input_details(self):
    size = DIM if len(self.dtypes) == 2 and self.dtypes[0] == self.dtypes[1] else 128
    return [{'index': i, 'dtype': d, 'shape': np.array([1, size])} for i, d in enumerate(self.dtypes)]

  def get_output_details(self):
    return [{'index': 99}]

  def set_tensor(self, index, value):
    assert value.dtype == self.dtypes[index]
    self.inputs[index] = value.copy()

  def invoke(self):
    pass

  def get_tensor(self, index):
    return self.output[None]


@pytest.fixture
def models(monkeypatch):
  rng = np.random.RandomState(7)
  fakes = {
      'text_encoder.tflite': FakeInterpreter([np.int32, np.float32], 5 * rng.randn(DIM).astype(np.float32)),
      'mapper.tflite': FakeInterpreter([np.float32, np.float32], 3 * rng.randn(DIM).astype(np.float32)),
  }
  monkeypatch.setattr(style, '_interp', lambda path: fakes[path.name])

  class Vocab:
    def __init__(self, model_file):
      pass

    def EncodeAsIds(self, text):
      assert text == text.lower()
      return [10, 11, 12]
  monkeypatch.setitem(sys.modules, 'sentencepiece', types.SimpleNamespace(SentencePieceProcessor=Vocab))
  return fakes


def test_text_goes_through_the_mapper(models, tmp_path):
  emb = style.MusicCoCa(tmp_path).embed_text('Funk Drums')
  enc, mapper = models['text_encoder.tflite'], models['mapper.tflite']
  assert enc.inputs[0][0, :5].tolist() == [1, 10, 11, 12, 0]
  assert enc.inputs[1][0].tolist() == [0] * 4 + [1] * 124
  np.testing.assert_array_equal(mapper.inputs[0][0], enc.output)  # raw, not normalised
  np.testing.assert_array_equal(mapper.inputs[1][0], np.random.RandomState(0).randn(DIM).astype(np.float32))
  np.testing.assert_allclose(emb, mapper.output / np.linalg.norm(mapper.output), rtol=1e-6)


def test_mapper_noise_follows_the_seed(models, tmp_path):
  style.MusicCoCa(tmp_path).embed_text('funk', seed=3)
  want = np.random.RandomState(3).randn(DIM).astype(np.float32)
  np.testing.assert_array_equal(models['mapper.tflite'].inputs[1][0], want)
