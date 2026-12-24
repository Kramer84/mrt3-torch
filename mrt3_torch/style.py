"""MusicCoCa style tokens from text or audio, with the TFLite files of the MRT3 release.

Follows magenta_rt/musiccoca.py (Apache-2.0): audio is mono-averaged, resampled to 16 kHz, cut
into 10 s clips (the last one zero padded), embedded, averaged, L2-normalised and quantized to
12 RVQ tokens. Text embeddings go through the release's mapper into the audio embedding space, as
upstream's generate command does for its prompts (`use_mapper=True`).
"""
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from scipy.signal import resample_poly

from .checkpoint import mrt3_home

CLIP = 160000  # 10 s at 16 kHz


def _interp(path):
  i = Interpreter(model_path=str(path))
  i.allocate_tensors()
  return i


def _run(interp, *inputs):
  for d, x in zip(interp.get_input_details(), inputs):
    interp.set_tensor(d['index'], np.asarray(x, d['dtype']).reshape(d['shape']))
  interp.invoke()
  return interp.get_tensor(interp.get_output_details()[0]['index']).reshape(-1).astype(np.float32)


def _l2(x):
  n = np.linalg.norm(x)
  return x / n if n > 0 else x


class MusicCoCa:
  def __init__(self, resource_dir=None):
    self.dir = Path(resource_dir or mrt3_home() / 'resources/musiccoca')

  def embed_audio(self, wav, sample_rate):
    """wav [N] or [N, C] float -> 768-d embedding."""
    mono = wav.mean(-1) if wav.ndim == 2 else wav
    if sample_rate != 16000:
      g = np.gcd(int(sample_rate), 16000)
      mono = resample_poly(mono, 16000 // g, int(sample_rate) // g)
    prep, enc = _interp(self.dir / 'audio_preprocessor.tflite'), _interp(self.dir / 'music_encoder.tflite')
    embs = []
    for i in range(0, len(mono), CLIP):
      clip = np.zeros(CLIP, np.float32)
      part = mono[i:i + CLIP]
      clip[:len(part)] = part
      embs.append(_run(enc, _run(prep, clip)))
    return _l2(np.mean(embs, 0))

  def embed_text(self, text, seed=0):
    """Text -> 768-d embedding in the audio space; seed: the mapper's noise input (upstream default 0)."""
    import sentencepiece
    sp = sentencepiece.SentencePieceProcessor(model_file=str(self.dir / 'spm.model'))
    ids = [1] + sp.EncodeAsIds(text.lower())[:127]
    pad = np.ones(128, np.float32)
    pad[:len(ids)] = 0
    ids = ids + [0] * (128 - len(ids))
    interp = _interp(self.dir / 'text_encoder.tflite')
    inputs = {d['dtype']: d for d in interp.get_input_details()}
    interp.set_tensor(inputs[np.int32]['index'], np.array(ids, np.int32).reshape(inputs[np.int32]['shape']))
    interp.set_tensor(inputs[np.float32]['index'], pad.reshape(inputs[np.float32]['shape']))
    interp.invoke()
    emb = interp.get_tensor(interp.get_output_details()[0]['index']).reshape(-1).astype(np.float32)
    noise = np.random.RandomState(seed).randn(*emb.shape)
    return _l2(_run(_interp(self.dir / 'mapper.tflite'), emb, noise))  # takes the unnormalised embedding

  def tokenize(self, emb):
    """768-d embedding -> 12 tokens."""
    return _run(_interp(self.dir / 'pretrained_vector_quantizer.tflite'), _l2(emb))[:12].astype(np.int64)
