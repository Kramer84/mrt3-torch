"""Lazy reader for checkpoints/mrt3_base.safetensors (float32, JAX parameter names)."""
import os
from pathlib import Path

import torch
from safetensors import safe_open

FILE = 'checkpoints/mrt3_base.safetensors'


def mrt3_home() -> Path:
  return Path(os.environ.get('MRT3_HOME', Path.home() / 'Documents/Magenta/magenta-rt-v3'))


class Checkpoint:
  """`get(key)` returns a float32 CPU tensor; modules move it to `device` (big matrices in `dtype`)."""

  def __init__(self, path=None, device='cuda', dtype=torch.float16):
    path = Path(path) if path else mrt3_home() / FILE
    if not path.exists():
      raise FileNotFoundError(f'{path} not found: run tools/download.py or set MRT3_HOME')
    self._f = safe_open(str(path), framework='pt')
    self.device, self.dtype = torch.device(device), dtype

  def get(self, key):
    return self._f.get_tensor(key)

  def keys(self):
    return self._f.keys()
