"""int8 kernel: same result as a float64 matmul on the dequantized weights."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')


@pytest.mark.parametrize('i, o', [(3072, 3072), (8192, 3072), (1024, 12295), (768, 3072)])
def test_kernel_matches_dequantized_matmul(i, o):
  from mrt3_torch.int8 import Q8Linear
  g = torch.Generator(device='cuda').manual_seed(0)
  w = torch.randn(i, o, device='cuda', generator=g) * 0.02
  b = torch.randn(o, device='cuda', generator=g)
  x = torch.randn(i, device='cuda', generator=g)
  lin = Q8Linear(w, b)
  want = x.double() @ lin.dequantized().double() + b.double()
  got = lin(x).double()
  assert (got - want).abs().max() < 1e-4 * want.abs().max()
  lo, hi = 7, 7 + 1024 if o > 2000 else o  # a window of rows, as for one codebook's logits
  assert torch.allclose(lin(x, lo, hi).double(), want[lo:hi], rtol=0, atol=1e-4 * want.abs().max().item())


def test_rounding_error_is_at_most_half_a_step():
  from mrt3_torch.int8 import GROUP, Q8Linear
  w = torch.randn(256, 64, device='cuda')
  lin = Q8Linear(w)
  step = lin.s.repeat_interleave(GROUP, 1).T  # [in, out]
  assert ((lin.dequantized() - w).abs() <= step / 2 + 1e-7).all()
