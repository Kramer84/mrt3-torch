"""int8 weights with one fp32 scale per 64 inputs, and the matrix-vector kernel that reads them.

Batch-1 inference reads every weight once per frame, so its speed is set by weight bytes: int8
halves fp16's. The kernel (compiled at first use with NVRTC, bundled with PyTorch; no compiler
needed) dequantizes in registers and fuses what the fp16 path does in separate kernels: it reads
the fp32 input, adds the bias and writes fp32.

Quality (tools/quant_eval.py): 96.8 % of argmax choices equal fp16's, KL 0.0009 nats.
"""
import torch

GROUP = 64  # inputs per scale; a lane reads 16 int8 weights, 4 lanes share a scale
WARPS = 8   # rows per block, one warp per row

KERNEL = r'''
extern "C" __global__ void gemv_q8(const float* __restrict__ x, const signed char* __restrict__ w,
                                   const float* __restrict__ s, const float* __restrict__ bias,
                                   float* __restrict__ y, int in, int rows) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int4* wr = reinterpret_cast<const int4*>(w + (size_t)row * in);
  const float* sr = s + (size_t)row * (in >> 6);
  const float4* xv = reinterpret_cast<const float4*>(x);
  float acc = 0.f;
  for (int c = lane; c < (in >> 4); c += 32) {
    int4 q = __ldg(wr + c);
    const signed char* b = reinterpret_cast<const signed char*>(&q);
    float p = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float4 xj = __ldg(xv + c * 4 + j);
      p += b[4 * j] * xj.x + b[4 * j + 1] * xj.y + b[4 * j + 2] * xj.z + b[4 * j + 3] * xj.w;
    }
    acc += p * __ldg(sr + (c >> 2));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
  if (lane == 0) y[row] = acc + bias[row];
}
'''

_kernel = None


def kernel():
  global _kernel
  if _kernel is None:
    _kernel = torch.cuda._compile_kernel(KERNEL, 'gemv_q8')
  return _kernel


def quantize(w):
  """w [in, out] (x @ w layout), any float dtype -> (q int8 [out, in], scales fp32 [out, in / 64])."""
  i, o = w.shape
  assert i % GROUP == 0, f'input size {i} is not a multiple of {GROUP}'
  g = w.float().T.reshape(o, i // GROUP, GROUP)
  s = g.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
  q = torch.round(g / s).clamp_(-127, 127).to(torch.int8)
  return q.reshape(o, i).contiguous(), s[..., 0].contiguous()


class Q8Linear:
  """y = x @ w + b for a single vector x, with w held as int8."""

  def __init__(self, w, b=None):
    self.q, self.s = quantize(w)
    self.b = torch.zeros(self.q.shape[0], device=w.device) if b is None else b.float().contiguous()
    kernel()

  def __call__(self, x, lo=0, hi=None):
    """x [in] fp32 -> y [hi - lo] fp32: output rows lo..hi only (e.g. one logits window)."""
    hi = self.q.shape[0] if hi is None else hi
    x = x.float().contiguous()
    assert x.dim() == 1 and x.shape[0] == self.q.shape[1], x.shape
    y = torch.empty(hi - lo, device=x.device)
    rows, n = hi - lo, self.q.shape[1]
    kernel()(grid=((rows + WARPS - 1) // WARPS, 1, 1), block=(32 * WARPS, 1, 1),
             args=[x, self.q[lo:hi], self.s[lo:hi], self.b[lo:hi], y, n, rows])
    return y

  def dequantized(self):
    """w [in, out] as the kernel sees it (for tests)."""
    o, i = self.q.shape
    return (self.q.float().reshape(o, i // GROUP, GROUP) * self.s[..., None]).reshape(o, i).T
