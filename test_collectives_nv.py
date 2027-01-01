"""Four-GPU examples and checks. Run with SPEC=0 NO_MEMORY_PLANNER=1 NOOPT=1 DEV=NV venv/bin/python test_collectives_nv.py -v"""
import unittest
import numpy as np
from tinygrad import Tensor, UOp, dtypes, kernel
from tinygrad.device import Buffer
from tinygrad.helpers import DEV
from collective_ops import ring_allgather, ring_reducescatter
from collective_matmuls import allgather_matmul, reducescatter_matmul

D = 4
mesh, rank = UOp.mesh((D,), "NV"), UOp.range(D, 0)

def upload(data):
  x = UOp.new_buffer(data.shape, {np.int32:dtypes.int, np.float32:dtypes.float}[data.dtype.type], mesh)
  for buf, shard in zip(x.base.buffer.bufs, data, strict=True):
    buf.ensure_allocated().copy_from(Buffer("NPY", shard.nbytes, opaque=memoryview(shard).cast('B')))
  return x

def download(x, shape, dtype):
  return np.stack([np.frombuffer(b.as_memoryview(), dtype) for b in x.base.buffer.bufs]).reshape(shape)

def flags(*dims):
  # The protocol is one-shot. Each invocation starts with unpublished flags.
  return upload(np.zeros((D,*dims,D), np.int32))

def overlap_ns(trace):
  # Use lane zero from each warp. Communication has D-1 hops, compute has D tiles.
  times = download(trace, trace.shape, np.uint64)[...,0].astype(np.int64)
  return [int(sum(max(0, min(b,d)-max(a,c)) for a,b in comm[:-1] for c,d in compute)) for comm, compute in times]

@unittest.skipUnless(DEV.device == "NV", "requires four peer-accessible NV devices")
class TestCollectivesNV(unittest.TestCase):
  def check(self, output, ref):
    t = Tensor(output)
    fn, bindings = t.export()
    program = Tensor.compile(fn)
    submit, = program.src
    kernels = submit.without_after.arg.hcq.kernels
    self.assertEqual([k[0] for k in kernels], list(mesh.physical_device))
    self.assertEqual(len({k[4] for k in kernels}), 1) # same compiled program on every GPU
    self.assertIsNotNone(kernels[0][4])               # compute, no copy commands
    Tensor.run(program, bindings)
    result = download(t.uop, ref.shape, ref.dtype)
    if ref.dtype == np.int32: np.testing.assert_array_equal(result, ref)
    else: np.testing.assert_allclose(result, ref, atol=3e-5, rtol=1e-5)

  def test_rank_only_in_placement(self):
    @kernel
    def elementwise(x, d): return x.index(d)*3+1
    data = np.arange(D*256, dtype=np.int32).reshape(D,256)
    self.check(elementwise(upload(data), rank)[0], data*3+1)

  def test_allgather(self):
    for offset in (0, 53):
      x = np.arange(D*8, dtype=np.int32).reshape(D,8)+offset
      self.check(ring_allgather(upload(x), rank, flags())[0], np.stack([x]*D))

  def test_reducescatter(self):
    for offset in (0, 53):
      x = np.arange(D*2*8, dtype=np.int32).reshape(D,2,8)+offset
      self.check(ring_reducescatter(upload(x), rank, flags())[0], np.stack(np.split(x.sum(0, dtype=np.int32), D, axis=1)))

  def matmul(self, scatter):
    rng = np.random.default_rng(42)
    for m,k,n,measure in ((9,17,11,False), (32,64,64,True)):
      a = rng.standard_normal((D,m,k), dtype=np.float32)
      b = rng.standard_normal((D,k,n*D if scatter else n), dtype=np.float32)
      trace = UOp.new_buffer((D,2,D,2,32), dtypes.u64, mesh) if measure else None
      if scatter:
        output = reducescatter_matmul(upload(a), upload(b), rank, flags(2), trace)[0]
        ref = np.stack(np.split((a@b).sum(0), D, axis=1))
      else:
        output = allgather_matmul(upload(a), upload(b), rank, flags(), trace)[0]
        ref = np.stack([a@w for w in b])
      self.assertEqual(output.shape, ref.shape)
      self.check(output, ref)
      if measure:
        overlap = overlap_ns(trace)
        print(f"{'ReduceScatter' if scatter else 'AllGather'} matmul overlap per rank (ns) {overlap}")
        self.assertGreater(min(overlap), 0)

  def test_allgather_matmul(self): self.matmul(False)
  def test_reducescatter_matmul(self): self.matmul(True)

if __name__ == "__main__": unittest.main()
