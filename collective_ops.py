"""One-shot NV rings. Each launch requires fresh zeroed int32 flags on every rank.
See collective_schedules.py for bare schedules. See test_collectives_nv.py for GPU execution.
"""
from tinygrad.uop.ops import UOp, Ops, LowerInfo, graph_rewrite, PatternMatcher
from tinygrad import Tensor, kernel
from tinygrad.dtype import dtypes

def check_ring(x, d, wait, *dims):
  D = x.shape[0]
  assert D >= 2 and x.device.shape == (D,) and d.op is Ops.RANGE and d.vmax == D-1
  assert wait.device is x.device and wait.shape == (D,*dims,D) and wait.dtype == dtypes.int

# System scope pairs a peer's publication with a fresh load on every trip around BACKEDGE.
def lower_acquire(flag):
  code = '[&](){{ int v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"({0}) : "memory"); return v; }}()'
  return UOp.native(code, dtype=dtypes.int, fmt=True).call(flag)

def lower_release(store):
  return UOp.native('asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"({0}), "r"({1}) : "memory");', fmt=True).call(*store.src)

def publish(flag, *deps):
  return UOp(Ops.NATIVE, src=(flag.after(*deps).store(1),), arg=LowerInfo(lower_release))

def acquire(flag, loop):
  val = UOp(Ops.NATIVE, src=(flag.after(loop),), arg=LowerInfo(lower_acquire))
  return UOp(Ops.NOOP).backedge(loop, val.ne(1))

# wait[param][param.load()] indexes with a value in call scope, which ensures that the indexing itself occurs in call scope instead of being lifted.

@kernel
def ring_allgather(x, d, wait):
  check_ring(x, d, wait)
  D = x.shape[0]
  alloc = UOp.alloc(shape=(D, *x.shape), dtype=x.dtype, device=x.device)
  diag = alloc.index(d, d).store(x.index(d))
  alloc_init, wait_init = alloc.after(diag), wait.after(publish(wait.index(d, d.load()), diag))
  h, loop = UOp.range(D-1, 0), UOp.loop(1)
  send, recv, poll = alloc_init.roll(shifts=h, dims=1), alloc_init.roll(shifts=(-1, h), dims=(0, 1)), wait_init.roll(shifts=h, dims=1)
  spin = acquire(poll.index(d, d), loop)
  write = recv.index(d, d).store(send.after(spin).index(d, d))
  update = publish(wait_init.roll(shifts=(-1, h), dims=(0, 1)).index(d, d), write).end(h)
  return alloc.after(update)

@kernel
def ring_reducescatter(x, d, wait):
  """Use x in place for running sums, then return the local column shard."""
  check_ring(x, d, wait)
  D, M, N = x.shape
  assert N % D == 0
  view = x.reshape((D, M, D, N // D)).permute((0, 2, 1, 3))
  wait_init = wait.after(publish(wait.roll(shifts=1, dims=1).index(d, d.load())))
  h, k, loop = UOp.range(D-1, 0), UOp.range(2, 1), UOp.loop(2) # k is implicitly nested in h because the REDUCE reduces over k and contains h.
  peers, poll = view.roll(shifts=(k, h+2), dims=(0, 1)), wait_init.roll(shifts=(1, h+2), dims=(0, 1))
  spin = acquire(poll.index(d, d), loop)
  reduce = peers.after(spin).index(d, d).reduce(k, arg=(Ops.ADD, 0))
  write = view.roll(shifts=h+2, dims=1).index(d, d).store(reduce)
  update = publish(wait_init.roll(shifts=h+2, dims=1).index(d, d), write).end(h)
  return view.diagonal(dim1=0, dim2=1).permute((2, 0, 1)).index(d).after(update)
