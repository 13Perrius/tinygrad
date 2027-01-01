from tinygrad.uop.ops import UOp, Ops, graph_rewrite, PatternMatcher
from tinygrad import Tensor, function
from tinygrad.dtype import dtypes
from tinygrad.codegen import create_linear

# wait[param][param.load()] indexes with a value in call scope, which ensures that the indexing itself occurs in call scope instead of being lifted.

@function(precompile=True)
def ring_allgather(x, d, wait):
  D = x.shape[0]
  alloc = UOp.alloc(shape=(D, *x.shape), dtype=x.dtype, device=x.device)
  diag = alloc.index(d, d).store(x.index(d))
  alloc_init, wait_init = alloc.after(diag), wait.after(wait.index(d, d.load()).store(1), diag) 
  h, loop = UOp.range(D-1, 0), UOp.loop(1) 
  send, recv, poll = alloc_init.roll(shifts=h, dims=1), alloc_init.roll(shifts=(-1, h), dims=(0, 1)), wait_init.roll(shifts=h, dims=1)
  spin = UOp(Ops.NOOP).backedge(loop, poll.index(d, d).after(loop).ne(1))
  write = recv.index(d, d).store(send.after(spin).index(d, d))
  update = wait_init.roll(shifts=(-1, h), dims=(0, 1)).after(write).index(d, d).store(1).end(h)
  return alloc.after(update)

@function(precompile=True)
def ring_reducescatter(x, d, wait):
  D, M, N = x.shape
  view = x.reshape((D, M, D, N // D)).permute((0, 2, 1, 3))
  wait_init = wait.after(wait.roll(shifts=1, dims=1).index(d, d.load()).store(1))
  h, k, loop = UOp.range(D-1, 0), UOp.range(2, 1), UOp.loop(2) # k is implicitly nested in h because the REDUCE reduces over k and contains h.
  peers, poll = view.roll(shifts=(k, h+2), dims=(0, 1)), wait_init.roll(shifts=(1, h+2), dims=(0, 1))
  spin = UOp(Ops.NOOP).backedge(loop, poll.index(d, d).after(loop).ne(1))
  reduce = peers.after(spin).index(d, d).reduce(k, arg=(Ops.ADD, 0))
  write = view.roll(shifts=h+2, dims=1).index(d, d).store(reduce)
  update = wait_init.roll(shifts=h+2, dims=1).after(write).index(d, d).store(1).end(h)
  return view.diagonal(dim1=0, dim2=1).permute((2, 0, 1)).index(d).after(update)

def schedule_ring_allgather():
  D = 4
  N = 8

  ring = UOp.mesh(shape=(D,), arg='CPU')
  x = UOp.alloc(shape=(D, N), dtype=dtypes.int, device=ring)
  r = UOp.range(D, 0)
  wait = UOp.alloc(shape=(D, D), dtype=dtypes.int, device=ring)
  ret = ring_allgather(x, r, wait)[0]

  linear = Tensor(ret).schedule_linear()

  graph_rewrite(linear, PatternMatcher([]), name="schedule")

def schedule_ring_reducescatter():
  D = 4
  M = 2
  N = 8

  ring = UOp.mesh(shape=(D,), arg='CPU')
  x = UOp.alloc(shape=(D, M, N), dtype=dtypes.int, device=ring)
  r = UOp.range(D, 0)
  wait = UOp.alloc(shape=(D, D), dtype=dtypes.int, device=ring)
  ret = ring_reducescatter(x, r, wait)[0]

  linear = Tensor(ret).schedule_linear()

  graph_rewrite(linear, PatternMatcher([]), name="schedule")





