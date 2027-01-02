from tinygrad.uop.ops import UOp, Ops, graph_rewrite, PatternMatcher, LowerInfo
from tinygrad import Tensor, kernel
from tinygrad.dtype import dtypes

# NOTE: run these examples with the spec, memory planner, and optimizations turned off on an NV node
# e.g. DEV=:3,5,4,1+NV NOOPT=1 SPEC=0 NO_MEMORY_PLANNER=1 python -m unittest test_collectives_nv.py

# Schedules

@kernel
def ring_allgather_no_natives(x, d, wait):
  D = x.shape[0]
  alloc = UOp.alloc(shape=(D, *x.shape), dtype=x.dtype, device=x.device)
  diag = alloc.index(d, d).store(x.index(d))
  alloc_init, wait_init = alloc.after(diag), wait.after(wait.index(d, d.load()).after(diag).store(1))
  h, loop = UOp.range(D-1, 0), UOp.loop(1)
  send, recv, poll = alloc_init.roll(shifts=h, dims=1), alloc_init.roll(shifts=(-1, h), dims=(0, 1)), wait_init.roll(shifts=h, dims=1)
  spin = UOp(Ops.NOOP).backedge(loop, poll.index(d, d).after(loop).ne(1))
  write = recv.index(d, d).store(send.after(spin).index(d, d))
  update = wait_init.roll(shifts=(-1, h), dims=(0, 1)).after(write).index(d, d).store(1).end(h)
  return alloc.after(update)

@kernel
def ring_reducescatter_no_natives(x, d, wait):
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
  ret = ring_allgather_no_natives(x, r, wait)[0]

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
  ret = ring_reducescatter_no_natives(x, r, wait)[0]

  linear = Tensor(ret).schedule_linear()

  graph_rewrite(linear, PatternMatcher([]), name="schedule")

# Primitives implemented end-to-end

"""One-shot NV rings. Each launch requires fresh zeroed int32 flags on every rank.
See test_collectives_nv.py for GPU execution.
"""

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
  h, k, loop = UOp.range(D-1, 0), UOp.range(2, 1), UOp.loop(2)
  peers, poll = view.roll(shifts=(k, h+2), dims=(0, 1)), wait_init.roll(shifts=(1, h+2), dims=(0, 1))
  spin = acquire(poll.index(d, d), loop)
  reduce = peers.after(spin).index(d, d).reduce(k, arg=(Ops.ADD, 0))
  write = view.roll(shifts=h+2, dims=1).index(d, d).store(reduce)
  update = publish(wait_init.roll(shifts=h+2, dims=1).index(d, d), write).end(h)
  return view.diagonal(dim1=0, dim2=1).permute((2, 0, 1)).index(d).after(update)

# Collective matmuls

def check_matmul(a, b, d, wait, trace, *dims):
  check_ring(a, d, wait, *dims)
  D, _, K = a.shape
  assert b.device is a.device and b.dtype == a.dtype and b.shape[:2] == (D,K)
  if trace is not None: assert trace.device is a.device and trace.dtype == dtypes.u64 and trace.shape == (D,2,D,2,32)

def lower_sync(done):
  return UOp.native('__syncwarp({0});', fmt=True).call(UOp.const(0xffffffff, dtypes.uint).after(done))

def warp_publish(flag, done, lane, axis):
  # Every lane's stores must happen before lane zero publishes the tile.
  sync = UOp(Ops.NATIVE, src=(done,), arg=LowerInfo(lower_sync))
  leader = UOp.range(lane.eq(0).cast(dtypes.int).after(sync), axis)
  return publish(flag, leader).end(leader)

def lower_stamp(store):
  return UOp.native('asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(*({0})) :: "memory");', fmt=True).call(store.src[0])

def striped(dst, src, lane, axis, *deps, trace=None, step=None):
  # Distribute a possibly ragged tile across a warp.
  # Optional per-lane GPU timestamps bracket the work, excluding polling.
  def stamp(edge, *after):
    target = trace.index(*step, edge, lane).after(*after)
    return UOp(Ops.NATIVE, src=(target.store(0),), arg=LowerInfo(lower_stamp))
  count = (dst.numel()+31-lane)//32
  i = UOp.range(count.after(stamp(0, *deps)) if trace is not None else count.after(*deps), axis)
  pos = i*32+lane
  done = dst.flatten().index(pos).store(src.flatten().index(pos)).end(i)
  return stamp(1, done) if trace is not None else done

def mm(a, b):
  m, k = a.shape
  return (a.reshape(m,k,1)*b.reshape(1,k,-1)).sum(axis=1)

@kernel
def allgather_matmul(a, b, d, wait, trace=None):
  """A[D,M,K], B[D,K,N] -> C[D,D,M,N], C[d,s] = A[s] @ B[d]."""
  check_matmul(a, b, d, wait, trace)
  D, M, K = a.shape
  out = UOp.alloc((D,D,M,b.shape[2]), a.dtype, device=a.device)
  tiles = UOp.alloc((D,D,M,K), a.dtype, device=a.device)
  tid = UOp.special(64, "lidx0")
  lane = tid%32
  # Warp zero seeds the local tile and forwards each tile to the next rank.
  init = UOp.range((tid<32).cast(dtypes.int), 10)
  seed = striped(tiles.index(d,d), a.after(init).index(d), lane, 11)
  ready = warp_publish(wait.index(d,d.load()), seed, lane, 12).end(init)
  h = UOp.range((tid<32).where(D-1,0).after(ready), 13)
  s, nxt = (d-h)%D, (d+1)%D
  spin = acquire(wait.index(d,s), UOp.loop(14))
  send = striped(tiles.index(nxt,s), tiles.index(d,s), lane, 15, spin, trace=trace, step=(d,0,h))
  forward = warp_publish(wait.index(nxt,s), send, lane, 16).end(h)
  # Warp one consumes the same stream of ready tiles independently.
  g = UOp.range((tid>=32).where(D,0).after(forward), 17)
  t = (d-g)%D
  spin = acquire(wait.index(d,t), UOp.loop(18))
  compute = striped(out.index(d,t), mm(tiles.index(d,t), b.index(d)), lane, 19, spin, trace=trace, step=(d,1,g)).end(g)
  return out.after(compute)

@kernel
def reducescatter_matmul(a, b, d, wait, trace=None):
  """A[D,M,K], B[D,K,D*N] -> C[D,M,N], column shards of sum_d A[d] @ B[d]."""
  check_matmul(a, b, d, wait, trace, 2)
  D, M, K = a.shape
  assert b.shape[2] % D == 0
  N = b.shape[2]//D
  tiles = UOp.alloc((D,D,M,N), a.dtype, device=a.device)
  out = UOp.alloc((D,M,N), a.dtype, device=a.device)
  tid = UOp.special(64, "lidx0")
  lane = tid%32
  # Warp one produces partial products in ring order. Slot 0 is local, slot 1 is ready for the next rank.
  g = UOp.range((tid>=32).where(D,0), 10)
  t = (d-g-1)%D
  tile = mm(a.index(d), b.reshape(D,K,D,N).permute((0,2,1,3)).index(d,t))
  compute = striped(tiles.index(d,t), tile, lane, 11, trace=trace, step=(d,1,g))
  done = warp_publish(wait.index(d,g.eq(0).cast(dtypes.int),t), compute, lane, 12).end(g)
  # Warp zero waits for both operands, folds in the previous rank's running sum and publishes it.
  h = UOp.range((tid<32).where(D-1,0).after(done), 13)
  s, prev = (d-h-2)%D, (d-1)%D
  local = acquire(wait.index(d,0,s), UOp.loop(14))
  remote = acquire(wait.index(prev,1,s), UOp.loop(15))
  add = striped(tiles.index(d,s), tiles.index(d,s)+tiles.index(prev,s), lane, 16, local, remote, trace=trace, step=(d,0,h))
  forward = warp_publish(wait.index(d,1,s), add, lane, 17).end(h)
  finish = UOp.range((tid<32).cast(dtypes.int).after(forward), 18)
  result = striped(out.index(d), tiles.after(finish).index(d,d), lane, 19).end(finish)
  return out.after(result)
