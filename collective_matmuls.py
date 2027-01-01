"""Warp-specialized collective matmuls. One CTA per rank, two independently progressing warps."""
from tinygrad import UOp, kernel, dtypes
from tinygrad.uop.ops import Ops, LowerInfo
from collective_ops import check_ring, publish, acquire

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
