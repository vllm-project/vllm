# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot NVLink all-gather / reduce-scatter for the MoE dispatch / combine.

On the `allgather_reducescatter` all2all backend, every MoE layer all-gathers
its routed input (dispatch) and reduce-scatters the experts' output (combine)
through NCCL. Inside one NVLink domain these calls are latency-bound at decode
and mixed-batch sizes. On `allgather_reducescatter_oneshot`, each becomes one
Triton kernel over torch symmetric memory: every CTA pushes its tiles into the
peers' buffers, publishes a per-CTA flag (release, system scope), waits for the
peers' flags (acquire) and finishes locally. Buffers alternate between two
parities by a device epoch per op, so CUDA graph replays need no host state.

Results are bit-identical to NCCL's. The all-gather copies bytes in rank order.
The reduce-scatter sums with `add.rn.bf16x2`, the bf16 add NCCL uses on sm_90+,
in NCCL's ring order: rank c's chunk is ((x_n1 + x_n2) + x_n3) + x_c, rounded
to bf16 after every add. The order is probed, not assumed: a new channel runs
NCCL's reduce-scatter on crafted inputs at several sizes and engages only if,
on every rank, exactly one of the 15 association classes of four operands
matches, the same left-deep chain at every size.

Scope: groups of 4 ranks on one node, compute capability 9.0 or newer, bf16
combine rows of the model's MoE width, and from `MIN_ROWS_PER_RANK` up to as
many rows per rank as the buffers hold (sized from the config, see
`EpOneShotCollectives`). Unsupported calls return None and the caller uses
NCCL; that decision depends only on shapes, dtypes and layouts, which are the
same on every rank.
"""

from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators.all_reduce_utils import (
    should_nccl_symm_mem_ag_rs,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.config import VllmConfig

logger = init_logger(__name__)

_WORLD = 4  # the kernels address exactly four ranks
_RS_CTAS = 64
_AG_CTAS = 32
_TILE = 2048  # int32 words per tile
_GMAX = 256  # flag slots per source rank and op (at least the largest grid)
# Dispatch row budget beyond a bf16 activation row of the MoE width: the
# router's top-k weights and ids and any quantization scales.
_DISPATCH_EXTRA_ROW_BYTES = 256
# Upper bound of the symmetric buffer per GPU; calls with more rows per rank
# than the buffer holds use NCCL.
_MAX_BUFFER_BYTES = 256 * 2**20
# Calls with fewer rows per rank keep NCCL (a timing showed no gain there).
MIN_ROWS_PER_RANK = 256


@triton.jit
def _badd(a, b):
    # NCCL's bf16 sum (__hadd2 -> add.bf16x2 on sm_90+): one correctly rounded
    # add per bf16 lane
    return tl.inline_asm_elementwise(
        "add.rn.bf16x2 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _publish(F0, F1, F2, F3, slot, e, RANK: tl.constexpr):
    # all of this CTA's pushes, then one release per peer (system scope)
    tl.debug_barrier()
    if RANK != 0:
        tl.atomic_xchg(F0 + slot, e, sem="release", scope="sys")
    if RANK != 1:
        tl.atomic_xchg(F1 + slot, e, sem="release", scope="sys")
    if RANK != 2:
        tl.atomic_xchg(F2 + slot, e, sem="release", scope="sys")
    if RANK != 3:
        tl.atomic_xchg(F3 + slot, e, sem="release", scope="sys")


@triton.jit
def _wait(FL, pid, e, RANK: tl.constexpr, GMAX: tl.constexpr):
    # the peers' flags of this CTA index, then an acquire on each; no time-out,
    # as in NCCL: giving up would compute on stale data
    offs = tl.arange(0, 4)
    ptr = FL + offs * GMAX + pid
    peer = offs != RANK
    f = tl.where(peer, tl.load(ptr, mask=peer, other=0, volatile=True), e)
    while tl.min(f, axis=0) < e:
        f = tl.where(peer, tl.load(ptr, mask=peer, other=0, volatile=True), e)
    tl.atomic_add(
        ptr, tl.zeros([4], dtype=tl.int64), mask=peer, sem="acquire", scope="sys"
    )
    tl.debug_barrier()


@triton.jit
def _finish(CTL, e):
    # the last CTA to finish advances the epoch (every CTA read it first)
    tl.debug_barrier()
    old = tl.atomic_add(CTL + 1, 1, sem="acq_rel", scope="gpu")
    if old == tl.num_programs(0) - 1:
        tl.store(CTL + 1, 0)
        tl.store(CTL, e)


@triton.jit
def _ld_part(
    SRC, BL, base, w, m, NW, SLOTW, SRC_RANK: tl.constexpr, RANK: tl.constexpr
):
    if SRC_RANK == RANK:
        return tl.load(SRC + RANK * NW + w, mask=m, other=0)
    else:
        return tl.load(BL + base + SRC_RANK * SLOTW + w, mask=m, other=0)


@triton.jit
def _rs_kernel(
    SRC,
    OUT,
    B0,
    B1,
    B2,
    B3,
    BL,
    F0,
    F1,
    F2,
    F3,
    FL,
    CTL,
    NW,
    SLOTW,
    RANK: tl.constexpr,
    O1: tl.constexpr,
    O2: tl.constexpr,
    O3: tl.constexpr,
    O4: tl.constexpr,
    TW: tl.constexpr,
    GMAX: tl.constexpr,
):
    # SRC: this rank's partial sums, 4 chunks of NW int32 words (bf16 pairs);
    # OUT: this rank's chunk. B*: every rank's region `[2][4][SLOTW]` (parity,
    # slot); slot s of rank c holds rank s's partial of chunk c.
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    e = tl.load(CTL) + 1
    base = (e % 2) * 4 * SLOTW
    ar = tl.arange(0, TW)
    nt = tl.cdiv(NW, TW)
    t = pid
    while t < nt:
        w = t.to(tl.int64) * TW + ar
        m = w < NW
        dst = base + RANK * SLOTW + w
        if RANK != 0:
            tl.store(B0 + dst, tl.load(SRC + w, mask=m, other=0), mask=m)
        if RANK != 1:
            tl.store(B1 + dst, tl.load(SRC + NW + w, mask=m, other=0), mask=m)
        if RANK != 2:
            tl.store(B2 + dst, tl.load(SRC + 2 * NW + w, mask=m, other=0), mask=m)
        if RANK != 3:
            tl.store(B3 + dst, tl.load(SRC + 3 * NW + w, mask=m, other=0), mask=m)
        t += G
    _publish(F0, F1, F2, F3, RANK * GMAX + pid, e, RANK)
    _wait(FL, pid, e, RANK, GMAX)
    t = pid
    while t < nt:
        w = t.to(tl.int64) * TW + ar
        m = w < NW
        v1 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O1, RANK)
        v2 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O2, RANK)
        v3 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O3, RANK)
        v4 = _ld_part(SRC, BL, base, w, m, NW, SLOTW, O4, RANK)
        tl.store(OUT + w, _badd(_badd(_badd(v1, v2), v3), v4), mask=m)
        t += G
    _finish(CTL, e)


@triton.jit
def _ag_push_tile(
    S, D, B0, B1, B2, B3, dst, i, n, RANK: tl.constexpr, TW: tl.constexpr
):
    w = i * TW + tl.arange(0, TW)
    m = w < n
    v = tl.load(S + w, mask=m, other=0)
    tl.store(D + RANK * n + w, v, mask=m)  # own rows straight into the output
    if RANK != 0:
        tl.store(B0 + dst + w, v, mask=m)
    if RANK != 1:
        tl.store(B1 + dst + w, v, mask=m)
    if RANK != 2:
        tl.store(B2 + dst + w, v, mask=m)
    if RANK != 3:
        tl.store(B3 + dst + w, v, mask=m)


@triton.jit
def _ag_copy_tile(D, BL, src, i, n, RANK: tl.constexpr, TW: tl.constexpr):
    w = i * TW + tl.arange(0, TW)
    m = w < n
    for s in tl.static_range(4):
        if s != RANK:
            tl.store(
                D + s * n + w, tl.load(BL + src + s * n + w, mask=m, other=0), mask=m
            )


@triton.jit
def _ag_kernel(
    S0,
    S1,
    S2,
    S3,
    O0,
    O1,
    O2,
    O3,
    B0,
    B1,
    B2,
    B3,
    BL,
    F0,
    F1,
    F2,
    F3,
    FL,
    CTL,
    N0,
    N1,
    N2,
    N3,
    REGW,
    RANK: tl.constexpr,
    TW: tl.constexpr,
    GMAX: tl.constexpr,
):
    # S_k: this rank's rows of tensor k (N_k words); O_k: `[4 x N_k]` words in
    # rank order. B*: every rank's region `[2][REGW]` (parity); tensor k sits
    # at 4 (N_0 + ... + N_{k-1}), rank s's rows of it s N_k words further.
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    e = tl.load(CTL) + 1
    base = (e % 2) * REGW
    t0 = tl.cdiv(N0, TW)
    t1 = t0 + tl.cdiv(N1, TW)
    t2 = t1 + tl.cdiv(N2, TW)
    t3 = t2 + tl.cdiv(N3, TW)
    off1 = 4 * N0
    off2 = off1 + 4 * N1
    off3 = off2 + 4 * N2
    t = pid
    while t < t3:
        if t < t0:
            _ag_push_tile(
                S0, O0, B0, B1, B2, B3, base + RANK * N0, (t).to(tl.int64), N0, RANK, TW
            )
        elif t < t1:
            _ag_push_tile(
                S1,
                O1,
                B0,
                B1,
                B2,
                B3,
                base + off1 + RANK * N1,
                (t - t0).to(tl.int64),
                N1,
                RANK,
                TW,
            )
        elif t < t2:
            _ag_push_tile(
                S2,
                O2,
                B0,
                B1,
                B2,
                B3,
                base + off2 + RANK * N2,
                (t - t1).to(tl.int64),
                N2,
                RANK,
                TW,
            )
        else:
            _ag_push_tile(
                S3,
                O3,
                B0,
                B1,
                B2,
                B3,
                base + off3 + RANK * N3,
                (t - t2).to(tl.int64),
                N3,
                RANK,
                TW,
            )
        t += G
    _publish(F0, F1, F2, F3, 4 * GMAX + RANK * GMAX + pid, e, RANK)
    _wait(FL + 4 * GMAX, pid, e, RANK, GMAX)
    t = pid
    while t < t3:
        if t < t0:
            _ag_copy_tile(O0, BL, base, t.to(tl.int64), N0, RANK, TW)
        elif t < t1:
            _ag_copy_tile(O1, BL, base + off1, (t - t0).to(tl.int64), N1, RANK, TW)
        elif t < t2:
            _ag_copy_tile(O2, BL, base + off2, (t - t1).to(tl.int64), N2, RANK, TW)
        else:
            _ag_copy_tile(O3, BL, base + off3, (t - t2).to(tl.int64), N3, RANK, TW)
        t += G
    _finish(CTL, e)


def association_classes(
    v: list[torch.Tensor],
) -> list[tuple[str, tuple[int, int, int, int], torch.Tensor]]:
    """All 15 association classes of `v[0] + v[1] + v[2] + v[3]` in bf16: 12
    left-deep chains `(a, b, c, d)` = `((v[a] + v[b]) + v[c]) + v[d]`, then 3
    balanced trees."""
    out = []
    for last in range(_WORLD):
        rest = [i for i in range(_WORLD) if i != last]
        for third in rest:
            a, b = [i for i in rest if i != third]
            chain = ((v[a] + v[b]) + v[third]) + v[last]
            out.append(("chain", (a, b, third, last), chain))
    for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)):
        out.append(("tree", (a, b, c, d), (v[a] + v[b]) + (v[c] + v[d])))
    return out


def probe_inputs(rows: int, width: int, device: torch.device) -> list[torch.Tensor]:
    """Every rank's probe input with `rows` rows per rank. The values have 8
    significant bits over a wide exponent range and random signs, so the
    association classes round differently. Every rank draws all four."""
    g = torch.Generator(device=device).manual_seed(1234 + rows)
    shape = (_WORLD * rows, width)
    xs = []
    for _ in range(_WORLD):
        x = torch.exp2(
            torch.randint(-12, 13, shape, generator=g, device=device).float()
        )
        x *= (
            1.0
            + torch.randint(0, 128, shape, generator=g, device=device).float() / 128.0
        )
        x *= torch.randint(0, 2, shape, generator=g, device=device).float() * 2 - 1
        xs.append(x.to(torch.bfloat16))  # exact
    return xs


def probe_order(
    nccl_rs, rank: int, width: int, sizes: list[int], device: torch.device
) -> tuple[int, int, int, int] | None:
    """NCCL's association order for this rank's reduce-scatter chunk, or None.

    `nccl_rs(out, inp)` is the reduce-scatter being replaced. Every size runs
    on every rank (the calls are collective) before the order is decided.
    """
    found = []
    for rows in sizes:
        xs = probe_inputs(rows, width, device)
        out = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
        nccl_rs(out, xs[rank])
        if device.type == "cuda":
            torch.accelerator.synchronize(device)
        chunk = [x[rank * rows : (rank + 1) * rows] for x in xs]
        found.append(
            [
                (kind, order)
                for kind, order, ref in association_classes(chunk)
                if torch.equal(ref.view(torch.int16), out.view(torch.int16))
            ]
        )
    chains = {m[0][1] for m in found if len(m) == 1 and m[0][0] == "chain"}
    if len(chains) == 1 and all(len(m) == 1 for m in found):
        return chains.pop()
    logger.warning(
        "EP one-shot: NCCL's reduce-scatter on rank %d is not one left-deep "
        "chain at every probed size (classes by size: %s); the one-shot "
        "reduce-scatter stays off.",
        rank,
        dict(zip(sizes, found)),
    )
    return None


def _all_ranks(flag: bool, cpu_group: Any) -> bool:
    t = torch.tensor([int(flag)], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=cpu_group)
    return bool(t.item())


def _word_aligned(t: torch.Tensor) -> bool:
    return t.storage_offset() * t.element_size() % 4 == 0


def _layout(max_rows: int, rs_width: int, ag_row_bytes: int) -> tuple[int, ...]:
    """int32 words per reduce-scatter slot and per all-gather parity, and the
    bytes of the reduce-scatter region, all-gather region and whole buffer."""
    slotw = max_rows * rs_width // 2
    regw = _WORLD * max_rows * ag_row_bytes // 4
    rs_bytes = 2 * _WORLD * slotw * 4
    ag_bytes = 2 * regw * 4
    return slotw, regw, rs_bytes, ag_bytes, rs_bytes + ag_bytes + 2 * _WORLD * _GMAX * 8


class EpOneShotChannel:
    """One-shot all-gather / reduce-scatter for one group of 4 ranks; built by
    `create_channel`."""

    def __init__(
        self,
        rank: int,
        handle: Any,
        buf: torch.Tensor,
        max_rows: int,
        rs_width: int,
        ag_row_bytes: int,
        order: tuple[int, int, int, int] | None,
    ):
        self.rank = rank
        self.max_rows = max_rows
        self.rs_width = rs_width
        self.ag_row_bytes = ag_row_bytes
        self.order = order
        self.use_rs = order is not None
        self.slotw, self.regw, rs_bytes, ag_bytes, total = _layout(
            max_rows, rs_width, ag_row_bytes
        )
        peers = [
            handle.get_buffer(p, (total,), torch.uint8, storage_offset=0)
            for p in range(_WORLD)
        ]
        self.rs = [p[:rs_bytes].view(torch.int32) for p in peers]
        self.ag = [p[rs_bytes : rs_bytes + ag_bytes].view(torch.int32) for p in peers]
        self.fl = [p[rs_bytes + ag_bytes :].view(torch.int64) for p in peers]
        # per op: epoch, CTAs done in the current call
        self.ctl_rs = torch.zeros(2, dtype=torch.int64, device=buf.device)
        self.ctl_ag = torch.zeros(2, dtype=torch.int64, device=buf.device)
        self._handle = handle
        self._buf = buf

    def reduce_scatter(
        self, x: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Reduce-scatter `x` `[4M, W]` (bf16) into `out` `[M, W]`, bit for bit
        as NCCL; None if this call is not supported (use NCCL)."""
        if not self.use_rs or x.dtype != torch.bfloat16 or x.dim() != 2:
            return None
        rows = x.shape[0] // _WORLD
        if x.shape != (_WORLD * rows, self.rs_width) or not (
            MIN_ROWS_PER_RANK <= rows <= self.max_rows
        ):
            return None
        x = x.contiguous()
        if out is None:
            out = torch.empty((rows, self.rs_width), dtype=x.dtype, device=x.device)
        elif (
            out.shape != (rows, self.rs_width)
            or out.dtype != x.dtype
            or not out.is_contiguous()
        ):
            return None
        if not (_word_aligned(x) and _word_aligned(out)):
            return None
        nw = rows * self.rs_width // 2
        o = self.order
        assert o is not None
        grid = (max(1, min(triton.cdiv(nw, _TILE), _RS_CTAS)),)
        _rs_kernel[grid](
            x.view(-1).view(torch.int32),
            out.view(-1).view(torch.int32),
            *self.rs,
            self.rs[self.rank],
            *self.fl,
            self.fl[self.rank],
            self.ctl_rs,
            nw,
            self.slotw,
            RANK=self.rank,
            O1=o[0],
            O2=o[1],
            O3=o[2],
            O4=o[3],
            TW=_TILE,
            GMAX=_GMAX,
            num_warps=8,
        )
        return out

    def all_gather(self, tensors: list[torch.Tensor]) -> list[torch.Tensor] | None:
        """All-gather up to 4 tensors of this rank's M rows each into `[4M, ...]`
        each, rank by rank as NCCL (bytes copied); None if this call is not
        supported (use NCCL)."""
        if not 0 < len(tensors) <= _WORLD:
            return None
        rows = tensors[0].shape[0] if tensors[0].dim() else 0
        if not MIN_ROWS_PER_RANK <= rows <= self.max_rows:
            return None
        words = []
        for t in tensors:
            nbytes = t.numel() * t.element_size()
            if t.dim() == 0 or t.shape[0] != rows or t.dtype == torch.bool:
                return None
            if nbytes % (4 * rows):
                return None
            words.append(nbytes // 4)
        if sum(words) * 4 > rows * self.ag_row_bytes:
            return None
        flat = [t.contiguous() for t in tensors]
        if not all(_word_aligned(t) for t in flat):
            return None
        srcs = [t.view(-1).view(torch.int32) for t in flat]
        outs = [
            torch.empty((_WORLD * rows, *t.shape[1:]), dtype=t.dtype, device=t.device)
            for t in tensors
        ]
        o32 = [o.view(-1).view(torch.int32) for o in outs]
        while len(srcs) < _WORLD:  # unused slots move no words
            srcs.append(srcs[0])
            o32.append(o32[0])
            words.append(0)
        tiles = sum(triton.cdiv(n, _TILE) for n in words)
        _ag_kernel[(max(1, min(tiles, _AG_CTAS)),)](
            *srcs,
            *o32,
            *self.ag,
            self.ag[self.rank],
            *self.fl,
            self.fl[self.rank],
            self.ctl_ag,
            *words,
            self.regw,
            RANK=self.rank,
            TW=_TILE,
            GMAX=_GMAX,
            num_warps=8,
        )
        return outs


def create_channel(
    cpu_group: Any,
    rank: int,
    nccl_rs,
    max_rows: int,
    rs_width: int,
    ag_row_bytes: int,
) -> EpOneShotChannel | None:
    """Build the channel of the 4 ranks of `cpu_group`.

    Collective: every rank calls it at the same point, outside CUDA graph
    capture. `nccl_rs(out, inp)` is the reduce-scatter to replace; its order is
    probed here. Returns None on every rank if any rank fails to allocate or
    map the buffers; other errors are raised.
    """
    import torch.distributed._symmetric_memory as symm_mem

    device = torch.device("cuda", torch.accelerator.current_device_index())
    total = _layout(max_rows, rs_width, ag_row_bytes)[-1]
    buf = None
    try:
        buf = symm_mem.empty(total, dtype=torch.uint8, device=device)
    except Exception as e:  # e.g. out of memory: every rank keeps NCCL
        logger.warning("EP one-shot: symmetric memory allocation failed: %s", e)
    if not _all_ranks(buf is not None, cpu_group):
        return None
    assert buf is not None
    handle = None
    try:
        handle = symm_mem.rendezvous(buf, cpu_group.group_name)
    except Exception as e:  # every rank keeps NCCL
        logger.warning("EP one-shot: symmetric memory rendezvous failed: %s", e)
    if not _all_ranks(handle is not None, cpu_group):
        return None
    buf.zero_()
    torch.accelerator.synchronize(device)
    dist.barrier(group=cpu_group)
    sizes = sorted({min(n, max_rows) for n in (1, 3, 64, 256, 1024, max_rows)})
    order = probe_order(nccl_rs, rank, rs_width, sizes, device)
    if not _all_ranks(order is not None, cpu_group):
        order = None
    logger.info(
        "EP one-shot collectives on rank %d: all-gather on, reduce-scatter %s "
        "(order %s), up to %d rows per rank, %.1f MiB of symmetric memory.",
        rank,
        "on" if order is not None else "off",
        order,
        max_rows,
        total / 2**20,
    )
    return EpOneShotChannel(rank, handle, buf, max_rows, rs_width, ag_row_bytes, order)


def moe_combine_width(text_config: "PreTrainedConfig") -> int | None:
    """Row width of the MoE combine: the MoE latent width when the model has
    one, else the hidden size."""
    latent = getattr(text_config, "moe_latent_size", None)
    return latent if latent is not None else getattr(text_config, "hidden_size", None)


class EpOneShotCollectives:
    """The one-shot channels of one all2all manager, one per communication
    group, each built at the group's first eager call.

    Args:
        vllm_config: sizes the buffers: the rows per rank of the largest call
            (`max_num_batched_tokens`, or the largest CUDA graph if larger)
            times the bytes per row of the model's MoE width, within
            `_MAX_BUFFER_BYTES`.
        intra_node: whether the manager's group is on one node.

    """

    def __init__(self, vllm_config: "VllmConfig", intra_node: bool):
        self.intra_node = intra_node
        self.rs_width: int | None = None
        self.ag_row_bytes = 0
        self.max_rows = 0
        if vllm_config.model_config is not None:
            self.rs_width = moe_combine_width(vllm_config.model_config.hf_text_config)
        if self.rs_width:
            self.ag_row_bytes = 2 * self.rs_width + _DISPATCH_EXTRA_ROW_BYTES
            rows = max(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.compilation_config.max_cudagraph_capture_size or 0,
            )
            row_bytes = 2 * _WORLD * (2 * self.rs_width + self.ag_row_bytes)
            self.max_rows = min(rows, _MAX_BUFFER_BYTES // row_bytes)
        self._channels: dict[int, tuple[Any, EpOneShotChannel | None]] = {}

    def channel(self, group: Any) -> EpOneShotChannel | None:
        """The channel of a GroupCoordinator, or None (use NCCL)."""
        entry = self._channels.get(id(group))
        if entry is not None and entry[0] is group:
            return entry[1]
        if torch.cuda.is_current_stream_capturing():
            return None
        reason = self._unsupported(group)
        channel = None
        if reason is not None:
            logger.info_once("EP one-shot collectives off (%s); using NCCL.", reason)
        else:
            assert self.rs_width is not None
            pynccl = group.device_communicator.pynccl_comm
            channel = create_channel(
                group.cpu_group,
                group.rank_in_group,
                lambda out, inp: pynccl.reduce_scatter(out, inp),
                self.max_rows,
                self.rs_width,
                self.ag_row_bytes,
            )
        self._channels[id(group)] = (group, channel)
        return channel

    def _unsupported(self, group: Any) -> str | None:
        if group.world_size != _WORLD:
            return f"needs a group of {_WORLD} ranks, got {group.world_size}"
        if not self.intra_node:
            return "the group spans more than one node"
        if not current_platform.is_cuda():
            return "needs CUDA"
        if not current_platform.has_device_capability(90):
            return "needs compute capability 9.0 or newer"
        if should_nccl_symm_mem_ag_rs() or envs.VLLM_BATCH_INVARIANT:
            return "another all-gather / reduce-scatter path is selected"
        pynccl = getattr(group.device_communicator, "pynccl_comm", None)
        if pynccl is None or pynccl.disabled:
            return "needs PyNccl"
        if not self.rs_width or self.rs_width % 2:
            return f"unsupported MoE width {self.rs_width}"
        if self.max_rows < MIN_ROWS_PER_RANK:
            return f"at most {self.max_rows} rows per rank, under {MIN_ROWS_PER_RANK}"
        return None
