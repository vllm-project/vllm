# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KDA run kernel: a run of consecutive Kimi-K3 KDA layers in ONE persistent
launch -- K1 then K2 of layer i, K1 then K2 of layer i + 1, ... -- with the layer
loop inside the kernel, driven by a descriptor table (a row a layer: weight
addresses, state addresses, the layer's mailbox slot). The run length is a
runtime value (``nlayers``); the standalone K1 (``attention.kda``) and K2
(``layer``) are not touched and their stages are the ones this kernel runs.

Per layer, per CTA (the roles are the standalone kernels'):

    K1   attn CTAs 0 .. 55: [hand-off in] -> slice -> gate -> mix -> x
         gemv CTAs 56 ..:   in_proj
         KDA tasks:         conv, gates, recurrence, gated norm -> core
    K2   every CTA:         o_proj (the core rows from the KDA tasks), then the
                            standalone K2's stages up to ``up``

The hand-offs (what a launch boundary was):

- K2(i) -> K1(i + 1), the residual (K2's ``out``, K1's ``delta``): the final
  all-reduce of layer i runs on the attn CTAs, slice j on CTA j -- the CTA that
  runs K1(i + 1)'s AttnRes slice j. It keeps the reduced columns in LDS
  (``hand``) and the slice reads them there: no store to ``out``, no flag, no
  poll, and the slice's own loads (blocks, prefix, norm / qk weights of layer
  i + 1) are in flight under the all-reduce poll (``back.slice_loads``).
  The run's first layer reads its delta from memory, the last layer's reduce
  writes ``out`` as the standalone K2 does (CTAs ``moe.RED0`` ..).
- K1(i) -> K2(i), the core rows (96 KDA tasks -> every o_proj CTA): tagged
  pairs (no store drain) behind a flag a task that is put without a drain; an
  o_proj CTA, its weights in flight, spins on the flags and then polls the
  tagged rows into LDS.

The descriptor table (and the peer bases) is copied into LDS at the launch's
start (``tab`` 1) and a layer's body reads its row there (``RowArgs``): a
pointer is read where it is used and is no kernel argument held in a register
for the whole launch. Fields a hot loop uses are read once in front of it
(``RowArgs.pin``; ``pre``). ``tab`` 0 reads the row with scalar loads from
memory instead.

Row copies into LDS are written loads-first (``gemv.rows_to_lds_first``; ``xb``,
``xbn`` loads a batch): in this function the "load, then store under the
thread's range test" form compiles to one memory round trip a chunk.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import back as k2a
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import kda
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    COLS,
    HIDDEN,
    NA,
    NH,
    NVCH,
    PROJ,
    QC,
    VCH,
    ld_bf4,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    bf16_pair,
    bf16_round,
    hw_rsq,
    ld_i32,
    lds_bytes,
    memrealtime,
    rsrc,
    traced,
    uniform,
    xshfl,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    WAVES,
    KernelAbi,
    first_task,
    key_tuple,
    pair_layout,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    preg,
    rearm_sent,
    shift,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv as gemv
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe as k2b
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

TP_ = k2b.TP
# a run's first layer may be a block-write layer (``RunBuild.bw``)
BLOCK_WRITE = True
MAX_LAYERS = 8  # rows of a descriptor table (and of a timeline build's record)
# timeline points a layer: K1's (kda.TL_POINTS) at 0, K2's (layer.TL_POINTS) at
# TL_K2, the run's own at TL_RUN: 0 the hand-off's delta in LDS, 1 the core
# flags polled (an o_proj CTA), 2 the core rows in LDS, 3 this CTA's K2 work
# done (the layer's end), 4 K1's slice loads issued, 5 the gemv CTA's weights
# issued, 6 (``tail``) the CTA's shared-down tasks done, 7 a gemv CTA's K1
# work entered
TL_K2 = 16
TL_RUN = TL_K2 + k2.TL_POINTS
TL_POINTS = TL_RUN + 10
assert TL_K2 >= kda.TL_POINTS

# ---------------------------------------------------------------- the descriptor
# A row: 8 B a field, pointers and int32 words alike. ``m_*``: the MLP seam's
# (K2's) AttnRes weights; ``slot``: the layer's mailbox slot (K1's; K2's is
# 128 + slot, as the standalone launches' ``layer``).
ROW_PTRS = (
    "prefix",
    "delta",
    "blocks",
    "ares_nw",
    "ares_qk",
    "in_nw",
    "w_in",
    "w_fb",
    "conv_w",
    "conv_st",
    "a_log",
    "dt_bias",
    "on_w",
    "rstate",
    "st_idx",
    "num_acc",
    "core",
    "w_o",
    "m_ares_nw",
    "m_ares_qk",
    "m_in_nw",
    "w_gate",
    "bias",
    "w_ld",
    "w_sgu",
    "w_sd",
    "w13",
    "w13s",
    "w2",
    "w2s",
    "ln_w",
    "w_up",
    "out",
)
# ``zero``: always 0, and unknown to the compiler: what a CTA's layer-invariant
# values (thread / block index, buffer bases) are offset by inside the layer
# loop. Without it the compiler hoists every index and address of every stage
# out of the loop (some 1500 values: 660 VGPR and 889 SGPR spill slots, the
# VGPR ones in memory); with it a layer's body is the standalone kernels' code.
ROW_INTS = (
    "blk_sm",
    "blk_sr",
    "cs_seq",
    "cs_dim",
    "cs_tok",
    "rs_seq",
    "st_stride",
    "slot",
    "zero",
    # 1 (``RunBuild.ent`` builds; the run's first row only): the row has no K1,
    # its K2 body is the launch's entry body (DESIGN.md 7c). Its core rows are
    # in CT under K2's tag when the launch starts, its K1 regions are not read
    "skip_k1",
    # 1: a block-write layer (a ``RunBuild.bw`` build's first row only)
    "bw",
)
ROW_FIELDS = ROW_PTRS + ROW_INTS
ROW_WORDS = 48  # int64 words a row
ROW_BYTES = ROW_WORDS * 8
assert len(ROW_FIELDS) <= ROW_WORDS
_AT = {name: i * 8 for i, name in enumerate(ROW_FIELDS)}
_K2_NAMES = {"ares_nw": "m_ares_nw", "ares_qk": "m_ares_qk", "in_nw": "m_in_nw"}

REGIONS: tuple[str, ...] = tuple(
    dict.fromkeys(kda.REGIONS + k2.REGIONS + ("ct", "cf", "hrdy"))
)


# K2 option bits of DESIGN.md 7a that this tree's ``layer.py`` does not name
# (the architect's branch does): a shared-down task ``up`` does not wait on
# puts no flag and drains no store
OPT_SD_NODRAIN = 524288


def lean_of(key) -> int:
    """``RunBuild.lean`` (resolved in ``__post_init__``: -1 follows the option
    word's ``layer.OPT_LEAN``, the bundle's form of the bit, ``layer.LEAN_ON``)."""
    return key.lean


def waits_of(key) -> int:
    """``RunBuild.waits`` (-1 follows the option word's ``layer.OPT_WAITS``)."""
    return key.waits


def dbt_of(key) -> int:
    """Tiles a down batch, ``RunBuild.dbt`` (-1 follows the option word's
    ``layer.OPT_LEAN``; 0: as ``layer.OPT_DOWN2`` says)."""
    return key.dbt


def wgt_stride(key) -> int:
    """Pairs a token of a padded WGT region: whole 64 B lines."""
    return -(-(key.nblocks + 2) // 8) * 8


K2_OPT_KNOWN = (1 << 17) - 1  # the bits ``layer.K2Build`` knows


def tload(addr, words=2):
    """A scalar load (SMEM) of 8 or 4 bytes at ``addr`` (a wave-uniform i64)
    from the constant address space: straight into SGPRs."""
    ptr = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), as_ir_value(fx.Int64(addr)))
    if words == 2:
        return fx.Int64(
            llvm.LoadOp(ir.IntegerType.get_signless(64), ptr.result, alignment=8).result
        )
    return fx.Int32(
        llvm.LoadOp(ir.IntegerType.get_signless(32), ptr.result, alignment=4).result
    )


def lane_iota(z):
    """``z`` + the lane's index in its wave (v_mbcnt of an all-ones mask): the
    thread index is rebuilt where a layer starts, not held in a register (or
    a spill slot in memory) across the layers."""
    lo = llvm.call_intrinsic(
        T.i32,
        "llvm.amdgcn.mbcnt.lo",
        [as_ir_value(fx.Int32(-1)), as_ir_value(fx.Int32(z))],
        [],
        [],
    )
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32, "llvm.amdgcn.mbcnt.hi", [as_ir_value(fx.Int32(-1)), lo], [], []
        )
    )


# The table's 8-byte entries: the rows, then every rank's peer buffer base.
PEER0 = MAX_LAYERS * ROW_WORDS
ENTRIES = PEER0 + TP_


def ent64(env, i):
    """Entry ``i`` (wave-uniform). ``RunBuild.tab``: from the launch's LDS copy
    (a CTA's scalar load of a table line in memory misses its caches behind a
    layer's weight streams: 1 - 2 us a first touch, on the path of whatever
    stage reads a pointer first), else a scalar load from memory."""
    t = env["ltab"]
    if t is None:
        return tload(env["table"] + fx.Int64(i) * fx.Int64(8))
    lo = uniform(fx.ptr_load(t + 2 * i))
    hi = uniform(fx.ptr_load(t + (2 * i + 1)))
    return (fx.Int64(hi) << 32) | fx.Int64(fx.Uint32(lo))


def ent32(env, i):
    """The low word of entry ``i`` (wave-uniform)."""
    t = env["ltab"]
    if t is None:
        return tload(env["table"] + fx.Int64(i) * fx.Int64(8), 1)
    return uniform(fx.ptr_load(t + 2 * i))


def peer64(env, p, z):
    """Rank ``p``'s peer buffer base (``z``: the layer's opaque zero)."""
    t = env["ltab"]
    if t is None:
        return tload(env["peers"] + fx.Int64(z) + fx.Int64(p) * fx.Int64(8))
    return ent64(env, PEER0 + p + z)


class RowArgs:
    """A layer's descriptor row as a stage's ``c["args"]``: a field is read
    where the stage reads it. ``r0``: the row's first entry, ``names``: a
    stage's name -> the row's."""

    def __init__(self, env, r0, names=None):
        self.env = env
        self.r0 = r0
        self.names = names or {}
        self.pinned = {}

    def __getitem__(self, name):
        name = self.names.get(name, name)
        if name in self.pinned:
            return self.pinned[name]
        i = self.r0 + _AT[name] // 8
        return ent32(self.env, i) if name in ROW_INTS else ent64(self.env, i)

    def pin(self, names):
        """The fields read here, once (where every later use is dominated):
        a field read inside a stage is an LDS read, a wait and a lane -> scalar
        move on that stage's path (the recurrence's state address a token:
        +0.67 us a KDA task)."""
        for name in names:
            name = self.names.get(name, name)
            if name not in self.pinned:
                self.pinned[name] = self[name]


# the fields the KDA tasks / K1's slices / K2's stages read (``RowArgs.pin``)
PIN_KDA = (
    "conv_w", "conv_st", "a_log", "dt_bias", "on_w", "rstate", "st_idx",
    "num_acc", "w_fb", "cs_seq", "cs_dim", "cs_tok", "rs_seq", "st_stride",
)  # fmt: skip
PIN_K1 = ("prefix", "delta", "blocks", "ares_nw", "ares_qk", "in_nw", "w_in",
          "blk_sm", "blk_sr")  # fmt: skip
PIN_K2 = (
    "prefix", "blocks", "ares_nw", "ares_qk", "in_nw", "blk_sm", "blk_sr",
    "w_o", "w_gate", "bias", "w_ld", "w_sgu", "w_sd", "w13", "w13s", "w2",
    "w2s", "ln_w", "w_up",
)  # fmt: skip


# the widest step whose K1 x copy is issued whole (``RunBuild.xbn``): 0 VGPR
# spills at every AttnRes source count up to here
XB_ALL = 10


@dataclass(frozen=True)
class RunBuild:
    tokens: int  # S
    qlen: int  # tokens a request
    nblocks: int  # AttnRes block sources of every layer of the run (both seams)
    state_len: int  # conv state entries
    # K1's
    eps: float = 1e-5
    out_eps: float = 1e-5
    onorm_eps: float = 1e-5
    lower_bound: float = -5.0
    stream_states: bool = False
    # -1: by width, with ``xbn`` (``__post_init__``)
    inproj: int = -1
    lines: bool = True
    tiled: bool = False
    kda0: int = 0
    # K2's
    m_eps: float = 1e-5
    m_out_eps: float = 1e-5
    ln_eps: float = 1e-5
    opt: int = k2.K2_OPT
    timeline: bool = False
    # in_proj's loads of layer i + 1 on a gemv CTA: 0 when its own K2 work of
    # layer i ends, 1 once layer i's LN rows are published (its ``up`` is all
    # the K2 tail still reads), 2 once every attn CTA holds its delta (the
    # HRDY flags)
    late: int = 0
    kfast: int = 0  # 1=compact gates, 2=wave-parallel convolution
    # K2's tail on chip (1): every shared-down task (448, 11 MB) runs on the
    # stream CTAs (56 ..) behind their early work, in the window the route is
    # made in (h at once: no ``OPT_H_LATE``), not behind the routed experts.
    # A stream CTA's K2 then ends with its down task: its in_proj stream of
    # the next layer (``late`` 0) starts there, under lnorm / up / the
    # hand-off / the next AttnRes, which fetch nothing but ``up``'s weights
    tail: int = 0
    # the core hand-off's wait on an o_proj CTA: 1 the KDA tasks' flags (a
    # thread a flag), then the tagged rows; 0 the tagged rows alone; 2 as 1
    # behind one thread's wait for one of the last tasks' flags
    cflag: int = 0
    # the core wait's cadence: 0 the mailbox's spin (a poll a ~30 ns), n > 0
    # a re-load every n x 64 clocks until the flag is up (then the mailbox's
    # poll: its fail-stop). CTAs that spin on a flag while the KDA tasks run
    # slow those tasks' own hand-offs
    nap: int = 0
    # the descriptor table and the peer bases: 1 copied into LDS when the
    # launch starts and read there, 0 scalar loads from memory at every use
    tab: int = 1
    # 1: the run's first layer is a block-write layer (its row's ``bw`` word).
    # ``nblocks`` is then the layers' behind it (its own + 1): its attention
    # seam mixes blocks 0 .. nblocks - 2 and the updated prefix and stores
    # that prefix as block nblocks - 1 (the standalone K1's ``write_idx``); its
    # MLP seam restarts the prefix at the attention's output, in place (the
    # standalone K2's ``reset``). The seams' item layout stays the run's
    # (nblocks + 1 sources): the row's last source is none
    bw: int = 0
    # checks only: every layer's core and out also stored (the standalone
    # launches' buffers), not only what a next launch reads
    dbg: bool = False
    # the row copies (K1's x, K2's shared gate / up x) written loads-first (1):
    # in this kernel the compiler otherwise makes them load / wait / store a
    # chunk, every wait behind the weight loads in flight
    xb: int = 1
    # K1's x copy: loads a batch (0: all 14 at 8 rows; a batch's 4 registers a
    # load are held next to the in_proj operands in flight). -1: by width,
    # with ``inproj``: up to ``XB_ALL`` rows the whole copy at once and one
    # in_proj chunk less in front of it (0, 2), wider 7 and the standalone
    # K1's 3 (there the whole copy at once spills VGPRs)
    xbn: int = -1
    # a layer's row fields read once where a body starts (``RowArgs.pin``): 1
    # the KDA tasks', 2 K1's slices' and K2's too; 0 where a stage reads them
    pre: int = 1
    # (probe) o_proj's weights issued after the core flags, not before
    ohold: int = 0
    # a gemv CTA's XRDY wait: 0 the mailbox's spin, n > 0 a re-load every
    # n x 64 clocks (``nap_wait``), then the mailbox's poll
    xnap: int = 0
    # o_proj's tasks: 0 the standalone placement (every CTA; a KDA CTA's
    # weights are issued when its KDA task ends and its core poll waits behind
    # them: 2.7 us on the last CTA), 1 on the CTAs behind the KDA tasks' only
    # (``omap_of``), their weights in flight from their gemv's end
    omap: int = 1
    # a thread's wave / lane index: 1 the wave a scalar (the wave's first
    # thread is wave-uniform), the lane ``lane_iota``; 0 both from the rebuilt
    # thread index (per-lane arithmetic where the standalone bodies' is scalar)
    wv: int = 0
    # a CTA's K2 work ends with its stores drained (1): what a wave still has
    # in flight where the next layer's K1 starts counts against that K1's
    # first loads (``vmcnt`` counts stores)
    kdr: int = 1
    # ug's LDS operand addresses: 1 one base a region + a constant a step, 2
    # the base also made inside the task (``moe.stage_ug``); 0 as written for
    # the standalone K2 (there the compiler gets to the same form by itself)
    # 3..16 retain the first ugp-2 latent tiles and scales per thread
    # across tasks at S <= 8. The default reads those operands from LDS.
    ugp: int = 1
    # a thread's indices rebuilt behind a fresh read of the row's opaque zero:
    # 1 where K2 starts, 2 also in front of and behind the routed experts' ug
    # loop. What a stage derives from the thread index is then not the value
    # an earlier stage derived (one register held from that stage to this
    # one's last use): the ug loop's register pressure is the standalone K2's,
    # and its MFMA chain's LDS reads go a step ahead again
    fw: int = 2
    # the gated norm's weight loaded in front of its poll (1), not behind it
    nwp: int = 1
    # the recurrence's state stores issued behind the task's core rows (1), not
    # in front of its ONRM put: a wave's stores retire in order
    std: int = 1
    # K2's shared gate / up x copy: 1 loads-first when ``xb`` is (as K1's x), 0
    # as the standalone K2 writes it (that copy hides behind the w_sgu stream:
    # loads-first costs the standalone K2 0.2 us, rootcause.md "Stream test")
    gx: int = 1
    # 1: a row's ``skip_k1`` word is read (one LDS read and a branch a layer)
    ent: int = 0
    # 1: a null first delta consumes the preceding DSA layer's FINAL.
    handoff: int = 0
    # K2's load steps (the architect's ``layer.OPT_LEAN``, m2a.md "Round 2"; the
    # same words into the same registers and LDS words). Bits: 1 the down
    # task's scale codes of steps 0 and 1 from one load, 2 INTER and its scale
    # codes polled two pairs a load, 4 no look-ahead batch after a wave's last
    # down batch, 8 no look-ahead task after a CTA's last ug task, 16 the long
    # wait for INTER on one pair a thread of one wave before the full poll.
    # -1 (default): what ``layer.LEAN_ON`` names when ``opt`` has
    # ``layer.OPT_LEAN``, else 0, so a run built from the served option word
    # follows the separate launches; a value is taken as it is
    lean: int = -1
    # tiles a wave a down batch (0: 2 with ``layer.OPT_DOWN2``, else 5; 3: the
    # architect's 3-tile form of bit 27). -1 (default): ``layer.LEAN_ON``'s
    # under ``opt``'s ``layer.OPT_LEAN``, else 0
    dbt: int = -1
    # one-pair flags and small rows that several CTAs store side by side while
    # many poll them, a 64 B line a writer (the architect's XRDY finding,
    # m2a.md "Flags of several CTAs in one 64 B line"). Bits: 1 K1's XRDY (a
    # slice's flag), 2 K2's XRDY, 4 K1's WGT (a token's source weights), 8
    # K2's WGT. The regions are the run's own (``k1s_layout``); the same words.
    # -1 (default): 15 when ``lean`` has its four load-step bits (the build
    # that is measured and checked at 2 .. 16 rows), else 0
    xpad: int = -1
    # loads issued ahead of the poll or barrier they sat behind (the prober's
    # ``layer.OPT_WAITS``, statement order only). Bits: 1 the K2 body's (the
    # mix's in-norm weight, the route bias before the parts' poll, up's SHP
    # word), 2 the K1 body's mix (its in-norm weight; not shown to pay).
    # -1 (default): 1 when ``opt`` has ``layer.OPT_WAITS``, else 0
    waits: int = -1
    # C1: pair the K1 projections and prefetch the last BF16 chunks
    # during the preceding layer's K2 routing window.
    dma_in: int = 0

    def __post_init__(self):
        if self.tokens != 8 or self.qlen != 8 or self.state_len != 10:
            object.__setattr__(self, "dma_in", 0)
        wide = self.tokens > XB_ALL
        if self.xbn < 0:
            object.__setattr__(self, "xbn", 7 if wide else 0)
        if self.inproj < 0:
            object.__setattr__(self, "inproj", 3 if wide else 2)
        lean_on = bool(self.opt & k2.OPT_LEAN)
        if self.lean < 0:
            on = k2.LEAN_ON[1] | (16 if k2.LEAN_ON[0] else 0)
            object.__setattr__(self, "lean", on if lean_on else 0)
        if self.dbt < 0:
            object.__setattr__(self, "dbt", k2.LEAN_ON[2] if lean_on else 0)
        if self.waits < 0:
            object.__setattr__(self, "waits", 1 if self.opt & k2.OPT_WAITS else 0)
        if self.xpad < 0:
            # with the lean load steps (the combination measured and checked at
            # 2 .. 16 rows: jobs es4, ln3, bx7a / b / c), else today's layout
            object.__setattr__(self, "xpad", 15 if self.lean & 15 == 15 else 0)


ABI = KernelAbi(
    (
        "table",
        "nlayers",
        "scratch",
        "k1s",
        "peers",
        "rank",
        "epoch",
        "health",
        "alarm",
        "tl",
    )
)


def k1_key(key: RunBuild) -> kda.KdaPreBuild:
    """The standalone K1 build this run's K1 stages are."""
    return kda.KdaPreBuild(
        tokens=key.tokens,
        qlen=key.qlen,
        nblocks=key.nblocks,
        delta=True,
        state_len=key.state_len,
        eps=key.eps,
        out_eps=key.out_eps,
        onorm_eps=key.onorm_eps,
        lower_bound=key.lower_bound,
        stream_states=key.stream_states,
        inproj=key.inproj,
        lines=key.lines,
        tiled=key.tiled,
        kda0=key.kda0,
    )


def k2_key(key: RunBuild) -> k2.K2Build:
    """The standalone K2 build this run's K2 stages are."""
    return k2.K2Build(
        tokens=key.tokens,
        nblocks=key.nblocks,
        eps=key.m_eps,
        out_eps=key.m_out_eps,
        ln_eps=key.ln_eps,
        opt=key.opt & K2_OPT_KNOWN,
    )


def k1s_layout(key: RunBuild) -> dict:
    """The run's own scratch (``k1s``): K1's regions (its standalone layout),
    then the core hand-off's tagged rows (CT) and flags (CF) and the HRDY
    flags. K2's regions stay in the runner's scratch: K1(i + 1) starts on a
    CTA while others still poll K2(i)'s."""
    lay = dict(kda.scratch_layout(k1_key(key)))
    end = max(o + n for o, n in lay.values())
    s = key.tokens
    more = pair_layout(
        {
            "ct": s * PROJ // 2,
            "cf": (s // key.qlen) * NH * NVCH,
            "hrdy": NA,
        }.items(),
        start=(end + 63) // 64 * 64,
    )
    lay.update(more)
    if key.xpad:
        # the padded flag regions (``RunBuild.xpad``), 64 B aligned: K1's and
        # K2's are apart (K1(i + 1) runs while K2(i)'s are still polled)
        end = max(o + n for o, n in lay.values())
        lay.update(
            pair_layout(
                {
                    "xr1": NA * 8,
                    "xr2": NA * 8,
                    "wg1": s * wgt_stride(key),
                    "wg2": s * wgt_stride(key),
                }.items(),
                align=64,
                start=(end + 63) // 64 * 64,
            )
        )
    return lay


def k1s_bytes(key: RunBuild) -> int:
    return max(o + n for o, n in k1s_layout(key).values())


# ---------------------------------------------------------------- hand-offs
@traced
def delta_to_lds(c, task, dst):
    """The run's first layer: columns 128 task .. of the delta rows (the launch
    before wrote them) -> LDS ``dst``, as f32 (what ``kda.stage_slice`` reads)."""
    s, tid = c["S"], c["tid"]
    a = c["args"]
    n = s * QC
    for i in range_constexpr((n + THREADS - 1) // THREADS):
        e = fx.min(tid + THREADS * i, n - 1)
        t = e // QC
        cc = (e % QC) * 4
        v = ld_bf4(a["delta"], t * HIDDEN + task * COLS + cc)
        if tid + THREADS * i < n:
            for j in range_constexpr(4):
                fx.ptr_store(v[j], dst + (t * COLS + cc + j))
    gpu.barrier()


@traced
def reduce_keep(c, j, dst, out):
    """``moe.stage_reduce`` (one-shot, sentinel regions) of columns 128 j ..,
    kept: FINAL in rank order -> bf16 -> LDS ``dst`` as f32. ``c``: the layer's
    (the one before the slice that reads ``dst``) S, ``mb`` and ``finals_own``.
    ``out`` (checks only): also the plain rows the standalone K2 writes."""
    s, tid = c["S"], c["tid"]
    for i in range_constexpr((s * 64 + THREADS - 1) // THREADS):
        idx = tid + THREADS * i
        if idx < s * 64:
            t, cp = k2a.sent_item(idx, s)
            col = j * 128 + 2 * cp
            lo, hi = k2a.sent_sum(c, c["finals_own"], col, t, HIDDEN, rearm=False)
            fx.ptr_store(bf16_round(lo), dst + (t * COLS + 2 * cp))
            fx.ptr_store(bf16_round(hi), dst + (t * COLS + 2 * cp + 1))
            if const_expr(out is not None):
                w = (
                    fx.Vector.from_elements([lo, hi], fx.Float32)
                    .to(fx.BFloat16)
                    .bitcast(fx.Int32)[0]
                )
                bo.buffer_store(w, rsrc(out), (t * HIDDEN + col) // 2)
    gpu.barrier()


@traced
def rearm_final(c, j):
    """The sentinel words ``reduce_keep`` read, re-armed (off its path)."""
    s, tid = c["S"], c["tid"]
    for i in range_constexpr((s * 64 + THREADS - 1) // THREADS):
        idx = tid + THREADS * i
        if idx < s * 64:
            t, cp = k2a.sent_item(idx, s)
            col = j * 128 + 2 * cp
            rearm_sent(
                c["finals_own"],
                [k2a.sent_ix(src, col, t, s, HIDDEN) for src in range(TP_)],
            )


@traced
def kda_norm_run(c, c2, req, h, ch, task):
    """``kda.kda_norm`` with the core rows handed to this launch's o_proj: the
    same gated RMSNorm, bf16, as tagged pairs (K2's tag) -> CT, then the task's
    flag CF, put without a drain (the rows carry their own tags)."""
    L, tid = c["L"], c["tid"]
    a = c["args"]
    if tid < L * VCH:
        j = tid // VCH
        e = tid % VCH
        vr = ch * VCH + e
        # (``nwp`` 1) the norm weight's load in flight under the poll, not
        # one more round trip behind it
        wn = kda.ld_bf(a["on_w"], vr) if c["nwp"] else None
        got = c["poll"](
            [(c["onrm"], ((req * NH + h) * L + j) * NVCH + q, 1) for q in range(NVCH)]
            + [(c["proj"], (req * L + j) * kda.NPROJ + kda.G2_0 + h * kda.HD + vr, 1)]
        )
        stamp(c["on"], c["rtl"], tid, 8)
        ss = kda.sum_polled(got[:NVCH])
        r = hw_rsq(ss * fx.Float32(1.0 / kda.HD) + fx.Float32(c["onorm_eps"]))
        y = (
            fx.ptr_load(c["ol"] + (j * VCH + e))
            * r
            * (wn if c["nwp"] else kda.ld_bf(a["on_w"], vr))
            * kda.sigmoid(kda.f32_of(got[NVCH][0]))
        )
        at = (req * L + j) * PROJ + h * kda.HD + vr
        # lane e ^ 1 holds the pair's other half (VCH even: the same branch)
        w = bf16_pair(y, xshfl(y, 1))
        if e % 2 == 0:
            c2["put_words"](c2["ct"], at // 2, [w.bitcast(fx.Int32)])
        if const_expr(c["dbg"]):
            bo.buffer_store(y.to(fx.BFloat16), rsrc(a["core"]), at)
        if tid == 0:
            c2["put"](c2["cf"], task, fx.Int32(1))
    gpu.barrier()


@traced
def kda_tasks_run(c, c2, on, tls):
    """``kda.kda_tasks`` with ``kda_norm_run``."""
    s, L, tid, bid = c["S"], c["L"], c["tid"], c["bid"]
    if const_expr(c["pre"] >= 1):
        c["args"].pin(PIN_KDA)
    for task in range(first_task(bid, c["kda0"]), (s // L) * NH * NVCH, BLOCKS):
        req = task // (NH * NVCH)
        h = (task // NVCH) % NH
        ch = task % NVCH
        k = kda.kda_stage(c, req, h, ch)
        stamp(on, tls, tid, 7)
        if const_expr(c["kfast"] & 2):
            kda.kda_conv_rows(c, k, req, h, ch)
        else:
            kda.kda_conv(c, k, req, h, ch)
        stamp(on, tls, tid, 8)
        kda.kda_gates(c, k, req, h)
        stamp(on, tls, tid, 9)
        kda.kda_recur(c, k, req, h, ch)
        stamp(on, tls, tid, 10)
        kda_norm_run(c, c2, req, h, ch, task)
        stamp(on, tls, tid, 11)
        if const_expr(c["st_defer"]):
            kda.kda_state_flush(c, k)


NAP_ROUNDS = 1 << 15  # a nap wait gives way to the mailbox's poll (its limit)


@traced
def nap_wait(mb, a, i, nap):
    """Ahead of a poll of pair ``i`` of scratch region ``a``: the pair re-loaded
    every ``nap`` x 64 clocks until it carries this launch's tag (or
    NAP_ROUNDS: the poll behind it has the fail-stop)."""

    def load():
        return fx.Vector(
            bo.buffer_load(
                rsrc(a.value),
                fx.Int32(i) * 2,
                vec_width=2,
                dtype=T.i32,
                cache_modifier=CM_DEV,
            )
        )

    tag = mb.tag
    v = load()
    n = fx.Int32(0)
    while (v[1] != tag) & (n < NAP_ROUNDS):
        rocdl.s_sleep(nap)
        v = load()
        n = uniform(n + 1)


def omap_of(ntask):
    """``RunBuild.omap``: (first o_proj CTA, o_proj CTAs, rounds). o_proj's 448
    tasks on the CTAs behind the KDA tasks' (CTAs 0 .. ntask - 1 are busy with
    the KDA tail until the core rows exist; the others are idle from their
    gemv's end and hold o_proj's weights by then). At most half the grid is
    left out: past 128 KDA tasks the last KDA CTAs take o_proj tasks too."""
    ob0 = min(ntask, BLOCKS // 2)
    n_o = BLOCKS - ob0
    return ob0, n_o, (k2.OTASKS + n_o - 1) // n_o


@traced
def oproj_tasks(c, g, step, rounds, on, rtl):
    """o_proj tasks g, g + step, .. (``rounds``; past 447: none) on the core
    rows this launch's KDA tasks hand over: the tasks' weights in flight, then
    the KDA tasks' flags (a thread a flag), then the tagged rows -> LDS."""
    tid = c["tid"]
    nf = c["ntask"]
    assert nf <= THREADS

    def loads():
        return [
            k2a.o_loads(
                c,
                fx.min(g + step * j, k2.OTASKS - 1),
                (g + step * j < k2.OTASKS) if (j + 1) * step > k2.OTASKS else None,
            )
            for j in range(rounds)
        ]

    if const_expr(not c["ohold"]):
        ops = loads()
    if const_expr(c["cflag"]):
        if const_expr(c["cflag"] == 2):
            # one thread of the CTA waits for one of the last KDA tasks' flags
            # (the gemv CTAs' tasks end last) before a thread a flag spins:
            # device-scope loads from ~100 threads on each of 160 CTAs
            late = nf - min(nf, 40) + c["bid"] % min(nf, 40)
            if tid == 0:
                c["poll"]([(c["cf"], late, 1)])
            gpu.barrier()
        if tid < nf:
            if const_expr(c["nap"] > 0):
                nap_wait(c["mb"], c["cf"], tid, c["nap"])
            c["poll"]([(c["cf"], tid, 1)])
        gpu.barrier()
    if const_expr(c["ohold"]):
        ops = loads()
    stamp(on, rtl, tid, 1)
    for t0, n in gemv.token_tiles(c["S"]):
        kda.poll_rows_to_lds(
            c, c["ct"], k2a.OK, n, c["xl"], k2a.OK + k2a.LDS_PAD, k2a.OK, 0, t0
        )
        stamp(on, rtl, tid, 2)
        for j in range_constexpr(rounds):
            t = g + step * j
            if t < k2.OTASKS:
                k2a.stage_o(c, t, ops[j], t0, n)


@traced
def stage_oproj_run(c, gi, on, rtl):
    """``layer.stage_oproj`` in the run: ``gi`` the CTA's standalone o_proj
    task index (``omap`` 0: tasks gi, gi + 256); ``omap`` 1: ``omap_of``'s
    placement (a CTA in front of it has no o_proj task and no core poll)."""
    if const_expr(c["omap"]):
        ob0, step, rounds = omap_of(c["ntask"])
        if c["bid"] >= ob0:
            oproj_tasks(c, c["bid"] - ob0, step, rounds, on, rtl)
    else:
        oproj_tasks(c, gi, k2.O_N, k2.O_ROUNDS, on, rtl)


@traced
def run_sdown_early(c, bid, w_sd):
    """(``tail``) Every shared-down task on the stream CTAs, task k on CTA
    56 + k mod 200 (k -> row group (k + 56 rank) mod 448, as ``moe.run_sdown*``:
    the same tasks, the same arithmetic): a CTA's tasks' weights in flight
    before H is polled."""
    lo = c["rank"] * k2b.UP_TASKS
    n = BLOCKS - NA
    last = k2b.SD_TASKS - 1
    ks = [bid - NA + n * i for i in range((k2b.SD_TASKS + n - 1) // n)]
    ops = [
        gemv.loads(
            c["lane"],
            c["wave"],
            w_sd,
            ((fx.min(k, last) + lo) % k2b.SD_TASKS) * k2b.ROWS,
            k2b.SI,
        )
        for k in ks
    ]
    k2b.load_h(c)
    for i in range_constexpr(len(ks)):
        if ks[i] < k2b.SD_TASKS:
            k2b.stage_sdown(c, (ks[i] + lo) % k2b.SD_TASKS, ops[i])


# ---------------------------------------------------------------- a layer
def load_x(c, t0, n):
    """``kda.load_x``; ``RunBuild.xb``: loads-first."""
    if c["xb"]:
        gemv.rows_to_lds_first(
            c["tid"],
            c["xbuf"],
            HIDDEN,
            n,
            c["xl"],
            HIDDEN + kda.LDS_PAD,
            CM_DEV,
            t0=t0,
            batch=c["xbn"],
        )
    else:
        kda.load_x(c, t0, n)


# The tail of K2's xl is idle after the early projections. Keep the last
# 64 KiB of the next K1 projection here. The first row primes itself.
DMA_BASE = 60 * 1024
DMA_BYTES = 64 * 1024


def dma_byte(lane, wave, rg, q, tiled, lines):
    """Same four 16-byte operands as kda.gemv_loads, in byte units."""
    ch = wave + WAVES * (kda.PER_WAVE - 1)
    if tiled:
        return rg * 16 * HIDDEN * 2 + ch * 4096 + q * 1024 + lane * 16
    if lines:
        r = rg * 16 + lane % 8 + 8 * (q % 2)
        k = ch * 128 + lane % 16 // 8 * 32 + lane // 16 * 8 + 64 * (q // 2)
    else:
        r = rg * 16 + lane % 16
        k = ch * 128 + lane // 16 * 8 + 32 * q
    return 2 * (r * HIDDEN + k)


def dma_pos(lane, q, lines):
    """Consume DMA's whole lines directly in MFMA order."""
    if lines:
        return (
            (2 * (q // 2) + lane % 16 // 8) * 64
            + lane // 16 * 16
            + (q % 2) * 8
            + lane % 8
        )
    return q * 64 + lane


@traced
def dma_prime(c, key, w_in, dst):
    lane, wave, bid = c["lane"], c["wave"], c["bid"]
    if bid >= NA:
        # The last CTA can have one live group. All following CTAs
        # duplicate the last weight group and suppress the result.
        g = 2 * (bid - NA)
        base = fx.Int32(fx.ptrtoint(dst)) + wave * 8192
        for j in range_constexpr(2):
            rg = fx.min(g + j, kda.GEMV_TASKS - 1)
            for q in range_constexpr(4):
                offset = dma_byte(lane, wave, rg, q, key.tiled, key.lines)
                src = fx.to_llvm_ptr(
                    fx.inttoptr(
                        fx.PointerType.get(T.i8, fx.AddressSpace.Global),
                        fx.Int64(w_in) + fx.Int64(offset),
                    )
                )
                target = fx.to_llvm_ptr(
                    fx.inttoptr(
                        fx.PointerType.get(T.i8, fx.AddressSpace.Shared),
                        fx.Int64(uniform(base + (j * 4 + q) * 1024)),
                    )
                )
                rocdl.global_load_lds(
                    src, target, 16, 0, aux=ir.IntegerAttr.get(T.i32, CM_NT)
                )


def dma_operands(c, j):
    start = c["dma"] + (c["wave"] * 2 + j) * 1024
    return [
        fx.Vector(
            fx.ptr_load(
                start + 4 * dma_pos(c["lane"], q, c["lines"]),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
        )
        for q in range(4)
    ]


def native_x_reads(c):
    """Get this wave's seven chunks. CM_DEV pairs with stage_mix's publish."""
    desc = rsrc(c["xbuf"])
    lane, wave = c["lane"], c["wave"]
    return [
        [
            fx.Vector(
                bo.buffer_load(
                    desc,
                    ((wave + WAVES * i) * 128 + p * 64 + lane) * 4,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=CM_DEV,
                )
            )
            for p in range(2)
        ]
        for i in range(kda.PER_WAVE)
    ]


def native_gemv(c, gi, x, ops0, ops1):
    """Two 16x8 outputs, one register copy of the BF16 input tile."""
    a = fx.Vector.filled(4, 0.0, fx.Float32)
    b = fx.Vector.filled(4, 0.0, fx.Float32)
    for i in range(kda.PER_WAVE):
        if i == kda.PER_WAVE - 1:
            w0, w1 = dma_operands(c, 0), dma_operands(c, 1)
        else:
            w0 = kda.line_ops(ops0[i]) if c["lines"] else ops0[i]
            w1 = kda.line_ops(ops1[i]) if c["lines"] else ops1[i]
        for q in range(4):
            v = x[i][q // 2]
            if q % 2:
                v = kda.native_odd(v)
            v = v.bitcast(fx.BFloat16)
            a = kda.mfma_bf16(w0[q].bitcast(fx.BFloat16), v, a)
            b = kda.mfma_bf16(w1[q].bitcast(fx.BFloat16), v, b)
        if len(ops0) < kda.PER_WAVE - 1:
            ops0 = ops0 + kda.gemv_loads(c, 2 * gi, [len(ops0)])
        if len(ops1) < kda.PER_WAVE - 1:
            ops1 = ops1 + kda.gemv_loads(c, 2 * gi + 1, [len(ops1)])
    return a, b


@traced
def native_input(c, gi):
    """Read X once into registers. No store to xl, one reduction barrier."""
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    on, tls, rtl = c["on"], c["tls"], c["rtl"]
    xp = c.get("xpad", 1)
    # Nine weight chunks (144 vector registers) in flight before X.
    # Stream three more as the preceding MFMAs retire. Two arrived by DMA.
    ops0 = kda.gemv_loads(c, 2 * gi, range(5))
    ops1 = kda.gemv_loads(c, 2 * gi + 1, range(4))
    stamp(on, rtl, tid, 5)
    if lane < kda.PER_WAVE:
        c["poll"]([(c["xrdy"], (wave + WAVES * lane) * xp, 1)])
    # All lanes consume only the slices polled by this wave. Its last
    # weight chunks have the same owner. Complete DMA before the LDS reads.
    llvm.inline_asm(None, [], "s_waitcnt vmcnt(0)", "~{memory}", has_side_effects=True)
    x = native_x_reads(c)
    stamp(on, tls, tid, 4)
    a, b = native_gemv(c, gi, x, ops0, ops1)
    if lane % 16 < 8:
        # Accumulator columns 8..15 are dead. Use their slots for group 1.
        at = (wave * 64 + lane) * 4
        fx.ptr_store(a, red + at)
        fx.ptr_store(b, red + (at + 32))
    gpu.barrier()
    stamp(on, tls, tid, 5)
    tt, r = tid // 32, tid % 16
    half = tid // 16 % 2
    rg = 2 * gi + half
    if (tid < 256) & (rg < kda.GEMV_TASKS):
        v = kda.bf16r(kda.row_sum(red, r, tt + 8 * half))
        c["put"](c["proj"], tt * kda.NPROJ + rg * 16 + r, v)
    gpu.barrier()
    stamp(on, tls, tid, 6)


@traced
def k1_body(c, c2, cp, key, li):
    """K1 of the layer (``kda.build``'s kernel body, its stages) behind the
    hand-off in. ``c``: K1's context, ``c2``: the core hand-off's (this layer's K2
    mailbox, CT and CF), ``cp``: the previous layer's FINAL (its mailbox)."""
    s = key.tokens
    tid, bid = c["tid"], c["bid"]
    on, tls, rtl = c["on"], c["tls"], c["rtl"]
    hand = c["delta_lds"]
    if const_expr(key.pre >= 2):
        c["args"].pin(PIN_K1)
    if bid < NA:
        # INVARIANT (the AttnRes worker's jobs megaar_rk1 / rk3 / rk4,
        # megakernel/attnres.md 12.5 - 12.7): inside one launch a prefix word is
        # stored and then loaded again by the SAME THREAD of the SAME CTA, in
        # every layer. K1's slice stage and K2's seam (``k2_body``'s
        # ``stage_slice_pre`` / ``stage_slice``) use one thread order (e = tid +
        # THREADS i, row = e // QC, t = row // ns, src = row % ns; the thread
        # with src == nb folds prefix + delta, stores it, and is the one whose
        # later load of that word is used). Nothing else orders these accesses:
        # the stores are plain (XCD-local, not CM_DEV), no store is drained
        # between a wave's store and another wave's load or store of the same
        # word, and there is no flag. So a stage that stores the prefix from
        # another CTA (another XCD) is read stale or not at all by the slices
        # behind it in the same launch, and one that stores it from another
        # thread of the right CTA races the seam's load and store. Across
        # launches there is no such constraint.
        # the slice's loads first: in flight under the hand-off's poll
        sld = k2a.slice_loads(c, bid)
        stamp(on, rtl, tid, 4)
        if li > 0:
            reduce_keep(cp, bid, hand, cp["out_dbg"])
        if li == 0:
            delta_to_lds(c, bid, hand)
        stamp(on, rtl, tid, 0)
        if const_expr(key.late == 2):
            if tid == 0:
                c["put"](c["hrdy"], bid, fx.Int32(1))
        k2a.stage_slice_pre(c, bid, sld)
        stamp(on, tls, tid, 1)
        kda.stage_gates(c, bid)
        stamp(on, tls, tid, 2)
        kda.stage_mix(c, bid)
        stamp(on, tls, tid, 3)
        if li > 0:
            rearm_final(cp, bid)
    if bid >= NA:
        gi = bid - NA
        rg0 = 2 * gi
        rg1 = 2 * gi + 1
        stamp(on, rtl, tid, 7)
        if const_expr(key.late == 1):
            if li > 0:
                if tid < s:
                    cp["mb"].poll([(cp["lnrdy"], tid, 1)])
            gpu.barrier()
        if const_expr(key.late == 2):
            if tid < NA:
                c["poll"]([(c["hrdy"], tid, 1)])
            gpu.barrier()
        if const_expr(key.dma_in):
            native_input(c, gi)
        else:
            ops0 = kda.gemv_loads(c, rg0, range(kda.PER_WAVE))
            # group 1's first ``pre`` chunks in flight before the XRDY poll
            pre = key.inproj if s <= kda.XT else 0
            ops1 = kda.gemv_loads(c, rg1, range(pre))
            stamp(on, rtl, tid, 5)
            if const_expr(key.xnap > 0):
                # the XRDY wait throttled: a gemv CTA is here long before x
                # (``late`` 0), and its spin's loads share the path its own and
                # the other CTAs' in_proj streams come in on
                if tid < NA:
                    nap_wait(
                        c["mb"], c["xrdy"], tid * (8 if key.xpad & 1 else 1), key.xnap
                    )
            kda.wait_x(c)
            if const_expr(s <= kda.XT):
                load_x(c, 0, s)
                stamp(on, tls, tid, 4)
                ops1 = ops1 + kda.gemv_loads(c, rg1, range(pre, max(pre, 4)))
                kda.stage_gemv(c, rg0, ops0, 0, s)
                stamp(on, tls, tid, 5)
                ops1 = ops1 + kda.gemv_loads(c, rg1, range(max(pre, 4), kda.PER_WAVE))
                kda.stage_gemv(c, rg1, ops1, 0, s)
                stamp(on, tls, tid, 6)
            else:
                stamp(on, tls, tid, 4)
                for t0, n in gemv.token_tiles(s, kda.XT):
                    load_x(c, t0, n)
                    kda.stage_gemv(c, rg0, ops0, t0, n)
                stamp(on, tls, tid, 5)
                ops1 = kda.gemv_loads(c, rg1, range(kda.PER_WAVE))
                for t0, n in gemv.token_tiles(s, kda.XT):
                    load_x(c, t0, n)
                    kda.stage_gemv(c, rg1, ops1, t0, n)
                stamp(on, tls, tid, 6)
    kda_tasks_run(c, c2, on, tls)


def rekey(c, key):
    """``RunBuild.fw`` 2: this thread's indices rebuilt (``c``'s) behind a
    fresh read of the opaque zero -> (tid, bid)."""
    if key.fw >= 2:
        tid, bid, lane, wave = c["fresh"]()
        c.update(tid=tid, bid=bid, lane=lane, wave=wave)
    return c["tid"], c["bid"]


@traced
def k2_body(c, key):
    """K2 of the layer (``layer.build``'s kernel body for a KDA layer, its
    stages) up to ``up``: the final reduce is the next layer's hand-off in (or,
    for the run's last layer, after the loop)."""
    s = key.tokens
    tid, bid = c["tid"], c["bid"]
    on, tls, rtl = c["tl_on"], c["tls"], c["rtl"]
    a = c["args"]
    if const_expr(key.pre >= 2):
        a.pin(PIN_K2)
    sent = k2.k2_sent(k2_key(key))
    rlogp = c["rlog_parts"]
    h0 = 20 if key.opt & k2.OPT_H20 else k2.H0
    h_late = bool(key.opt & k2.OPT_H_LATE) and not key.tail
    stamp(on, tls, tid, 0)
    # ---- o_proj on every CTA past AttnRes's
    eb = bid - k2.E0
    lb = eb - k2b.R_TASKS
    is_r = (bid >= k2.E0) & (eb < k2b.R_TASKS)
    is_l = (bid >= k2.E0 + k2b.R_TASKS) & (lb < k2b.L_TASKS)
    if is_r:
        stage_oproj_run(c, bid - k2.O0, on, rtl)
        stamp(on, tls, tid, 1)
        rops = k2b.early_loads(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS)
        k2b.early_compute(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS, rops)
    if is_l:
        stage_oproj_run(c, bid - k2.O0, on, rtl)
        stamp(on, tls, tid, 1)
        lops = k2b.early_loads(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS)
        k2b.early_compute(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS, lops)
    if (bid >= k2.O0) & ~is_r & ~is_l:
        stage_oproj_run(c, bid - k2.O0, on, rtl)
        stamp(on, tls, tid, 1)
        gi = bid - k2.O0
        if gi < k2b.G_TASKS:
            k2b.early_compute(c, 2, gi, 0, k2b.early_loads(c, 2, gi, 0))
    # ---- AttnRes: the reduced o_proj -> x; then route / SiTU
    if bid < NA:
        stage_oproj_run(c, bid + BLOCKS - NA, on, rtl)
        stamp(on, tls, tid, 18)
        if const_expr(key.opt & k2.OPT_PRELOAD):
            sld = k2a.slice_loads(c, bid)
            k2a.stage_reduce(c, bid)
            stamp(on, tls, tid, 1)
            k2a.stage_slice_pre(c, bid, sld)
        else:
            k2a.stage_reduce(c, bid)
            stamp(on, tls, tid, 1)
            kda.stage_slice(c, bid)
        stamp(on, tls, tid, 2)
        kda.stage_gates(c, bid)
        stamp(on, tls, tid, 8)
        kda.stage_mix(c, bid)
        if const_expr(sent and (key.opt & k2.OPT_SENT)):
            k2a.rearm_ar(c, bid)
        stamp(on, tls, tid, 9)
        hb = (bid + NA - h0) % NA
        if const_expr(not h_late):
            for rr in range_constexpr((s + NA - 1) // NA):
                if hb + NA * rr < s:
                    k2b.stage_h(c, hb + NA * rr)
            stamp(on, tls, tid, 13)
        for rr in range_constexpr((s + NA - 1) // NA):
            if bid + NA * rr < s:
                if const_expr(rlogp and bool(waits_of(key) & 1)):
                    # (layer.OPT_WAITS) the bias loads before the parts' poll
                    bias_v = k2b.route_bias(c)
                    k2b.route_parts(c, bid + NA * rr)
                    stamp(on, tls, tid, 19)
                    k2b.stage_route(c, bid + NA * rr, bias_v)
                else:
                    if const_expr(rlogp):
                        k2b.route_parts(c, bid + NA * rr)
                        stamp(on, tls, tid, 19)
                    k2b.stage_route(c, bid + NA * rr)
        stamp(on, tls, tid, 10)
    if bid >= NA:
        stamp(on, tls, tid, 2)
        if const_expr(key.tail):
            run_sdown_early(c, bid, a["w_sd"])
            stamp(on, rtl, tid, 6)
    # ---- the routed experts
    tid, bid = rekey(c, key)
    if const_expr(key.dma_in):  # noqa: SIM102 - compile-time guard
        # Read the descriptor inside the guard, including at MAX_LAYERS.
        if c["more_layers"]:
            dma_prime(c, key, c["next_w_in"](), c["xl"] + DMA_BASE // 4)
    if const_expr(k2b.few_rows(s)):
        k2b.load_latq4(c)
    else:
        k2b.load_latq(c)
    stamp(on, tls, tid, 12)
    latent = k2b.ug_latent(c, key.ugp)
    nt = k2b.load_route(c)
    stamp(on, tls, tid, 11)
    total = nt * k2b.UG_GROUPS
    last = total - 1
    task = BLOCKS - 1 - bid
    ops = k2b.ug_loads(c, fx.min(task, last))
    if const_expr(bool(lean_of(key) & 8)):
        # the CTA's last task issues no task after it (a full clamped set of
        # loads the wave would retire in front of the next stage's first load)
        while task + BLOCKS < total:
            nxt = task + BLOCKS
            ops_n = k2b.ug_loads(c, nxt)
            k2b.stage_ug(c, task, ops, latent)
            if const_expr(on):
                if task < 3 * BLOCKS:
                    stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
            task = nxt
            ops = ops_n
        if task < total:
            k2b.stage_ug(c, task, ops, latent)
            if const_expr(on):
                if task < 3 * BLOCKS:
                    stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
    else:
        while task < total:
            nxt = task + BLOCKS
            ops_n = k2b.ug_loads(c, fx.min(nxt, last))
            k2b.stage_ug(c, task, ops, latent)
            if const_expr(on):
                # (timeline builds) the CTA's first three ug tasks' ends: 14, 17, 20
                if task < 3 * BLOCKS:
                    stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
            task = nxt
            ops = ops_n
    tid, bid = rekey(c, key)
    stamp(on, tls, tid, 3)
    if const_expr(h_late):
        if bid < NA:
            hb = (bid + NA - h0) % NA
            for rr in range_constexpr((s + NA - 1) // NA):
                if hb + NA * rr < s:
                    k2b.stage_h(c, hb + NA * rr)
            stamp(on, tls, tid, 13)
    if bid < k2b.DOWN_TASKS:
        if const_expr(key.opt & k2.OPT_DOWN_STREAM and s <= 8):
            dops = k2b.down_win_loads(c, bid, nt)
        else:
            dops = k2b.down_loads(c, bid, nt, fx.min(c["wave"], nt - 1))
        if const_expr(k2b.inter_lds(s)):
            k2b.load_inter(c)
        stamp(on, tls, tid, 15)
        if const_expr(key.opt & k2.OPT_DOWN_STREAM and s <= 8):
            k2b.stage_down_win(c, bid, nt, dops)
        else:
            k2b.stage_down(c, bid, nt, dops)
        stamp(on, tls, tid, 16)
    if const_expr(key.tail):
        pass
    elif const_expr(key.opt & k2.OPT_SDOWN_FIRST):
        k2b.run_sdown_first(c, bid, a["w_sd"])
        k2b.run_sdown_rest(c, bid, a["w_sd"])
    else:
        k2b.run_sdown_rest(c, bid, a["w_sd"])
        k2b.run_sdown(c, bid, a["w_sd"])
    stamp(on, tls, tid, 4)
    if (bid >= k2b.LN0) & (bid < k2b.LN0 + k2b.LN_TASKS):
        k2b.run_lnorm(c, bid)
    stamp(on, tls, tid, 5)
    if bid < k2b.UP_TASKS * k2b.up_splits(s):
        k2b.run_up(c, bid)
    stamp(on, tls, tid, 6)
    stamp(on, rtl, tid, 3)
    if const_expr(key.kdr):
        rocdl.s_waitcnt(vmcnt=0)


_BUILDS: dict = {}


def build(key: RunBuild):
    if key in _BUILDS:
        return _BUILDS[key]
    s, L = key.tokens, key.qlen
    ns = key.nblocks + 1
    kk1, kk2 = k1_key(key), k2_key(key)
    assert 1 <= s <= k2.SENT_ROWS and s % L == 0 and L <= 16 and key.nblocks >= 1
    # the hand-off's reduce is the one-shot sentinel all-reduce
    assert k2.k2_sent(kk2) and (key.opt & k2.OPT_SENT_FINAL)
    assert s <= 8 or (key.opt & k2.OPT_FIN_ONE)
    assert key.late in (0, 1, 2)
    if key.dma_in:
        # A skipped K1 cannot consume the first row's transfers. Delayed
        # in_proj and the CTA-wide X wait use a different schedule.
        assert key.dma_in == 1 and s == L == 8 and key.state_len == 10
        assert not (key.ent or key.late or key.xnap)
        assert (WAVES, kda.PER_WAVE, kda.KCH, kda.ROWS) == (8, 7, 128, 16)
        assert NA == WAVES * kda.PER_WAVE and HIDDEN == NA * kda.KCH
    assert not key.handoff or (
        s == L == 8
        and key.handoff == 1
        and key.opt & k2.OPT_FIN_ONE
        and not (key.ent or key.late or key.dbg or key.timeline)
    )
    # a block-write row: every source's slice in LDS (no block re-read behind
    # its store), the MLP seam on preloaded words (``back.stage_slice_pre``)
    assert not key.bw or (
        key.nblocks >= 2 and kda.vals_all(s, ns) and (key.opt & k2.OPT_PRELOAD)
    )
    lay1 = k1s_layout(key)
    lay2 = k2.scratch_layout(kk2)
    play = k2.peer_layout(s)
    half = k2.peer_bytes(s) // 2
    vextra = s * COLS * 4
    xrow = HIDDEN + kda.LDS_PAD

    few = k2b.few_rows(s)
    pad_lq = few and bool(key.opt & k2.OPT_LDS_PAD)
    pad_ip = k2b.inter_lds(s) and bool(key.opt & k2.OPT_LDS_PAD)
    nkof = k2b.max_u(s) * s if few else 1
    nslot = 1 if few else k2b.max_u(s) + 1
    npick = 1 if few else s * k2b.TOPK
    ntile = 1 if few else k2b.max_tiles(s)
    nq = s * k2b.TOPK if k2b.inter_lds(s) else 1
    ntl = MAX_LAYERS * TL_POINTS if key.timeline else 2

    # ---- K2's LDS (``layer.build``'s)
    @fx.struct
    class RouteLds:
        route: fx.Array[fx.Int32, s * 2 * k2b.TOPK, 16]
        eslot: fx.Array[fx.Int32, k2b.E, 16]
        expert: fx.Array[fx.Int32, k2b.max_u(s), 16]
        kof: fx.Array[fx.Int32, nkof, 16]
        first: fx.Array[fx.Int32, nslot, 16]
        tfirst: fx.Array[fx.Int32, nslot, 16]
        order: fx.Array[fx.Int32, npick, 16]
        tslot: fx.Array[fx.Int32, ntile, 16]
        scan: fx.Array[fx.Int32, WAVES, 16]

    @fx.struct
    class RedF:
        v: fx.Array[fx.Float32, WAVES * 64 * 4, 16]

    @fx.struct
    class RedI:
        v: fx.Array[fx.Int32, WAVES * 64 * 4, 16]

    @fx.union
    class RedLds:
        f: RedF
        i: RedI

    xl_words = k2.xl_words(s)
    if key.dma_in:
        xl_words = max(xl_words, (DMA_BASE + DMA_BYTES) // 4)

    @fx.struct
    class EarlyLds:
        xl: fx.Array[fx.Int32, xl_words, 16]
        av: fx.Array[fx.Float32, THREADS, 16]

    @fx.struct
    class AttnLds:
        vals: fx.Array[fx.Float32, kda.vals_words(s, ns, vextra), 16]
        dl: fx.Array[fx.Float32, s * COLS, 16]

    @fx.struct
    class UgLds:
        latq: fx.Array[fx.Int32, s * (k2b.LAT // 8 + 4 * pad_lq), 16]
        latsc: fx.Array[fx.Int32, k2b.latsc_words(s) + s * pad_lq, 16]

    @fx.struct
    class DownLds:
        interq: fx.Array[fx.Int32, nq * (48 + 4 * pad_ip), 16]
        intsc: fx.Array[fx.Int32, nq * k2b.UG_GROUPS, 16]
        contrib: fx.Array[fx.Float32, s * k2b.TOPK * k2b.ROWS, 16]

    @fx.union
    class StageLds:
        early: EarlyLds
        attn: AttnLds
        ug: UgLds
        down: DownLds

    @fx.struct
    class K2Lds:
        route: RouteLds
        stage: StageLds

    # ---- K1's roles (``kda.build``'s)
    @fx.struct
    class K1AttnLds:
        vals: fx.Array[fx.Float32, kda.vals_words(s, ns), 16]

    @fx.struct
    class K1GemvLds:
        xl: fx.Array[fx.Int32, min(s, kda.XT) * xrow // 2, 16]

    @fx.struct
    class K1KdaLds:
        fa: fx.Array[fx.Float32, L * kda.HD, 16]
        qkl: fx.Array[fx.Float32, L * 2 * kda.HD, 16]
        decay: fx.Array[fx.Float32, L * kda.HD, 16]
        vloc: fx.Array[fx.Float32, L * VCH, 16]
        ol: fx.Array[fx.Float32, L * VCH, 16]
        beta: fx.Array[fx.Float32, 16, 16]

    # a CTA is in one layer's K1 role or in its K2 at a time
    @fx.union
    class MainLds:
        k2: K2Lds
        attn: K1AttnLds
        gemv: K1GemvLds
        kda: K1KdaLds

    # what outlives a role: the stamps, the reductions' scratch, the hand-off
    @fx.struct
    class Smem:
        tls: fx.Array[fx.Int64, ntl, 16]
        hand: fx.Array[fx.Float32, s * COLS, 16]
        ltab: fx.Array[fx.Int32, 2 * ENTRIES if key.tab else 2, 16]

    if key.dma_in:
        # StageLds aliases xl. From the end of the early K2 projections
        # until the next K1 GEMV, only UG, down, shared-down and latent-up
        # can write this region. The latter two use the low part of xl.
        # Only GEMV CTAs (bid >= NA) issue DMA. They never run K1 AttnRes
        # and finish reading these weights before entering any KDA task.
        assert max(lds_bytes(UgLds), lds_bytes(DownLds)) <= DMA_BASE
        assert 2 * s * (max(k2b.SI, k2b.LAT) + gemv.LDS_PAD) <= DMA_BASE
        assert DMA_BYTES == WAVES * 2 * 4 * 64 * 16
    total_lds = lds_bytes(Smem) + lds_bytes(RedLds) + lds_bytes(MainLds)
    assert total_lds <= LDS_BYTES, total_lds

    keyed = key_tuple(key, kda._SOURCES)
    name = (
        f"k3_mono_kda_run_s{s}_l{L}_nb{key.nblocks}_o{key.opt}_late{key.late}"
        f"_ip{key.inproj}_k{key.kda0}_cf{key.cflag}_tail{key.tail}_tab{key.tab}_nap{key.nap}"
        f"_xb{key.xb}n{key.xbn}_pre{key.pre}_oh{key.ohold}_xn{key.xnap}_om{key.omap}_wv{key.wv}_kd{key.kdr}_ug{key.ugp}_fw{key.fw}_nw{key.nwp}_sd{key.std}_gx{key.gx}"
        + (f"_kf{key.kfast}" if key.kfast else "")
        + ("_dma" if key.dma_in else "")
        + (f"_en{key.ent}" if key.ent else "")
        + (f"_hf{key.handoff}" if key.handoff else "")
        + (f"_ln{lean_of(key)}" if lean_of(key) else "")
        + (f"_db{dbt_of(key)}" if dbt_of(key) else "")
        + (f"_xp{key.xpad}" if key.xpad else "")
        + (f"_wt{waits_of(key)}" if waits_of(key) else "")
        + ("_ns" if key.stream_states else "")
        + ("_tile" if key.tiled else "_ln" if key.lines else "")
        + ("_t" if key.timeline else "")
        + ("_dbg" if key.dbg else "")
        + ("_bw" if key.bw else "")
    )

    @traced
    def layer_iter(env, li):
        """Layer ``li`` of the run on this CTA."""
        r0 = li * ROW_WORDS
        # the row's opaque zero (``ROW_INTS``): nothing below is loop-invariant
        z64 = ent64(env, r0 + _AT["zero"] // 8)
        z = fx.Int32(z64)

        def indices(zz):
            """(tid, bid, lane, wave) behind the opaque zero ``zz``."""
            t = (env["w64"] + lane_iota(zz)) & (THREADS - 1)
            b = (env["bid"] + zz) & (BLOCKS - 1)
            if const_expr(key.wv):
                return (
                    t,
                    b,
                    lane_iota(zz) & 63,
                    (env["w64"] // 64 + zz) & (THREADS // 64 - 1),
                )
            return t, b, t % 64, t // 64

        def fresh():
            return indices(ent32(env, r0 + _AT["zero"] // 8))

        tid, bid, lane, wave = indices(z)
        scratch, k1s = env["scratch"] + z64, env["k1s"] + z64
        rank = env["rank"] + z
        tagbase, health, alarm = env["tagbase"], env["health"] + z64, env["alarm"] + z64
        slot = ent32(env, r0 + _AT["slot"] // 8)
        # the layer before (its FINAL regions): row li - 1 (li > 0)
        p0 = fx.max(li - 1, 0) * ROW_WORDS
        pslot = ent32(env, p0 + _AT["slot"] // 8)
        if const_expr(key.handoff):
            pslot = (li == 0).select(slot - 1, pslot)
        on = key.timeline
        tl0 = env["tls"] + li * TL_POINTS
        # (a wait record's constant words too: + the opaque zero)
        ids = {n: fx.Int32(i) + z for n, i in region_ids(REGIONS).items()}
        mb1 = Mailbox(tagbase + slot, health, alarm, ids)
        mb2 = Mailbox(tagbase + (128 + slot), health, alarm, ids)
        mbp = Mailbox(tagbase + (128 + pslot), health, alarm, ids)
        # ---- K1's context (``kda.build``)
        c1 = {
            "S": s,
            "L": L,
            "NS": ns,
            "NB": key.nblocks,
            "SL": key.state_len,
            "tid": tid,
            "bid": bid,
            "lane": lane,
            "wave": wave,
            "delta": True,
            "delta_lds": env["hand"],
            "eps": key.eps,
            "out_eps": key.out_eps,
            "onorm_eps": key.onorm_eps,
            "lb": key.lower_bound,
            "kda0": key.kda0,
            "write_idx": -1,
            # the row is a block-write layer (0 / 1; ``RunBuild.bw``)
            "bw": ent32(env, r0 + _AT["bw"] // 8) if key.bw else None,
            "st_cm": (CM_NT | CM_DEV) if key.stream_states else 0,
            "ring": False,
            "vals_all": kda.vals_all(s, ns),
            "lines": key.lines and not key.tiled,
            "tiled": key.tiled,
            "put": mb1.put,
            "poll": mb1.poll,
            "mb": mb1,
            "red": env["red"],
            "vals": env["k1_vals"],
            "xl": env["k1_xl"],
            "fa": env["fa"],
            "qkl": env["qkl"],
            "decay": env["decay"],
            "vloc": env["vloc"],
            "ol": env["ol"],
            "beta": env["beta"],
            "xbuf": k1s + fx.Int64(lay1["x"][0]),
            "args": RowArgs(env, r0),
            "on": on,
            "tls": tl0,
            "rtl": tl0 + TL_RUN,
            "dbg": key.dbg,
            "xb": key.xb,
            "xbn": key.xbn,
            "pre": key.pre,
            "nwp": key.nwp,
            "native_x": bool(key.dma_in),
            "dma": env["xl"] + DMA_BASE // 4 if key.dma_in else None,
            "st_defer": bool(key.std),
            "kfast": key.kfast if L == 8 and key.state_len == 10 else 0,
        }
        for region in kda.REGIONS + ("hrdy",):
            c1[region] = sreg(k1s, lay1[region][0], region)
        if key.xpad & 1:
            c1["xrdy"] = sreg(k1s, lay1["xr1"][0], "xr1")
            c1["xpad"] = 8
        if key.xpad & 4:
            c1["wgt"] = sreg(k1s, lay1["wg1"][0], "wg1")
            c1["wst"] = wgt_stride(key)
        c1["waits"] = bool(waits_of(key) & 2)
        if const_expr(key.dma_in):  # noqa: SIM102 - compile-time guard
            # Use the actual table row even on a previous-FINAL handoff.
            if li == 0:
                dma_prime(c1, key, c1["args"]["w_in"], c1["dma"])
        par = env["par"]
        # the core hand-off (K1's KDA tasks -> K2's o_proj): the run's scratch
        ch = {"put": mb2.put, "put_words": mb2.put_words}
        for region in ("ct", "cf"):
            ch[region] = sreg(k1s, lay1[region][0], region)
        # the layer before: its FINAL sentinel region and its mailbox
        cp = {
            "S": s,
            "tid": tid,
            "mb": mbp,
            "finals_own": shift(
                preg(
                    peer64(env, rank, z),
                    k2.sent_offset() + k2.sent_layout()["finals"][0],
                    "finals",
                ),
                fx.Int64((128 + pslot) % 2) * k2.sent_half_bytes(),
            ),
            "out_dbg": ent64(env, p0 + _AT["out"] // 8) if key.dbg else None,
            # the layer before's LN flags (``late`` 1)
            "lnrdy": sreg(scratch, lay2["lnrdy"][0], "lnrdy"),
        }

        # ---- K2's context (``layer.build``), built behind K1: a CTA's K2
        # addresses are not held (in SGPRs, or spilled) across its K1 work
        def k2_ctx(mb, lslot, args, tls):
            # every rank's peer buffer base, once a layer
            bases = [peer64(env, p, z) for p in range(TP_)]
            own = peer64(env, rank, z)
            peer = {}
            for region in ("rlog", "lat", "latq4", "latr", "final", "ar"):
                off = play[region][0]
                peer[region] = [
                    shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
                ]
                peer[region + "_own"] = shift(
                    preg(own, off, region), fx.Int64(par) * half
                )
            rt = env["rt"]
            tid2, bid2, lane2, wave2 = fresh() if key.fw else (tid, bid, lane, wave)
            c = {
                "S": s,
                "NS": ns,
                "NB": key.nblocks,
                "tid": tid2,
                "bid": bid2,
                "lane": lane2,
                "wave": wave2,
                "fresh": fresh,
                "rank": rank,
                "delta": True,
                "reset": False,
                "reset_rt": ent32(env, r0 + _AT["bw"] // 8) if key.bw else None,
                "vals_all": kda.vals_all(s, ns, vextra),
                "eps": key.m_eps,
                "out_eps": key.m_out_eps,
                "ln_eps": key.ln_eps,
                "put": mb.put,
                "put_bf": mb.put_bf,
                "put_words": mb.put_words,
                "poll": mb.poll,
                "red": env["red"],
                "redi": env["redi"],
                "peer": peer,
                "ar_peer": peer["ar"],
                "ar_own": peer["ar_own"],
                "xl": env["xl"],
                "vals": env["vals"],
                "delta_lds": env["dl"],
                "latq": env["latq"],
                "latsc": env["latsc"],
                "av": env["av"],
                "interq": env["interq"],
                "intsc": env["intsc"],
                "contrib": env["contrib"],
                "scan": env["scan"],
                "rt": rt,
                "xbuf": scratch + fx.Int64(lay2["xrow"][0]),
                "xflags": NA,
                "tl_on": on,
                "tls": tls,
                "rtl": tl0 + TL_RUN,
                "ln": scratch + fx.Int64(lay2["ln"][0]),
                "shp": scratch + fx.Int64(lay2["shp"][0]),
                "m1b": False,
                "args": args,
                "ntask": (s // L) * NH * NVCH,
                "cflag": key.cflag,
                "nap": key.nap,
                "ohold": key.ohold,
                "omap": key.omap,
                "more_layers": (li + 1 < env["nlayers"]) if key.dma_in else None,
                "next_w_in": lambda: ent64(env, r0 + ROW_WORDS + _AT["w_in"] // 8),
                "loads_first": bool(key.xb and key.gx),
                "ug_ptr": key.ugp,
            }
            c["ug_wave"] = bool(key.opt & k2.OPT_UG_WAVE) and s <= 8
            c["route_bound"] = bool(key.opt & k2.OPT_ROUTE_BOUND) and s <= 8
            c["tag_x"] = bool(key.opt & k2.OPT_TAG_X)
            c["batch"] = bool(key.opt & k2.OPT_BATCH)
            c["pad_lq"] = pad_lq
            c["pad_ip"] = pad_ip
            c["inter_light"] = 1 if lean_of(key) & 16 else 0
            c["lean"] = lean_of(key) & 7
            c["waits"] = bool(waits_of(key) & 1)
            c["down_batch"] = dbt_of(key) or (
                2 if key.opt & k2.OPT_DOWN2 else k2b.DOWN_BATCH
            )
            c["sgu_regs"] = bool(key.opt & k2.OPT_SGU_REGS)
            c["sd_nodrain"] = bool(key.opt & OPT_SD_NODRAIN)
            c["fin_one"] = bool(key.opt & k2.OPT_FIN_ONE) and s <= k2.SENT_ROWS
            c["front_only"] = False
            rlogp = k2.k2_rlogp(kk2)
            c["rlog_parts"] = rlogp
            if rlogp:
                roff = k2.rlogp_offset()
                rhalf = fx.Int64(par) * k2.rlogp_half_bytes()
                c["rlogp"] = [shift(preg(b, roff, "rlogp"), rhalf) for b in bases]
                c["rlogp_own"] = shift(preg(own, roff, "rlogp"), rhalf)
            if key.opt & k2.OPT_TAG_X:
                c["xt"] = sreg(scratch, k2.tag_layout()["xt"][0], "xt")
            # this layer parity's sentinel regions
            lpar = fx.Int64(lslot % 2) * k2.sent_half_bytes()
            sl = k2.sent_layout()
            c["sent_ar"] = bool(key.opt & k2.OPT_SENT)
            c["sent_latr"] = bool(key.opt & k2.OPT_SENT_LATR)
            c["sent_final"] = bool(key.opt & k2.OPT_SENT_FINAL)
            c["mb"] = mb
            for region in ("ars", "latrs", "finals"):
                off = k2.sent_offset() + sl[region][0]
                c[region + "_peer"] = [shift(preg(b, off, region), lpar) for b in bases]
                c[region + "_own"] = shift(preg(own, off, region), lpar)
            for region in (
                "part",
                "wgt",
                "msq",
                "xrdy",
                "sgu",
                "h",
                "rpart",
                "lpart",
                "route",
                "inter",
                "isc",
                "lnrdy",
                "shrdy",
            ):
                c[region] = sreg(scratch, lay2[region][0], region)
            if key.xpad & 2:
                c["xrdy"] = sreg(k1s, lay1["xr2"][0], "xr2")
                c["xpad"] = 8
            if key.xpad & 8:
                c["wgt"] = sreg(k1s, lay1["wg2"][0], "wg2")
                c["wst"] = wgt_stride(key)
            c.update(ch)
            return c

        if const_expr(key.ent):
            if ent32(env, r0 + _AT["skip_k1"] // 8) == 0:
                k1_body(c1, ch, cp, key, li)
        elif const_expr(key.handoff):
            # Keep K1. Its li > 0 path consumes the previous FINAL directly,
            # including row zero when its delta pointer is null.
            pending = ent64(env, r0 + _AT["delta"] // 8) == fx.Int64(0)
            k1_body(c1, ch, cp, key, li + pending.select(fx.Int32(1), fx.Int32(0)))
        else:
            k1_body(c1, ch, cp, key, li)
        k2_body(k2_ctx(mb2, 128 + slot, RowArgs(env, r0, _K2_NAMES), tl0 + TL_K2), key)

    @traced
    def last_reduce(env, n):
        """The run's last layer: the standalone K2's final reduce -> ``out``."""
        tid, bid = env["tid_end"], env["bid"]
        r0 = (n - 1) * ROW_WORDS
        slot = ent32(env, r0 + _AT["slot"] // 8)
        own = peer64(env, env["rank"], env["z_end"])
        mb = Mailbox(
            env["tagbase"] + (128 + slot),
            env["health"],
            env["alarm"],
            region_ids(REGIONS),
        )
        lpar = fx.Int64((128 + slot) % 2) * k2.sent_half_bytes()
        off = k2.sent_offset() + k2.sent_layout()["finals"][0]
        c = {
            "S": s,
            "tid": tid,
            "rank": env["rank"],
            "mb": mb,
            "poll": mb.poll,
            "sent_final": True,
            "fin_one": True,
            "finals_own": shift(preg(own, off, "finals"), lpar),
            "args": RowArgs(env, r0, _K2_NAMES),
            "tl_on": key.timeline,
            "tls": env["tls"] + (n - 1) * TL_POINTS + TL_K2,
        }
        if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
            k2b.stage_reduce(c, bid - k2b.RED0)
        stamp(key.timeline, c["tls"], tid, 7)

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def run(
        table: Int64,
        nlayers: Int32,
        scratch: Int64,
        k1s: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        rd = alloc.allocate(RedLds)
        main = alloc.allocate(MainLds)
        mk2 = main.k2
        rl = mk2.route.peek()
        st = mk2.stage
        el, al, ul, dl = st.early.peek(), st.attn.peek(), st.ug.peek(), st.down.peek()
        a1, g1, kl = main.attn.peek(), main.gemv.peek(), main.kda.peek()
        ep = uniform(ld_i32(epoch, 0))
        tls = lds.tls.ptr
        ltab = None
        if const_expr(key.tab):
            # the table's rows and the peer bases -> LDS, a thread an entry
            ltab = lds.ltab.ptr
            assert ENTRIES <= THREADS
            if tid < ENTRIES:
                wt = fx.Vector(
                    bo.buffer_load(
                        rsrc(table),
                        fx.min(tid, PEER0 - 1) * 2,
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                wp = fx.Vector(
                    bo.buffer_load(
                        rsrc(peers),
                        fx.max(tid - PEER0, 0) * 2,
                        vec_width=2,
                        dtype=T.i32,
                    )
                )
                isp = tid >= PEER0
                fx.ptr_store(isp.select(wp[0], wt[0]), ltab + 2 * tid)
                fx.ptr_store(isp.select(wp[1], wt[1]), ltab + (2 * tid + 1))
            gpu.barrier()
        env = {
            # this wave's first thread: a layer's thread index is ``lane_iota``
            "w64": uniform(tid),
            "bid": bid,
            "table": table,
            "nlayers": nlayers,
            "ltab": ltab,
            "scratch": scratch,
            "k1s": k1s,
            "rank": rank,
            "health": health,
            "alarm": alarm,
            # a launch's tag is tagbase + its slot + 1 (``kda.step_tag``)
            "tagbase": (ep % (1 << 22)) * kda.TAG_SLOTS,
            "par": ep % 2,
            "peers": peers,
            "tls": tls,
            "hand": lds.hand.ptr,
            "red": rd.f.peek().v.ptr,
            "redi": rd.i.peek().v.ptr,
            "xl": el.xl.ptr,
            "av": el.av.ptr,
            "vals": al.vals.ptr,
            "dl": al.dl.ptr,
            "latq": ul.latq.ptr,
            "latsc": ul.latsc.ptr,
            "interq": dl.interq.ptr,
            "intsc": dl.intsc.ptr,
            "contrib": dl.contrib.ptr,
            "scan": rl.scan.ptr,
            "rt": {
                "route": rl.route.ptr,
                "eslot": rl.eslot.ptr,
                "expert": rl.expert.ptr,
                "kof": rl.kof.ptr,
                "first": rl.first.ptr,
                "tfirst": rl.tfirst.ptr,
                "order": rl.order.ptr,
                "tslot": rl.tslot.ptr,
            },
            "k1_vals": a1.vals.ptr,
            "k1_xl": g1.xl.ptr,
            "fa": kl.fa.ptr,
            "qkl": kl.qkl.ptr,
            "decay": kl.decay.ptr,
            "vloc": kl.vloc.ptr,
            "ol": kl.ol.ptr,
            "beta": kl.beta.ptr,
        }
        if const_expr(key.timeline):
            for i in range_constexpr((ntl + THREADS - 1) // THREADS):
                if tid + THREADS * i < ntl:
                    fx.ptr_store(fx.Int64(0), tls + (tid + THREADS * i))
            gpu.barrier()
            if tid == 0:
                fx.ptr_store(memrealtime(), tls + (TL_RUN + 9))
        li = fx.Int32(0)
        while li < nlayers:
            layer_iter(env, li)
            li = li + 1
        # (behind the loop too: the entry's thread index is not kept, and the
        # compiler knows a lane index from a constant for that same value)
        z_end = ent32(env, _AT["zero"] // 8)
        tid_e = (env["w64"] + lane_iota(z_end)) & (THREADS - 1)
        env["tid_end"] = tid_e
        env["z_end"] = z_end
        last_reduce(env, nlayers)
        if const_expr(key.timeline):
            gpu.barrier()
            for i in range_constexpr((ntl + THREADS - 1) // THREADS):
                e = tid_e + THREADS * i
                if e < ntl:
                    fx.generic_store(
                        fx.inttoptr(
                            fx.PointerType.get(
                                fx.Int64.ir_type, fx.AddressSpace.Global, 8
                            ),
                            tl + fx.Int64((bid * ntl + e) * 8),
                        ),
                        fx.ptr_load(tls + e),
                    )

    @flyc.jit
    def launch(
        table: Int64,
        nlayers: Int32,
        scratch: Int64,
        k1s: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        tl: Int64,
        stream: fx.Stream = k2._STREAM,
    ):
        _ = keyed
        run(
            table,
            nlayers,
            scratch,
            k1s,
            peers,
            rank,
            epoch,
            health,
            alarm,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(run, launch)
    _BUILDS[key] = launch
    return launch


# ---------------------------------------------------------------- host
def row_words(
    *,
    prefix,
    delta,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
    w_in,
    w_fb,
    conv_w,
    conv_state,
    a_log,
    dt_bias,
    on_w,
    rstate,
    st_idx,
    num_acc,
    core,
    w_o,
    m_ares_nw,
    m_ares_qk,
    m_in_nw,
    w_gate,
    bias,
    w_ld,
    w_sgu,
    w_sd,
    w13,
    w13s,
    w2,
    w2s,
    ln_w,
    w_up,
    out,
    slot,
    skip_k1=0,
    bw=0,
) -> list[int]:
    """One layer's descriptor row (``ROW_FIELDS`` order): K1's arguments as
    ``kda.kda_pre``'s (``delta`` of the run's first layer only; ``core`` and
    ``out`` of an inner layer only for a ``dbg`` build, else 0 / None), K2's as
    ``layer.k2_launch``'s (``m_*`` its AttnRes weights), ``slot`` the layer's
    mailbox slot (its index); ``skip_k1``: ``ROW_INTS``; ``bw`` 1 for a block-write
    layer (the first row of a ``RunBuild.bw`` build)."""
    p = kda.ptr
    v = {
        "prefix": prefix.data_ptr(),
        "delta": p(delta),
        "blocks": blocks.data_ptr(),
        "ares_nw": ares_nw.data_ptr(),
        "ares_qk": ares_qk.data_ptr(),
        "in_nw": in_nw.data_ptr(),
        "w_in": w_in.data_ptr(),
        "w_fb": w_fb.data_ptr(),
        "conv_w": conv_w.data_ptr(),
        "conv_st": conv_state.data_ptr(),
        "a_log": a_log.data_ptr(),
        "dt_bias": dt_bias.data_ptr(),
        "on_w": on_w.data_ptr(),
        "rstate": rstate.data_ptr(),
        "st_idx": st_idx.data_ptr(),
        "num_acc": num_acc.data_ptr(),
        "core": p(core),
        "w_o": w_o.data_ptr(),
        "m_ares_nw": m_ares_nw.data_ptr(),
        "m_ares_qk": m_ares_qk.data_ptr(),
        "m_in_nw": m_in_nw.data_ptr(),
        "w_gate": w_gate.data_ptr(),
        "bias": bias.data_ptr(),
        "w_ld": w_ld.data_ptr(),
        "w_sgu": w_sgu.data_ptr(),
        "w_sd": w_sd.data_ptr(),
        "w13": w13.data_ptr(),
        "w13s": w13s.data_ptr(),
        "w2": w2.data_ptr(),
        "w2s": w2s.data_ptr(),
        "ln_w": ln_w.data_ptr(),
        "w_up": w_up.data_ptr(),
        "out": p(out),
        "blk_sm": blocks.stride(0),
        "blk_sr": blocks.stride(1),
        "cs_seq": conv_state.stride(0),
        "cs_dim": conv_state.stride(1),
        "cs_tok": conv_state.stride(2),
        "rs_seq": rstate.stride(0),
        "st_stride": st_idx.stride(0),
        "slot": slot,
        "zero": 0,
        "skip_k1": skip_k1,
        "bw": bw,
    }
    words = [v[name] for name in ROW_FIELDS]
    return words + [0] * (ROW_WORDS - len(words))


def fill_table(table: torch.Tensor, rows: list[list[int]]) -> None:
    """``rows`` (``row_words``) -> the device table [MAX_LAYERS, ROW_WORDS]
    int64 (a row past the run's stays as it is)."""
    assert table.dtype == torch.int64 and table.shape == (MAX_LAYERS, ROW_WORDS)
    assert len(rows) <= MAX_LAYERS
    assert not any(r[_AT["skip_k1"] // 8] for r in rows[1:]), "skip_k1: the first row"
    host = torch.tensor(rows, dtype=torch.int64)
    table[: len(rows)].copy_(host)


def run_launch(
    key: RunBuild,
    *,
    table,
    nlayers: int,
    scratch,
    k1s,
    peers,
    rank,
    epoch,
    health,
    alarm,
    tl=None,
):
    """Host launcher: ``table`` the device descriptor table (``fill_table``),
    ``nlayers`` (1 .. MAX_LAYERS) its rows to run; ``scratch`` the runner's (K2's
    regions), ``k1s`` the run's own (``k1s_bytes``); the rest as
    ``layer.k2_launch``'s. ``tl``: a timeline build's
    [BLOCKS, MAX_LAYERS * TL_POINTS] int64 record."""
    assert 1 <= nlayers <= MAX_LAYERS
    assert k2.SENT_READY and k2.TAG_READY, "the runner's peer / tag regions"
    assert k1s.numel() * k1s.element_size() >= k1s_bytes(key)
    f = build(key)
    _run_compiled(
        f,
        table.data_ptr(),
        nlayers,
        scratch.data_ptr(),
        k1s.data_ptr(),
        peers.data_ptr(),
        rank,
        epoch.data_ptr(),
        health.data_ptr(),
        alarm,
        0 if tl is None else tl.data_ptr(),
        torch.cuda.current_stream(),
    )
