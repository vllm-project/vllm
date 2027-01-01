# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K2 ``layer_post``: one Kimi-K3 layer from the attention's core output (the
o_proj input) to the layer's MoE output, in one launch -- K2a's o_proj, its
all-reduce and the MLP AttnRes seam, then K2b's latent MoE (``moe``).

As ATOM's ``layer_post``, the two halves share the launch so that the MoE's
static weights stream while the AttnRes chain (partials -> reduce -> slice ->
gate -> mix) is still settling: the CTAs that will run the router, latent and
shared gate/up GEMVs issue their weights before they first wait.

    CTAs 0 .. 55     K2a's reduce + AttnRes (slice, gate, mix -> x rows + XRDY);
                     then route (0 .. S-1) and the shared SiTU (8 .. 8+S-1)
    CTAs 56 .. 159   o_proj (448 x 16 rows) -> partials to every rank; then
                     the shared gate/up (96 tasks, weights right after o_proj)
    CTAs 160 .. 243  router parts (28) and latent parts (56): weights first
    every CTA        ug; down (0 .. 223) or the shared down (224 .. 255);
                     lnorm (56 .. 83), up (0 .. 55), reduce (200 .. 255)

An MLA layer's K2 runs its M1b (``mla_back``) first, in the same launch: every
CTA pushes, CTAs 0 .. 55 combine and write ``core`` (a flag a head and 4
tokens), and the o_proj CTAs, their weights in flight, poll the flags of a core
tile before they load it. That removes the M1b -> K2 launch boundary.
Kimi-K3.1's DSA layers (``dsa``) take the same combine over ``dsa_attn``'s
slices, W_UV the checkpoint's bf16 (``uv_bf16``).
"""

from dataclasses import dataclass, replace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64

from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import back as k2a
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import dsa_attn as dsa
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla_attn as m1c
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla_back as m1b
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    _SOURCES,
    COLS,
    HIDDEN,
    NA,
    stage_gates,
    stage_mix,
    stage_slice,
    step_tag,
    tok_geom,
    tok_on,
    tok_stages,
    tok_vals_words,
    tok_xflags,
    vals_all,
    vals_words,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import (
    region_ids,
    stamp,
    stamp_begin,
    stamp_flush,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    ld_i32,
    lds_bytes,
    load_ptr64,
    traced,
    uniform,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    WAVES,
    KernelAbi,
    key_tuple,
    pair_layout,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import peer_bases
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    preg,
    publish,
    shift,
    sreg,
    stall,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv as gemv
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import moe as k2b
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

O0 = NA  # o_proj task index origin: gi = (bid - O0) mod BLOCKS
OTASKS = k2a.OTASKS  # 448
# o_proj tasks on every CTA, gi = (bid - NA) mod BLOCKS: the second round on
# CTAs 56 .. 247, the AttnRes CTAs (gi 200 ..) one task
O_N = BLOCKS
O_ROUNDS = (OTASKS + O_N - 1) // O_N  # 2
E0 = 160  # router / latent CTAs (their weights in flight under their o_proj)
H0 = 8  # the shared SiTU's CTAs (after their AttnRes work)
SD0 = k2b.DOWN_TASKS  # 224: the shared down's CTAs
# timeline points: 0 start, 1 o_proj done / AR reduced, 2 early done / slice,
# 3 ug, 4 down/sdown, 5 lnorm, 6 up, 7 reduce, 8 gate, 9 mix (x published),
# 10 route, 11 route table, 12 latent quant, 13 the shared SiTU's h done
TL_POINTS = 30  # + 14 the fused M1b's push, 15 INTER loaded, 16 down done,
# 17 the fused M1b's combine, 18 an AttnRes CTA's own o_proj task done (its
# all-reduce poll next), 19 the router parts summed, 20 the DSA stage's item,
# 21 lnorm polled, 22 LN row published, 23 up polled, 24 ROUTE polled,
# 25 the final reduce's words polled, 26 the router parts polled (wave 0),
# 27 the route's top-16 bound found, 28 its candidates ranked, 29 ROUTE put
TL_OFF_POINTS = 18  # the LDS record of a build without the timeline

assert E0 + k2b.R_TASKS + k2b.L_TASKS <= BLOCKS and k2b.G_TASKS <= E0 - O0

REGIONS: tuple[str, ...] = (
    "part",
    "wgt",
    "msq",
    "xrdy",
    "ar",
    "crdy",
    "cmb",
    "ardy",
) + k2b.REGIONS
# the all-reduce sentinel regions, RLOGP and the tagged rows (``K2Build.opt``),
# past every region above
REGIONS = REGIONS + ("ars", "latrs", "finals", "xt", "rlogp")

# K2 options (``K2Build.opt``), all bit-exact vs opt=0; K2_OPT is the default.
#   1 / 16 / 32  o_proj / latent / final all-reduce via sentinel regions
#                (plain bf16 pair words, reader re-arms; ``sync.put_sent``)
#   2    MLP AttnRes slice loads issued before the all-reduce poll
#   8    x rows also as tagged pairs to the router / latent GEMVs (no XRDY)
#   64   shared-down tasks that up waits on run first
#   256  router K parts push fp32 partials to every rank's RLOGP
#   512  batched polls (route, down, up)
#   1024 (<= 16 rows) LDS rows of the quantized latent / INTER padded off the
#        bank stride (ug / down operand reads without conflicts)
#   2048 two experts' w2 a wave in flight in down (not 5)
#   4096 the shared SiTU on CTAs 20 .. (past the 16 route CTAs), not 8 ..
#   8192 the shared SiTU after the CTA's ug tasks, not before its route table:
#        past 8 rows SGU lands after the route (two 8-row x tiles)
#   16384 (9 .. 16 rows) the shared gate/up's x rows straight into its MFMA
#        operands (a wave reads only its K chunks): one pass, not two 8-row
#        LDS tiles
#   65536 the final all-reduce one-shot through 16 rows (not two-shot past 8)
#   67108864 (<= 16 rows, no fused M1b) token-major AttnRes (``kda.tok_stages``
#        mode AR_TOK_MODE): a token's row on the attn CTAs of one XCD, each
#        gating its token itself (no WGT hand-off). A probe: not faster on
#        K2's seam, not in K2_OPT / K2_OPT_NEW
OPT_SENT = 1
OPT_PRELOAD = 2
OPT_TAG_X = 8
OPT_SENT_LATR = 16
OPT_SENT_FINAL = 32
OPT_SENTS = OPT_SENT | OPT_SENT_LATR | OPT_SENT_FINAL
OPT_SDOWN_FIRST = 64
OPT_RLOG_PARTS = 256
OPT_BATCH = 512
OPT_LDS_PAD = 1024
OPT_DOWN2 = 2048
OPT_H20 = 4096
OPT_H_LATE = 8192
OPT_SGU_REGS = 16384
OPT_FIN_ONE = 65536
# 131072 .. 33554432 (bits 17 .. 25): megakernel/m2a.md's (another branch);
# of them here:
# 524288 a shared-down task the up stage does not wait on is not drained
#        before its barrier (its words are sentinel words of FINAL: the
#        payload is the flag); sentinel builds with OPT_SENT_FINAL only
OPT_SD_NODRAIN = 524288
OPT_AR_TOK = 67108864
# 134217728 K2's load steps (bit-exact: the same words into the same registers
#        and LDS words): the long wait for INTER on one pair a thread of one
#        wave before the full poll; INTER and its scale codes polled two pairs
#        a load; the down task's scale codes of steps 0 and 1 from one load
#        (bytes of one dword); no look-ahead batch / task issued after a wave's
#        last down batch / a CTA's last ug task
OPT_LEAN = 134217728
# the light poll's waves; 1 scale dword, 2 pairs, 4 down, 8 ug; tiles a down
# batch under the bit (0: as OPT_DOWN2 says)
LEAN_ON = (0, 15, 3)
# 268435456 (megakernel/rootcause.md P6) statement order only, the same loads,
#        stores and arithmetic: four loads issued ahead of the poll or barrier
#        they sat behind (stage_mix in_nw, the route bias, up's SHP word, the
#        DSA stage's prologue)
OPT_WAITS = 268435456
AR_TOK_MODE = 4
K2_OPT = (
    OPT_SENTS
    | OPT_PRELOAD
    | OPT_TAG_X
    | OPT_SDOWN_FIRST
    | OPT_RLOG_PARTS
    | OPT_BATCH
    | OPT_LDS_PAD
    | OPT_DOWN2
    | OPT_H20
    | OPT_H_LATE
    | OPT_SGU_REGS
    | OPT_FIN_ONE
)
# the bits ``VLLM_KIMI_SD_K2_OPT_BITS`` selects among (``runtime.layers.k2_opt``)
K2_OPT_NEW = OPT_LDS_PAD | OPT_DOWN2 | OPT_H20 | OPT_H_LATE | OPT_SGU_REGS | OPT_FIN_ONE
# bits the switch may add that are not in K2_OPT (off at -1)
OPT_DOWN_STREAM = 4
OPT_UG_WAVE = 131072
OPT_ROUTE_BOUND = 262144
# S=8 only. Pack activation scales in the padded INTER row and select
# the E8M0 bytes of both operands directly in the three down MFMAs.
OPT_DOWN_PACK = 1048576
# Eight rows only. Each lane reduces four adjacent bf16 pairs of LATR.
OPT_LATR4 = 2097152
K2_OPT_MORE = OPT_SD_NODRAIN | OPT_LEAN | OPT_WAITS
# Not part of the default option word; enabled explicitly for q <= 8.
K2_OPT_EXPERIMENTAL = (
    OPT_DOWN_STREAM | OPT_UG_WAVE | OPT_ROUTE_BOUND | OPT_DOWN_PACK | OPT_LATR4
)
SENT_ROWS = 16  # the served widths (runtime.MAX_ROWS)


def latr4_enabled(s: int, opt: int) -> bool:
    """The vector reader requires the compact LATR sentinel region."""
    need = OPT_LATR4 | OPT_SENT_LATR
    return s == 8 and opt & need == need


def pack_down_enabled(s: int, opt: int) -> bool:
    """The ISC producer and consumer must agree on the packed layout."""
    need = OPT_DOWN_PACK | OPT_DOWN_STREAM | OPT_UG_WAVE | OPT_LDS_PAD
    return s == 8 and opt & need == need


_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class K2Build:
    tokens: int
    nblocks: int  # the MLP AttnRes block sources
    eps: float = 1e-5  # mlp_res_norm
    out_eps: float = 1e-5  # post_attention_layernorm
    ln_eps: float = 1e-5  # the latent RMSNorm
    reduce: bool = True  # the final reduce here (else the next layer's K1)
    reset: bool = False  # a block-write layer: the prefix restarts at the o_proj output
    # the fault hook (sync.stall): rank fault_rank stalls fault_ticks once, in
    # slot fault_layer's launch of the step at epoch fault_epoch
    fault_rank: int = -1
    fault_epoch: int = 0
    fault_layer: int = 0
    fault_ticks: int = 0
    timeline: bool = False
    # an MLA layer's M1b in this launch (``mla_back``) when m1b_qlen > 0: its
    # tokens a request, its ranks and its CMB's peer byte offset. CTAs 0 .. 55
    # combine (and push, at ranks 8) before their AttnRes work; the o_proj
    # CTAs poll a flag a (head, 4 tokens) before they load the core tile.
    m1b_qlen: int = 0
    m1b_ranks: int = 1
    m1b_off: int = 0
    m1b_splits: int = 0  # DCP1: M1c's KV splits (``MlaPostBuild.splits``)
    # DCP1: M1c (``mla_attn.cta``) in this launch too, first, on its CTAs: the
    # partials stored device-scope, a flag a CTA (``ardy``) the combine polls
    m1c: bool = False
    m1c_wide: bool = False  # M1c's ``wide`` (its KV pool over 4 GiB, ``k2_launch``)
    # Kimi-K3.1's DSA layers (``dsa_attn``'s dsa_p slices a token, M1b's
    # splits): 1 its partials from a launch before this one (stream-ordered,
    # no poll), 2 ``dsa_attn.cta`` in this launch, first, on CTAs
    # 256 - S dsa_p .. 255, a flag a (token, slice) (``ardy``) the combine
    # polls. ``dsa_fold`` (2 only): the top-k index conversion in-kernel;
    # ``dsa_tile`` its tokens a tile.
    dsa: int = 0
    dsa_p: int = 0
    # DCP8 (`m1b_ranks` 8): the stage attends all 96 gathered heads, 8 groups
    # of 12 a token, one split each over the rank's CSR of kept rows; M1b's
    # push waits for a (token, group)'s item before it sends its heads
    dsa_groups: int = 1
    dsa_fold: bool = False
    # rows a request of the DSA stage's block-table fold (``DsaAttnBuild.qlen``)
    dsa_qlen: int = 0
    # the DSA stage's index loads (``DsaAttnBuild.ibatch``; ``dsa`` 2)
    dsa_ib: int = 0
    dsa_pull: bool = False
    dsa_tile: int = 128
    uv_bf16: bool = False  # M1b's W_UV bf16 (``MlaPostBuild.uv``)
    part_fp32: bool = False  # the splits' o f32 (``MlaPostBuild.part_fp32``)
    # the routed experts in this launch; off: the launch ends with the MoE
    # front (router top-16, latent down, shared experts) and writes the top-16,
    # the latent rows and this rank's shared partial (``out``) for vLLM's
    # routed experts and latent tail (``moe.export_front``)
    experts: bool = True
    # the OPT_* bits
    opt: int = K2_OPT


def k2_sent(key: K2Build) -> bool:
    """(OPT_SENTS) Whether build ``key``'s all-reduces go through the sentinel
    regions. The one predicate the push and the reduce of every one of them
    use: a push the reduce does not take would leave words neither polled nor
    re-armed, and the next launch's reader would hang."""
    return bool(key.opt & OPT_SENTS) and key.tokens <= SENT_ROWS


def sent_layout() -> dict:
    """(OPT_SENTS) One layer parity's sentinel regions, name -> (byte
    offset, bytes): a word a (rank, bf16 pair, row), SENT_ROWS rows."""
    n = {
        "ars": TP_ * SENT_ROWS * HIDDEN // 2 * 4,
        "latrs": TP_ * SENT_ROWS * k2b.LAT // 2 * 4,
        "finals": TP_ * SENT_ROWS * HIDDEN // 2 * 4,
    }
    out, off = {}, 0
    for name, b in n.items():
        out[name] = (off, b)
        off += -(-b // 256) * 256
    return out


def sent_half_bytes() -> int:
    return max(o + n for o, n in sent_layout().values())


def sent_offset() -> int:
    """(OPT_SENTS) Byte offset (from the kernels' peer base) of the sentinel
    regions: past K2's regions and M1's at their largest (DCP8), so no other
    region moves. Two layer parities."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import mla

    end = (
        peer_bytes(k2b.MAX_S)
        + mla.peer_bytes(k2b.MAX_S, TP_)
        + m1b.peer_bytes(k2b.MAX_S, TP_)
    )
    return -(-end // 4096) * 4096


def sent_bytes() -> int:
    return 2 * sent_half_bytes()


def rlogp_half_bytes() -> int:
    """(OPT_RLOG_PARTS) One epoch parity's RLOGP, tagged pairs
    `[src rank][part][token][router row]`, SENT_ROWS rows."""
    return TP_ * k2b.R_PARTS * SENT_ROWS * (k2b.E // TP_) * 8


def rlogp_offset() -> int:
    return -(-(sent_offset() + sent_bytes()) // 4096) * 4096


def extra_peer_end() -> int:
    """The end (from the kernels' peer base) of every region the OPT_* bits
    add to the peer buffer."""
    return rlogp_offset() + 2 * rlogp_half_bytes()


def k2_rlogp(key: K2Build) -> bool:
    if not (key.opt & OPT_RLOG_PARTS) or key.tokens > SENT_ROWS:
        return False
    vextra = key.tokens * COLS * 4
    return vals_words(key.tokens, key.nblocks + 1, vextra) >= k2b.R_PARTS * k2b.E


def tag_layout() -> dict:
    """(OPT_TAG_X) The tagged rows' scratch region (name -> (byte offset,
    bytes)), past every launch's layout at its largest (K1's, M1a's, D1a's,
    K2's: as ``MonoRunner`` sizes the scratch), so no other launch's plain
    word sits where these keep tags."""
    from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import (
        dsa_pre,
        kda,
        mla,
    )

    S = k2b.MAX_S
    end = max(
        kda.scratch_bytes(
            kda.KdaPreBuild(tokens=S, qlen=S, nblocks=8, delta=True, state_len=3 + S)
        ),
        scratch_bytes(K2Build(tokens=S, nblocks=8)),
        mla.scratch_bytes(mla.MlaPreBuild(tokens=S, nblocks=8, delta=True)),
        dsa_pre.scratch_bytes(dsa_pre.max_build()),
    )
    # + 1 MiB: a fused K2's M1b flags (``crdy``) can outgrow the unfused key's
    off = -(-(end + (1 << 20)) // 4096) * 4096
    return {"xt": (off, S * HIDDEN // 2 * 8)}


K1_FLAG_GAP = 16384


def k1_xrdy_at() -> int:
    """``KdaPreBuild.xrdy_at``: K1's XRDY flags a 64 B line each, in the gap
    under the tagged rows (past every launch's layout)."""
    return tag_layout()["xt"][0] - K1_FLAG_GAP


def tag_end() -> int:
    return max(o + n for o, n in tag_layout().values())


# set by the runner once it has allocated (and filled) the regions: a launch
# whose build uses them without them asserts, as out-of-bounds peer stores would
# corrupt another rank's memory
SENT_READY = False
TAG_READY = False


ABI = KernelAbi(
    (
        "core",
        "o",
        "o_sb",
        "o_sh",
        "lse",
        "lse_sb",
        "lse_sh",
        "seq_lens",
        "qsl",
        "w_v",
        "wv_sh",
        "wv_sn",
        "w_vs",
        "vs_sh",
        "vs_sn",
        "vs_sk",
        "gate",
        "m1c_q",
        "m1c_kv",
        "m1c_pages",
        "m1c_indptr",
        "m1c_scale",
        "m1c_vscale",
        "dsa_bt",
        "dsa_bt_st",
        "dsa_bsr",
        "dsa_bsm",
        "w_o",
        "prefix",
        "blocks",
        "blk_sm",
        "blk_sr",
        "ares_nw",
        "ares_qk",
        "in_nw",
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
        "scratch",
        "peers",
        "rank",
        "epoch",
        "layer",
        "health",
        "alarm",
        "tl",
    )
)


def peer_layout(s):
    """K2a's AR region, then K2b's: one parity's (name -> (byte offset, bytes))."""
    pairs = {"ar": k2a.ar_half_pairs(s), **k2b.peer_pairs(s)}
    return pair_layout(pairs.items())


def peer_bytes(s):
    lay = peer_layout(s)
    return 2 * max(o + n for o, n in lay.values())


def scratch_layout(key: K2Build) -> dict:
    s = key.tokens
    a = k2a.scratch_layout(s, key.nblocks)
    end = max(o + n for o, n in a.values())
    b = k2b.scratch_layout(s)
    lay = dict(a)
    for name, (o, n) in b.items():
        lay[name] = ((end + 15) // 16 * 16 + o, n)
    end = max(o + n for o, n in lay.values())
    lay["xrow"] = ((end + 15) // 16 * 16, s * HIDDEN * 2)
    end = max(o + n for o, n in lay.values())
    # the fused M1b's flags, a combine task each
    lay["crdy"] = ((end + 15) // 16 * 16, m1b.tasks(s, m1b_ctok(key)) * 8)
    # the fused M1c's flags, a CTA each
    lay["ardy"] = ((lay["crdy"][0] + lay["crdy"][1] + 15) // 16 * 16, BLOCKS * 8)
    return lay


def m1b_post(key: K2Build) -> m1b.MlaPostBuild:
    """The fused M1b's build: its splits' producer and W_UV."""
    return m1b.MlaPostBuild(
        tokens=key.tokens,
        qlen=max(key.m1b_qlen, 1),
        ranks=key.m1b_ranks,
        splits=key.m1b_splits,
        src="dsa" if key.dsa == 2 else "stream" if key.dsa == 1 else "m1c",
        uv="bf16" if key.uv_bf16 else "fp4",
        part_fp32=key.part_fp32,
    )


def dsa_build(key: K2Build) -> dsa.DsaAttnBuild:
    """The DSA attention stage's build (``dsa`` 2)."""
    return dsa.DsaAttnBuild(
        tokens=key.tokens,
        splits=key.dsa_p,
        chunk=dsa.TOPK // max(key.dsa_p, 1),
        fold=key.dsa_fold,
        standalone=False,
        part_fp32=key.part_fp32,
        qlen=key.dsa_qlen,
        groups=key.dsa_groups,
        # (OPT_WAITS) + the stage's first loads issued before their first use
        ibatch=key.dsa_ib | (4 if key.opt & OPT_WAITS else 0),
        pull=key.dsa_pull,
    )


def dsa_stage(c: dict, dk, item, tid, lds, args) -> None:
    """The DSA attention's item ``item`` (``dsa.cta``), then its ``ardy``
    flag (the publish's barrier: every wave done with the LDS)."""
    dsa.cta({"tid": tid, "lds": lds, "args": args}, dk, item)
    publish(c["put"], c["ardy"], item, 1, tid == 0)


def m1b_ctok(key: K2Build) -> int:
    """The fused M1b's tokens a combine task (over its NA CTAs)."""
    if not key.m1b_qlen:
        return m1b.TT
    return m1b.ctok(key.tokens, key.m1b_qlen, key.m1b_splits, NA)


def scratch_bytes(key: K2Build) -> int:
    return max(o + n for o, n in scratch_layout(key).values())


def xl_words(s):
    """The int32 words of the bf16 row tile LDS ``xl`` the GEMV stages share:
    the core tile (o_proj), the early stages' x tiles, every h row (the shared
    down) and the LN tile (up)."""
    tiled = [k2a.OK, HIDDEN // k2b.R_PARTS, HIDDEN // k2b.L_PARTS, HIDDEN, k2b.LAT]
    rows = [(k, min(s, gemv.tile_rows(k))) for k in tiled] + [(k2b.SI, s)]
    return max(n * (k + gemv.LDS_PAD) // 2 for k, n in rows)


@traced
def stage_oproj(c, gi):
    """o_proj tasks gi, gi + 256 (< 448): every task's weights in
    flight at once (one memory latency, not two), then the MFMAs a core tile
    of 16 rows at a time."""
    ops = [
        k2a.o_loads(
            c,
            fx.min(gi + O_N * j, OTASKS - 1),
            (gi + O_N * j < OTASKS) if (j + 1) * O_N > OTASKS else None,
        )
        for j in range(O_ROUNDS)
    ]
    for t0, n in gemv.token_tiles(c["S"]):
        cm = 0
        if const_expr(c["m1b"]):
            # the fused M1b's tasks of these rows (a head, ``TC`` tokens), a
            # thread a flag
            tc = c["TC"]
            f0 = t0 // tc * m1b.NH
            nf = ((t0 + n + tc - 1) // tc) * m1b.NH - f0
            tid = c["tid"]
            if tid < nf:
                c["poll"]([(c["crdy"], f0 + tid, 1)])
            gpu.barrier()
            cm = CM_DEV
        k2a.load_core(c, t0, n, cm)
        for j in range_constexpr(O_ROUNDS):
            t = gi + O_N * j
            if t < OTASKS:
                k2a.stage_o(c, t, ops[j], t0, n)


_BUILDS: dict = {}


def build(key: K2Build):
    if key in _BUILDS:
        return _BUILDS[key]
    s, ns = key.tokens, key.nblocks + 1
    assert 1 <= s <= k2b.MAX_S
    fused = key.m1b_qlen > 0
    assert not fused or (s % key.m1b_qlen == 0 and key.m1b_ranks in (1, TP_))
    assert not key.m1c or (fused and key.m1b_ranks == 1 and key.m1b_splits)
    assert key.m1c or not key.m1c_wide
    assert not (key.m1c and key.dsa) and key.dsa in (0, 1, 2)
    if key.m1c:
        m1c.check(s, key.m1b_qlen)
        assert key.m1b_splits == m1c.splits(key.m1b_qlen)
    if key.dsa and key.m1b_ranks == 1:
        assert fused and key.dsa_groups == 1
        assert key.m1b_splits == key.dsa_p and key.dsa_tile == dsa.TILE
        # the DSA partials are a token's own splits ([P, S, H]): M1b combines
        # them as one request of every row (m1b_qlen == s)
        assert s == key.m1b_qlen and s * key.dsa_p <= BLOCKS
        assert key.dsa == 2 or not (key.dsa_fold or key.dsa_qlen)
    if key.dsa and key.m1b_ranks > 1:
        # DCP8, in this launch: one split a (token, group), its partial M1b's
        # pushed row
        assert key.dsa == 2 and fused and key.dsa_groups == key.m1b_ranks
        assert key.dsa_p == 1 and not key.m1b_splits and not key.dsa_fold
        assert key.dsa_tile == dsa.TILE and not key.part_fp32
    if key.dsa == 2:
        dsa.check(dsa_build(key))
    assert key.dsa or not (key.dsa_p or key.dsa_fold or key.dsa_qlen or key.part_fp32)
    assert key.dsa == 2 or not (key.dsa_ib or key.dsa_pull)
    assert not key.dsa_pull or key.m1b_ranks == 1
    assert key.dsa or key.dsa_groups == 1
    # the front only past the sentinel rows: no sentinel / RLOGP words to re-arm
    assert key.experts or (key.reduce and not (k2_sent(key) or k2_rlogp(key)))
    # the AttnRes stages' delta tile beside their slices
    vextra = s * COLS * 4
    ar_tok = 0
    if (key.opt & OPT_AR_TOK) and not fused and tok_on(s, AR_TOK_MODE):
        ar_tok = AR_TOK_MODE
    tslots, tmm, tm0, tper = tok_geom(s, ar_tok or AR_TOK_MODE)
    lay = scratch_layout(key)
    play = peer_layout(s)
    half = peer_bytes(s) // 2

    # the route table: a slot's kof row (``few_rows``), else its pick tiles
    few = k2b.few_rows(s)
    h0 = 20 if key.opt & OPT_H20 else H0
    # the front-only build's sdown (``run_sdown_plain``) reads H before any ug
    h_late = bool(key.opt & OPT_H_LATE) and key.experts
    pad_lq = few and bool(key.opt & OPT_LDS_PAD)
    pad_ip = k2b.inter_lds(s) and bool(key.opt & OPT_LDS_PAD)
    lean = LEAN_ON[1] if key.opt & OPT_LEAN else 0
    nkof = k2b.max_u(s) * s if few else 1
    nslot = 1 if few else k2b.max_u(s) + 1
    npick = 1 if few else s * k2b.TOPK
    ntile = 1 if few else k2b.max_tiles(s)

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

    # red, and as words the route table's token bitmaps (``load_route``)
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

    @fx.struct
    class EarlyLds:
        xl: fx.Array[fx.Int32, xl_words(s), 16]
        av: fx.Array[fx.Float32, THREADS, 16]

    @fx.struct
    class AttnLds:
        vals: fx.Array[
            fx.Float32,
            max(vals_words(s, ns, vextra), tok_vals_words(s, ns, ar_tok)),
            16,
        ]
        dl: fx.Array[fx.Float32, max(s, tper if ar_tok else 0) * COLS, 16]

    @fx.struct
    class UgLds:
        latq: fx.Array[fx.Int32, s * (k2b.LAT // 8 + 4 * pad_lq), 16]
        latsc: fx.Array[fx.Int32, k2b.latsc_words(s) + s * pad_lq, 16]

    # every pick's INTER in LDS, or (polled at use) none
    nq = s * k2b.TOPK if k2b.inter_lds(s) else 1

    @fx.struct
    class DownLds:
        interq: fx.Array[fx.Int32, nq * (48 + 4 * pad_ip), 16]
        intsc: fx.Array[fx.Int32, nq * k2b.UG_GROUPS, 16]
        contrib: fx.Array[fx.Float32, s * k2b.TOPK * k2b.ROWS, 16]

    @fx.struct
    class M1bLds:
        lat: fx.Array[fx.Int32, m1b.TT * m1b.LROW if fused else 1, 16]
        cw: fx.Array[
            fx.Float32, m1b.TT * (m1b.WMAX + m1b.KVL) if key.m1b_splits else 1, 16
        ]

    @fx.struct
    class NoLds:
        v: fx.Array[fx.Int32, 1, 16]

    M1cLds = m1c.smem(key.m1b_qlen) if key.m1c else NoLds

    @fx.struct
    class DsaLds:
        raw: fx.Array[fx.Uint8, dsa.lds_bytes(dsa_build(key)), 16]

    DsaAttnLds = DsaLds if key.dsa == 2 else NoLds

    @fx.union
    class StageLds:
        early: EarlyLds
        attn: AttnLds
        ug: UgLds
        down: DownLds
        m1b: M1bLds

    # the stages' LDS: M1c (or the DSA attention) runs first in a CTA and is
    # done (a barrier) before any of it is touched, so its LDS shares it all
    @fx.struct
    class K2Lds:
        red: RedLds
        route: RouteLds
        stage: StageLds

    @fx.union
    class MainLds:
        k2: K2Lds
        m1c: M1cLds  # type: ignore[valid-type]
        dsa: DsaAttnLds  # type: ignore[valid-type]

    @fx.struct
    class Smem:
        tls: fx.Array[fx.Int64, TL_POINTS if key.timeline else TL_OFF_POINTS, 16]

    # LLVM's own over-the-limit error doesn't stop a build (COMPILE_ONLY)
    assert lds_bytes(Smem) + lds_bytes(MainLds) <= LDS_BYTES, lds_bytes(
        Smem
    ) + lds_bytes(MainLds)

    keyed = key_tuple(key, _SOURCES)
    name = (
        f"k3_mono_k2_s{s}_nb{key.nblocks}_x{int(key.reset)}_r{int(key.reduce)}"
        f"_t{int(key.timeline)}"
    )
    if fused:
        name += f"_m{key.m1b_qlen}_{key.m1b_ranks}"
        name += f"_sp{key.m1b_splits}" if key.m1b_splits else ""
        name += "_c" if key.m1c else ""
        name += "w" if key.m1c_wide else ""
        name += f"_d{key.dsa}" if key.dsa else ""
        name += "f" if key.dsa_fold else ""
        name += f"q{key.dsa_qlen}" if key.dsa_qlen else ""
        name += f"i{key.dsa_ib}" if key.dsa_ib else ""
        name += "_pull" if key.dsa_pull else ""
        name += f"g{key.dsa_groups}" if key.dsa_groups > 1 else ""
        name += m1b.suffix(m1b_post(key))
    if not key.experts:
        name += "_fo"
    if key.opt:
        name += f"_o{key.opt}"
    if key.fault_rank >= 0:
        name += (
            f"_f{key.fault_rank}_{key.fault_epoch}_{key.fault_layer}_{key.fault_ticks}"
        )

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def k2(
        core: Int64,
        o: Int64,
        o_sb: Int32,
        o_sh: Int32,
        lse: Int64,
        lse_sb: Int32,
        lse_sh: Int32,
        seq_lens: Int64,
        qsl: Int64,
        w_v: Int64,
        wv_sh: Int32,
        wv_sn: Int32,
        w_vs: Int64,
        vs_sh: Int32,
        vs_sn: Int32,
        vs_sk: Int32,
        gate: Int64,
        m1c_q: Int64,
        m1c_kv: Int64,
        m1c_pages: Int64,
        m1c_indptr: Int64,
        m1c_scale: Int32,
        m1c_vscale: Int32,
        dsa_bt: Int64,
        dsa_bt_st: Int32,
        dsa_bsr: Int32,
        dsa_bsm: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gate: Int64,
        bias: Int64,
        w_ld: Int64,
        w_sgu: Int64,
        w_sd: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        ln_w: Int64,
        w_up: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        health: Int64,
        alarm: Int64,
        tl: Int64,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        main = alloc.allocate(MainLds)
        rd = main.k2.red
        rl = main.k2.route.peek()
        st = main.k2.stage
        el, al, ul, dl = st.early.peek(), st.attn.peek(), st.ug.peek(), st.down.peek()
        if const_expr(key.fault_rank >= 0):
            stall(
                key.fault_rank,
                key.fault_epoch,
                key.fault_layer,
                key.fault_ticks,
                rank,
                epoch,
                layer,
                # a DSA item's CTA (the last), its ``ardy`` flag late
                BLOCKS - 1 if key.dsa == 2 else 0,
            )
        mb = Mailbox(step_tag(epoch, layer) - 1, health, alarm, region_ids(REGIONS))
        par = uniform(ld_i32(epoch, 0)) % 2
        bases = peer_bases(peers, TP_)
        own = load_ptr64(peers, rank)
        peer = {}
        for region in ("rlog", "lat", "latq4", "latr", "final", "ar"):
            off = play[region][0]
            peer[region] = [
                shift(preg(b, off, region), fx.Int64(par) * half) for b in bases
            ]
            peer[region + "_own"] = shift(preg(own, off, region), fx.Int64(par) * half)
        c = {
            "S": s,
            "NS": ns,
            "NB": key.nblocks,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "rank": rank,
            "delta": True,
            "reset": key.reset,
            "vals_all": vals_all(s, ns, vextra),
            "eps": key.eps,
            "out_eps": key.out_eps,
            "ln_eps": key.ln_eps,
            "put": mb.put,
            "put_bf": mb.put_bf,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "red": rd.f.peek().v.ptr,
            "redi": rd.i.peek().v.ptr,
            "peer": peer,
            "ar_peer": peer["ar"],
            "ar_own": peer["ar_own"],
            "xl": el.xl.ptr,
            "vals": al.vals.ptr,
            "delta_lds": al.dl.ptr,
            "latq": ul.latq.ptr,
            "latsc": ul.latsc.ptr,
            "av": el.av.ptr,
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
            "xbuf": scratch + fx.Int64(lay["xrow"][0]),
            "xflags": tok_xflags(s, ar_tok),
            "ar_tok": ar_tok,
            "ar_pre": bool(key.opt & OPT_PRELOAD),
            "tk_own": False,  # the delta is in the slicing CTAs' LDS only
            "on": key.timeline,
            "tok_pts": (2, 8, 9),
            "tl_on": key.timeline,
            "tls": lds.tls.ptr,
            "ln": scratch + fx.Int64(lay["ln"][0]),
            "shp": scratch + fx.Int64(lay["shp"][0]),
            "m1b": fused,
            "args": {
                "core": core,
                "w_o": w_o,
                "prefix": prefix,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "x_dbg": 0,
                "w_gate": w_gate,
                "bias": bias,
                "w_ld": w_ld,
                "w_sgu": w_sgu,
                "w_sd": w_sd,
                "w13": w13,
                "w13s": w13s,
                "w2": w2,
                "w2s": w2s,
                "ln_w": ln_w,
                "w_up": w_up,
                "out": out,
            },
        }
        # the OPT_* bits' switches and regions
        c["ug_wave"] = bool(key.opt & OPT_UG_WAVE) and s <= 8
        c["pack_down"] = pack_down_enabled(s, key.opt)
        c["route_bound"] = bool(key.opt & OPT_ROUTE_BOUND) and s <= 8
        c["tag_x"] = bool(key.opt & OPT_TAG_X)
        c["batch"] = bool(key.opt & OPT_BATCH)
        c["inter_light"] = LEAN_ON[0] if lean else 0
        c["lean"] = lean
        c["pad_lq"] = pad_lq
        c["pad_ip"] = pad_ip
        c["down_batch"] = 2 if key.opt & OPT_DOWN2 else k2b.DOWN_BATCH
        if lean and LEAN_ON[2]:
            c["down_batch"] = LEAN_ON[2]
        c["sgu_regs"] = bool(key.opt & OPT_SGU_REGS)
        c["fin_one"] = bool(key.opt & OPT_FIN_ONE) and s <= SENT_ROWS
        c["front_only"] = not key.experts
        # (OPT_SD_NODRAIN) where the shared down's FINAL words are sentinels
        c["sd_nodrain"] = (
            bool(key.opt & OPT_SD_NODRAIN)
            and k2_sent(key)
            and bool(key.opt & OPT_SENT_FINAL)
        )
        c["waits"] = bool(key.opt & OPT_WAITS)
        rlogp = k2_rlogp(key)
        c["rlog_parts"] = rlogp
        if const_expr(rlogp):
            roff = rlogp_offset()
            rhalf = fx.Int64(par) * rlogp_half_bytes()
            c["rlogp"] = [shift(preg(b, roff, "rlogp"), rhalf) for b in bases]
            c["rlogp_own"] = shift(preg(own, roff, "rlogp"), rhalf)
        if const_expr(key.opt & OPT_TAG_X):
            c["xt"] = sreg(scratch, tag_layout()["xt"][0], "xt")
        sent = k2_sent(key)
        if const_expr(sent):
            # this layer parity's sentinel regions
            lpar = fx.Int64(layer % 2) * sent_half_bytes()
            sl = sent_layout()
            c["sent_ar"] = bool(key.opt & OPT_SENT)
            c["sent_latr"] = bool(key.opt & OPT_SENT_LATR)
            c["latr4"] = latr4_enabled(s, key.opt)
            c["sent_final"] = bool(key.opt & OPT_SENT_FINAL)
            c["mb"] = mb
            for region in ("ars", "latrs", "finals"):
                off = sent_offset() + sl[region][0]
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
            c[region] = sreg(scratch, lay[region][0], region)
        on, tls = key.timeline, lds.tls.ptr
        stamp_begin(on, tls, tid, TL_POINTS)
        # ---- the fused M1b: core's rows, a flag a combine task
        if const_expr(fused):
            R = key.m1b_ranks
            c["crdy"] = sreg(scratch, lay["crdy"][0], "crdy")
            c.update(
                Q=key.m1b_qlen,
                R=R,
                splits=key.m1b_splits,
                src=m1b_post(key).src,
                uv=m1b_post(key).uv,
                part_fp32=key.part_fp32,
                TC=m1b_ctok(key),
                lat=st.m1b.peek().lat.ptr,
                cw=st.m1b.peek().cw.ptr,
                core_cm=CM_DEV,
                cmb=[preg(b, key.m1b_off, "cmb") for b in bases] if R > 1 else [],
                cmb_own=preg(own, key.m1b_off, "cmb"),
            )
            c["args"].update(
                o=o,
                o_sb=o_sb,
                o_sh=o_sh,
                lse=lse,
                lse_sb=lse_sb,
                lse_sh=lse_sh,
                seq_lens=seq_lens,
                qsl=qsl,
                w_v=w_v,
                wv_sh=wv_sh,
                wv_sn=wv_sn,
                w_vs=w_vs,
                vs_sh=vs_sh,
                vs_sn=vs_sn,
                vs_sk=vs_sk,
                gate=gate,
            )
            if const_expr(key.m1c):
                c["ardy"] = sreg(scratch, lay["ardy"][0], "ardy")
                c["m1c_ht"] = m1c.geometry(key.m1b_qlen)[0]
                ml = main.m1c.peek()
                m1c.cta(
                    {
                        "S": s,
                        "Q": key.m1b_qlen,
                        "stamps": False,
                        "dbg": 0,
                        "wide": key.m1c_wide,
                        # no warp specialization in here: with it the fused
                        # TP8 builds fault (memory access) where M1c alone
                        # passes (not root-caused)
                        "ws": 0,
                        "bid": bid,
                        "tid": tid,
                        "cm": CM_DEV,
                        "ks": ml.ks.ptr,
                        "xm": ml.xm.ptr,
                        "xp": ml.xp.ptr,
                        "xi": ml.xi.ptr,
                        "args": {
                            "qb": m1c_q,
                            "kv": m1c_kv,
                            "pages": m1c_pages,
                            "indptr": m1c_indptr,
                            "part_o": o,
                            "part_lse": lse,
                            "scale": m1c_scale,
                            "vscale": m1c_vscale,
                        },
                        "done": lambda f: publish(c["put"], c["ardy"], f, 1, tid == 0),
                    }
                )
                # M1c's LDS is the stages' (``MainLds``): its last DMAs (a
                # block past its end, prefetched) landed, every wave done
                m1c.wait_dma()
            if const_expr(key.dsa == 2):
                # the DSA attention's items on the top CTAs, waves 0 .. 3 (its
                # 4-wave body), a flag an item; its LDS the stages' (the
                # publish's barrier: every wave done with it)
                c["ardy"] = sreg(scratch, lay["ardy"][0], "ardy")
                dk = dsa_build(key)
                _, cta0 = dsa.geometry(dk)
                # outside the dynamic if: a method call's base there is
                # carried as its state (the LDS storage has no IR value)
                dlds = main.dsa.peek().raw.ptr
                dargs = {
                    "q": m1c_q,
                    "stride_q": dk.groups * dsa.NH * dsa.ENTRY,
                    "stride_qh": dsa.ENTRY,
                    "kv": m1c_kv,
                    "idx": m1c_pages,
                    "iptr": m1c_indptr,
                    "topk": m1c_pages,
                    "topk_st": dsa.TOPK,
                    "bt": dsa_bt,
                    "bt_st": dsa_bt_st,
                    "part_o": o,
                    "part_lse": lse,
                    "c_log2": m1c_scale,
                    "idx_bytes": m1c_vscale,
                    "bsr": dsa_bsr,
                    "bsm": dsa_bsm,
                }
                if bid >= cta0:
                    dsa_stage(c, dk, bid - cta0, tid, dlds, dargs)
                    stamp(on, tls, tid, 20)
            if const_expr(R > 1):
                m1b.stage_push(c)
            stamp(on, tls, tid, 14)
            if bid < NA:
                m1b.combine_tasks(
                    c, NA, lambda task: publish(c["put"], c["crdy"], task, 1, tid == 0)
                )
            stamp(on, tls, tid, 17)
        # ---- o_proj on every CTA past AttnRes's
        eb = bid - E0
        lb = eb - k2b.R_TASKS
        is_r = (bid >= E0) & (eb < k2b.R_TASKS)
        is_l = (bid >= E0 + k2b.R_TASKS) & (lb < k2b.L_TASKS)
        # o_proj first (every AttnRes CTA waits on the slowest partial; loads
        # retire in order), the early weights after: they land before x does
        if is_r:
            stage_oproj(c, bid - O0)
            stamp(on, tls, tid, 1)
            rops = k2b.early_loads(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS)
            k2b.early_compute(c, 0, eb // k2b.R_PARTS, eb % k2b.R_PARTS, rops)
        if is_l:
            stage_oproj(c, bid - O0)
            stamp(on, tls, tid, 1)
            lops = k2b.early_loads(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS)
            k2b.early_compute(c, 1, lb // k2b.L_PARTS, lb % k2b.L_PARTS, lops)
        if (bid >= O0) & ~is_r & ~is_l:
            stage_oproj(c, bid - O0)
            stamp(on, tls, tid, 1)
            gi = bid - O0
            if gi < k2b.G_TASKS:
                k2b.early_compute(c, 2, gi, 0, k2b.early_loads(c, 2, gi, 0))
        # ---- AttnRes: the reduced o_proj -> x; then route / SiTU
        if bid < NA:
            stage_oproj(c, bid + BLOCKS - NA)
            stamp(on, tls, tid, 18)
            if const_expr(ar_tok):
                # (OPT_AR_TOK) the token's slices, gate and mix on this CTA
                tok_stages(
                    c, bid, before=lambda t, mi: k2a.stage_treduce(c, t, mi, tper)
                )
                if const_expr(sent and (key.opt & OPT_SENT)):
                    tt = bid % tslots
                    tm = bid // tslots
                    if (tt < s) & (tm >= tm0) & (tm < tm0 + tmm):
                        k2a.rearm_tar(c, tt, tm - tm0, tper)
            else:
                if const_expr(key.opt & OPT_PRELOAD):
                    # the slice's loads before the AR poll
                    sld = k2a.slice_loads(c, bid)
                    k2a.stage_reduce(c, bid)
                    stamp(on, tls, tid, 1)
                    k2a.stage_slice_pre(c, bid, sld)
                else:
                    k2a.stage_reduce(c, bid)
                    stamp(on, tls, tid, 1)
                    stage_slice(c, bid)
                stamp(on, tls, tid, 2)
                stage_gates(c, bid)
                stamp(on, tls, tid, 8)
                stage_mix(c, bid)
                if const_expr(sent and (key.opt & OPT_SENT)):
                    # the sentinel words stage_reduce read, off its critical path
                    k2a.rearm_ar(c, bid)
            stamp(on, tls, tid, 9)
            # the shared SiTU of token t on CTA (t + h0) % 56, first: SGU lands
            # before the logits
            hb = (bid + NA - h0) % NA
            if const_expr(not h_late):
                for rr in range_constexpr((s + NA - 1) // NA):
                    if hb + NA * rr < s:
                        k2b.stage_h(c, hb + NA * rr)
                stamp(on, tls, tid, 13)
            for rr in range_constexpr((s + NA - 1) // NA):
                if bid + NA * rr < s:
                    if const_expr(rlogp and (key.opt & OPT_WAITS)):
                        # (OPT_WAITS) the bias loads before the parts' poll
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
        if const_expr(not key.experts):
            # ---- the front's outputs; vLLM's routed experts run after the launch
            k2b.export_front(c, bid)
            k2b.run_sdown_plain(c, bid, w_sd)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)
        else:
            # ---- the routed experts
            # the latent (ready ~10 us before the route) quantized first
            if const_expr(k2b.few_rows(s)):
                k2b.load_latq4(c)
            else:
                k2b.load_latq(c)
            stamp(on, tls, tid, 12)
            nt = k2b.load_route(c)
            stamp(on, tls, tid, 11)
            total = nt * k2b.UG_GROUPS
            last = total - 1
            # reversed placement: the round's leftover tasks go to the high CTAs,
            # whose early work ends first (the AttnRes / route CTAs start ug last)
            task = BLOCKS - 1 - bid
            ops = k2b.ug_loads(c, fx.min(task, last))
            if const_expr(bool(lean & 8)):
                # (OPT_LEAN) the CTA's last task issues no task after it
                while task + BLOCKS < total:
                    nxt = task + BLOCKS
                    ops_n = k2b.ug_loads(c, nxt)
                    k2b.stage_ug(c, task, ops)
                    if const_expr(on):  # noqa: SIM102
                        if task < 3 * BLOCKS:
                            stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
                    task = nxt
                    ops = ops_n
                if task < total:
                    k2b.stage_ug(c, task, ops)
                    if const_expr(on):  # noqa: SIM102
                        if task < 3 * BLOCKS:
                            stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
            else:
                while task < total:
                    nxt = task + BLOCKS
                    ops_n = k2b.ug_loads(c, fx.min(nxt, last))
                    k2b.stage_ug(c, task, ops)
                    if const_expr(on):  # noqa: SIM102
                        # (timeline builds) the CTA's first three ug tasks' ends: 14,
                        # 17, 20
                        if task < 3 * BLOCKS:
                            stamp(on, tls, tid, 14 + 3 * (task // BLOCKS))
                    task = nxt
                    ops = ops_n
            stamp(on, tls, tid, 3)
            if const_expr(h_late):  # noqa: SIM102
                if bid < NA:
                    hb = (bid + NA - h0) % NA
                    for rr in range_constexpr((s + NA - 1) // NA):
                        if hb + NA * rr < s:
                            k2b.stage_h(c, hb + NA * rr)
                    stamp(on, tls, tid, 13)
            if bid < k2b.DOWN_TASKS:
                if const_expr(key.opt & OPT_DOWN_STREAM and s <= 8):
                    dops = k2b.down_win_loads(c, bid, nt)
                else:
                    dops = k2b.down_loads(c, bid, nt, fx.min(c["wave"], nt - 1))
                if const_expr(k2b.inter_lds(s)):
                    k2b.load_inter(c)
                stamp(on, tls, tid, 15)
                if const_expr(key.opt & OPT_DOWN_STREAM and s <= 8):
                    k2b.stage_down_win(c, bid, nt, dops)
                else:
                    k2b.stage_down(c, bid, nt, dops)
                stamp(on, tls, tid, 16)
            if const_expr(key.opt & OPT_SDOWN_FIRST):
                k2b.run_sdown_first(c, bid, w_sd)
                k2b.run_sdown_rest(c, bid, w_sd)
            else:
                k2b.run_sdown_rest(c, bid, w_sd)
                k2b.run_sdown(c, bid, w_sd)
            stamp(on, tls, tid, 4)
            if (bid >= k2b.LN0) & (bid < k2b.LN0 + k2b.LN_TASKS):
                k2b.run_lnorm(c, bid)
            stamp(on, tls, tid, 5)
            if bid < k2b.UP_TASKS * k2b.up_splits(s):
                k2b.run_up(c, bid)
            stamp(on, tls, tid, 6)
            if const_expr(key.reduce):  # noqa: SIM102 (traced: `and` does not combine traced values)
                if (bid >= k2b.RED0) & (bid < k2b.RED0 + k2b.RED_TASKS):
                    k2b.stage_reduce(c, bid - k2b.RED0)
            stamp(on, tls, tid, 7)
            stamp_flush(on, tls, tl, tid, bid, TL_POINTS)

    @flyc.jit
    def launch(
        core: Int64,
        o: Int64,
        o_sb: Int32,
        o_sh: Int32,
        lse: Int64,
        lse_sb: Int32,
        lse_sh: Int32,
        seq_lens: Int64,
        qsl: Int64,
        w_v: Int64,
        wv_sh: Int32,
        wv_sn: Int32,
        w_vs: Int64,
        vs_sh: Int32,
        vs_sn: Int32,
        vs_sk: Int32,
        gate: Int64,
        m1c_q: Int64,
        m1c_kv: Int64,
        m1c_pages: Int64,
        m1c_indptr: Int64,
        m1c_scale: Int32,
        m1c_vscale: Int32,
        dsa_bt: Int64,
        dsa_bt_st: Int32,
        dsa_bsr: Int32,
        dsa_bsm: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gate: Int64,
        bias: Int64,
        w_ld: Int64,
        w_sgu: Int64,
        w_sd: Int64,
        w13: Int64,
        w13s: Int64,
        w2: Int64,
        w2s: Int64,
        ln_w: Int64,
        w_up: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        layer: Int32,
        health: Int64,
        alarm: Int64,
        tl: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        k2(
            core,
            o,
            o_sb,
            o_sh,
            lse,
            lse_sb,
            lse_sh,
            seq_lens,
            qsl,
            w_v,
            wv_sh,
            wv_sn,
            w_vs,
            vs_sh,
            vs_sn,
            vs_sk,
            gate,
            m1c_q,
            m1c_kv,
            m1c_pages,
            m1c_indptr,
            m1c_scale,
            m1c_vscale,
            dsa_bt,
            dsa_bt_st,
            dsa_bsr,
            dsa_bsm,
            w_o,
            prefix,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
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
            scratch,
            peers,
            rank,
            epoch,
            layer,
            health,
            alarm,
            tl,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(k2, launch)
    _BUILDS[key] = launch
    return launch


TP_ = k2b.TP


def ptr(t):
    return 0 if t is None else t.data_ptr()


def dsa_args(key: K2Build, m1b_in, dsa_in) -> list:
    """The DSA stage's ABI words (M1c's slots, then ``dsa_bt`` / ``dsa_bt_st``
    / ``dsa_bsr`` / ``dsa_bsm``): q, kv, idx (or with the fold the top-k), iptr,
    c_log2, idx's bytes (the block table's), bt, bt_st, bsr, bsm; zeros
    without it."""
    if dsa_in is None:
        return [0] * 10
    dk = dsa_build(key)
    a = dsa.host_args(dk, **dsa_in)
    # the stage's strides are the build's constants (``layer.build``)
    q = dsa_in["q"]
    assert q.stride(0) == dk.groups * dsa.NH * dsa.ENTRY and q.stride(1) == dsa.ENTRY
    assert not key.dsa_fold or a["topk_st"] == dsa.TOPK
    so, sl = dsa.partial_shapes(dk)
    o, lse = m1b_in["o"], m1b_in["lse"]
    assert o.stride(0) == so[2] * so[3] and lse.stride(0) == sl[2]
    assert lse.dtype == torch.float32
    pages = a["topk"] if key.dsa_fold else a["idx"]
    return [a["q"], a["kv"], pages, a["iptr"], a["c_log2"], a["idx_bytes"],
            a["bt"], a["bt_st"], a["bsr"], a["bsm"]]  # fmt: skip


def k2_launch(
    key: K2Build,
    *,
    core,
    w_o,
    prefix,
    blocks,
    ares_nw,
    ares_qk,
    in_nw,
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
    scratch,
    peers,
    rank,
    epoch,
    layer,
    health,
    alarm,
    tl=None,
    m1b_in=None,
    m1c_in=None,
    dsa_in=None,
    front=None,
):
    """Host launcher: ``core`` [S, 1536] (o_proj's input), ``prefix`` updated in
    place, ``out`` the MoE output [S, 7168]; MoE weights as ``moe``. With
    ``key.m1b_qlen``, ``m1b_in`` is ``mla_back.mla_post``'s (o, lse, seq_lens,
    qsl, w_v, w_v_scale, gate) and this launch writes ``core`` first. With
    ``key.m1c``, ``m1c_in`` is ``mla_attn.mla_attn``'s (q, kv, pages, indptr,
    scale, kv_scale), its partials M1b's o / lse (split 0's views). With
    ``key.dsa`` 1 ``m1b_in``'s o / lse are ``dsa_attn``'s partials (split 0's
    views), launched before this, and with ``uv_bf16`` its ``w_v`` the bf16
    [12, 128, 512] and ``w_v_scale`` None; with ``key.dsa`` 2 this launch runs
    the attention first, ``dsa_in`` ``dsa_attn.host_args``' inputs (a
    contiguous query). Without ``key.experts``, ``front`` is (latent [S, 3584]
    bf16, top-16 experts [S, 16] int32, weights [S, 16] f32) the launch writes,
    passed in the w2 / w13 / w13s slots, and ``out`` gets this rank's shared
    partial."""
    assert (m1b_in is not None) == (key.m1b_qlen > 0)
    assert (m1c_in is not None) == key.m1c
    assert (dsa_in is not None) == (key.dsa == 2)
    assert (front is None) == key.experts
    if front is not None:
        s = key.tokens
        lat, ids, wts = front
        assert lat.shape == (s, k2b.LAT) and lat.dtype == torch.bfloat16
        assert ids.shape == (s, k2b.TOPK) and ids.dtype == torch.int32
        assert wts.shape == (s, k2b.TOPK) and wts.dtype == torch.float32
        assert lat.is_contiguous() and ids.is_contiguous() and wts.is_contiguous()
        w13, w13s, w2 = ids, wts, lat
    # the regions the OPT_* bits use exist
    assert SENT_READY or not (k2_sent(key) or k2_rlogp(key)), (
        "OPT_SENTS / OPT_RLOG_PARTS without the runner's peer regions"
    )
    assert TAG_READY or not (key.opt & OPT_TAG_X), (
        "OPT_TAG_X without the runner's region"
    )
    if m1c_in is not None and m1c.wide_kv(m1c_in["kv"]):
        key = replace(key, m1c_wide=True)
    f = build(key)
    _run_compiled(
        f,
        core.data_ptr(),
        *(m1b.host_args(key.m1b_ranks, **m1b_in) if m1b_in is not None else [0] * 16),
        *(
            [*m1c.host_args(**m1c_in), 0, 0, 0, 0]
            if m1c_in is not None
            else dsa_args(key, m1b_in, dsa_in)
        ),
        w_o.data_ptr(),
        prefix.data_ptr(),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        ares_nw.data_ptr(),
        ares_qk.data_ptr(),
        in_nw.data_ptr(),
        w_gate.data_ptr(),
        bias.data_ptr(),
        w_ld.data_ptr(),
        w_sgu.data_ptr(),
        w_sd.data_ptr(),
        w13.data_ptr(),
        w13s.data_ptr(),
        w2.data_ptr(),
        w2s.data_ptr(),
        ln_w.data_ptr(),
        w_up.data_ptr(),
        out.data_ptr(),
        scratch.data_ptr(),
        peers.data_ptr(),
        rank,
        epoch.data_ptr(),
        layer,
        health.data_ptr(),
        alarm,
        ptr(tl),
        torch.cuda.current_stream(),
    )
