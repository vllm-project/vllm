# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4-Pro AMD mono decode held to `DecodeNumerics` (RFC #68016,
T2).

`MonoRunner.forward` is the launch pair this file exercises, and it is the
whole layer: K1 runs the attention seam and the attention's projections, K2
runs the sparse MLA, the output projections, the attention's TP all-reduce,
the delayed mHC FFN seam, the router, both expert paths and the MoE's own
all-reduce. The whole thing runs. What is *declared*, with no tolerance
anywhere, is the FFN seam and the routing it feeds: `res_out`, the folded mHC
streams the next layer reads, and which experts the top-6 picked.

**V4-Pro has no FFN-only entry point.** DeepSeek-V4.1's package exposes
`DSV41MonoLayer.ffn`, so its adapter can hand the seam every operand and
declare the launch from its arguments alone. This package does not: the FFN
seam is a stage of K2, reached only by running the attention above it. So the
adapter drives `forward` and takes the seam's operands as they stand, which
makes the attention an *input* to the declaration rather than part of it.

**Two of those operands reach no argument**, and both are read back rather
than re-derived:

- `pend`, the attention's all-reduced output. `stages.seam.stage_reduce` sums
  the ranks' partials straight out of peer memory into LDS, so no tensor ever
  holds it. `MonoRunner.attn_view` returns it along with the per-rank partials
  it was summed from, and the declaration replays that sum
  (`common.ops.sum_partials`: fp32 in rank order, then one bf16 rounding).
- the routing. `stages.moe.stage_route` publishes its picks to a scratch
  mailbox that only the device reads. `MonoRunner.route_view` returns them.

Reading `pend` back is weaker than being handed it, and the docstring says so
rather than leaving a reader to work it out: a wrong attention produces a
wrong `pend`, and the fold then matches the declaration built on that same
wrong `pend`. What this file holds is the seam's own arithmetic, which is what
T2 is for. The attention above it is covered by comparison against vLLM's op
chain in `tests/models/test_dsv4_mono_numerics.py`, and the two are
complementary rather than redundant.

**The seam is replayed, not bounded, so `res_out` is an equality.** Every
operand reaching the fold is a bf16 or fp32 value the kernel receives bit for
bit (`res_mid`, `post_a` and `comb_a` are K1 outputs this runner holds), and
no stage between them is a reduction whose order the source leaves open: the
TP reduce, the mHC fold, the collapse and the RMSNorm's sum of squares all
have their operation order written out in `mono/stages/seam.py`, and the
package sets no fast-math flag, so no multiply is contracted into a following
add. All four are replayed operation for operation, which makes the declared
error on `res_out` zero at every width. Roundings that are not replayed are
emulated instead (`bounds.nearer`), carrying only the chance that the kernel's value
fell on the other side of a tie.

**The collapse's pre-mix is an exact operand, not a declared one.**
`stage_gate` stores the same fp32 `pre` both to `pre_out`, which `forward`
returns, and to the `prem` mailbox that `stage_norm` polls. So the
declaration takes `pre` from the returned tensor and never has to declare the
Sinkhorn, the gate's `hw_rsq` or its sigmoid chain. That is a real narrowing
of scope and it is deliberate: those produce the *next* seam's mixes, not this
one's, so nothing on the path to `res_out` or to the router passes through
them.

Where V4-Pro's arithmetic differs from V4.1's, and this file with it:

- `seam.collapse_chunk` sums the four streams **pairwise**, `(p0 r0 + p1 r1) +
  (p2 r2 + p3 r3)`, where V4.1 accumulates them in stream order.
- the RMSNorm covers 7168 columns in four chunks of 2048, not three.
- the mean is `div_rn(tot, 7168, 1/7168)`, a correctly-rounded IEEE divide,
  where V4.1 uses `fma(tot, 1/H, eps)`; the epsilon is a separate fp32 add
  afterwards, and it is `1e-6`, not `1e-20`.
- the norm applies its weight before the reciprocal, `(x w) r`.
- `ROUTER_DEPTH` is 49: K is 7168, so `router._k0s` gives 7 K steps a wave
  rather than V4.1's 5.

**The MoE output is not declared, and cannot be**, for the reason
DeepSeek-V4.1's adapter gives at length: `out` is two FP8 GEMVs with an FP8
requantization between them whose step is wider than the first GEMV's error
envelope, so it can be neither emulated nor charged without the bound
exceeding the answer it bounds. `test_the_moe_output_is_live` holds it to what
can be asserted without a tolerance, finite and no all-zero token row, which
an all-NaN expert path or a combine that never ran would fail.

Deliberate limits, each with its reason:

- `vllm()` returns None. The two-sided comparison is advisory, it can only
  suppress a failure, and composing an unfused vLLM layer is separate work
  that `test_dsv4_mono_numerics.py` already does on its own terms.
- The weights are random and no reference reads them, so this file does not
  reproduce AITER's preshuffles. A permutation of a random tensor is another
  random tensor of the same distribution, and nothing below depends on which
  weight element the kernel pairs with which activation: the declaration
  starts at `pend` and at `res_mid`, both of which are *outputs* of the paths
  those weights feed. The moment anything here declares the expert path, the
  layouts have to come back.
- TP8, which is what `tests/models/test_dsv4_mono_layers.py` and the CI step
  use. `Dims` constructs at TP1, 2 and 4 as well, but the deployment this
  package exists for is an 8-GPU MI355X node and the attention shard shapes
  below are written for it.
- `max_undetermined` and `max_overlapping` are carried over from the
  DeepSeek-V4.1 adapter and have not yet been measured on gfx950. See the
  comments on them.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import pytest
import ray
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import numerics as N
from tests.models.common.specialized_decode import reference as R
from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from vllm.platforms import current_platform

TP = 8

# ---------------------------------------------------------------- shapes
# Mirrored from the kernel rather than imported, so that one of them changing
# under this file is a failure and not a silently different comparison.
# `MonoLayerWeights.check` and `AttnWeights.check` hold the tensors to them.
HIDDEN = 7168
HC = 4  # mHC residual streams
MIX = HC * (HC + 2)  # 24: the mix projection's rows, pre | post | comb
EXPERTS, TOPK = 384, 6
Q_RANK, HEAD_DIM, O_RANK = 1536, 512, 1024
QKV_ROWS = Q_RANK + HEAD_DIM  # `[wq_a; wkv]`, the one fused projection
MXFP8_GROUP = 32  # the MX block an E8M0 scale code covers

# ----------------------------------------------------------------- depth
# The one reduction in this file that is *bounded* rather than replayed. A
# `depth=` counts the dependent fp32 adds the reduction performs, and the
# default `bounds.dot` would charge is the whole K, which here is 7168 and far
# past the point where the bound exceeds the answer. Overstating a depth is
# safe, it only buys the kernel slack that
# `test_the_declared_bound_can_tell_the_answer_from_a_wrong_one` then has to
# catch; understating one fails loudly.
#
# `stages/router.py` writes the decomposition out: K in `PARTS` contiguous
# parts, each part's K steps spread over `WAVES` waves, a wave chaining
# `_k0s`'s `per_wave` MFMAs of 32 columns each, the wave partials summed in
# wave order (`common.ops.row_sum`) and the parts in part order
# (`stages.moe.stage_route`). At K = 7168 that is `per_wave = 7`, so the
# longest dependent chain is 32 + 7 + (8 - 1) + (4 - 1) adds rather than 7169.
# The same decomposition gives 47 at DeepSeek-V4.1's K = 5120, which is the
# number `bounds.mfma_accumulation_bound` names.
ROUTER_DEPTH = 32 + 7 + 7 + 3

# ------------------------------------------------- the seam's own shape
# `seam.stage_norm`: 256 threads, thread `tt` owning columns `8 tt + 2048 ch`
# for the four chunks `ch`, the columns past HIDDEN contributing a zero.
NORM_THREADS = 256
NORM_QUAD = 8  # columns a thread of a chunk
NORM_CHUNK = 2048  # `seam.NORM_CHUNK`
NORM_CHUNKS = -(-HIDDEN // NORM_CHUNK)  # 4, the kernel's `cdiv(hidden, chunk)`
# The lane and wave butterflies that reduce the per-thread sums, xor offsets in
# the order `common/ops.butterfly` applies them, which is the numerical
# contract that routine's docstring names. Only the first 256 threads, four
# waves, take part.
LANE_OFFSETS = (1, 2, 4, 8, 16, 32)
WAVE_OFFSETS = (1, 2)
WAVE = 64
NORM_WAVES = NORM_THREADS // WAVE
NORM_EPS = 1e-6  # `dims.NORM_EPS`, added to the mean after the divide

# How many fp32 roundings each replayed chain holds, for `_charged`. The fold:
# two products and their sum, then a product and a sum for each of the two
# middle streams, then the one `fma`. The collapse: four products, two pairwise
# sums, one sum of the pair. The norm's argument: a product and a sum a column,
# the two butterflies, the divide, the eps.
FOLD_ROUNDINGS = 3 + 2 * (HC - 2) + 1
COLLAPSE_ROUNDINGS = HC + (HC - 1)
NORM_ROUNDINGS = 2 * NORM_CHUNKS * NORM_QUAD + len(LANE_OFFSETS) + len(WAVE_OFFSETS) + 2

# ------------------------------------------------------- the step's shape
# What `build_inputs` lays out. The attention above the seam is an input to
# the declaration rather than part of it, so these pick the simplest step the
# kernels accept rather than a realistic one: one request a token, a full
# window each, a full HCA key table each.
WINDOW, SWA_BLOCK = 128, 64
RECORD, DATA, ALIGN = 584, 576, 576  # the `fp8_ds_mla` record and its page
KEY_WIDTH = 128  # the HCA key table width these builds take
COMPRESS = 128  # an HCA layer's compress ratio
CACHE_BLOCK = 256  # vLLM's block for this model, in uncompressed positions
COMP_ENTRIES = CACHE_BLOCK // COMPRESS  # so a compressed block holds this many
MAX_POSITION = 1 << 15


# --------------------------------------------------------- replayed fp32
# The replays below step through the seam's arithmetic one operation at a time,
# each step an exact float64 product or sum put back on the fp32 grid with
# `reference.f32_rne`. That is the kernel's own result and not a bound on it,
# which is what every zero in the declared error downstream of the seam rests
# on. What makes it legal: every `*` and `+` on an `fx.Float32` lowers to
# `arith.mulf` / `arith.addf` carrying the ambient fast-math flags
# (`flydsl.expr.utils.arith`), and this package never opens a `fastmath(...)`
# context, so no multiply is contracted into a following add and each operation
# rounds exactly once. `stages/seam.fma` is the seam's only fusion and is
# written out wherever it is meant.
#
# `bounds.nearer` is the same idea for a value that already carries error: the
# rounding is reproduced into the reference rather than charged, and because a
# rounding is monotone that costs nothing wherever the declared interval does
# not straddle a grid point. `_charged` below is what the replays fall back to
# where an operand is not the kernel's own bits.


def _charged(x: B.Bounded, magnitude: torch.Tensor, roundings: int) -> B.Bounded:
    """A replay is the kernel's own arithmetic only where its operands were the
    kernel's own bits. Where they were not, each of the chain's `roundings`
    fp32 steps may land on a different fp32 number than the one replayed, so
    charge them. `magnitude` bounds the intermediates the chain passes through.

    The charge is gated on the propagated error rather than added flat, so a
    row whose operands all settled keeps an error of exactly zero and stays an
    equality rather than a bound. Where it does fire it sits several orders
    under the propagated term it rides on, because nothing reaches here
    unsettled by less than a bf16 step.

    As the file stands it never fires: `_pend` emulates every rounding of the
    TP reduce and so declares an error of exactly zero, which leaves the fold,
    the collapse and the sum of squares all settled. That is the claim the
    seam's checks rest on, not a coincidence, and this is here so that the
    bound stays sound rather than silently wrong if some later operand stops
    being the kernel's own bits."""
    unsettled = (x.error > 0).to(x.error.dtype)
    charge = unsettled * (roundings * B.F32_ROUNDOFF) * magnitude
    return B.Bounded(x.value, x.error + charge)


def _like(x: torch.Tensor, value: float) -> torch.Tensor:
    """`value` as a one-element tensor of `x`'s dtype and device, so that a
    constant the kernel holds in fp32 can be rounded to fp32 the same way."""
    return torch.full((1,), value, dtype=x.dtype, device=x.device)


# ---------------------------------------------------------------- the cache
def _paged_cache(blocks: int, block: int, device: torch.device) -> torch.Tensor:
    """`[blocks, block, 584]` uint8 over pages of `round_up(block 584, 576)`
    bytes, the way vLLM binds a packed V4 cache. `MonoRunner.forward` asserts
    the inner stride, so the padding has to be in the page and not between the
    records."""
    page = -(-block * RECORD // ALIGN) * ALIGN
    raw = torch.zeros(blocks * page, dtype=torch.uint8, device=device)
    return torch.as_strided(raw, (blocks, block, RECORD), (page, RECORD, 1))


def _record_offsets(cache: torch.Tensor, block: int, slots: torch.Tensor):
    """The flat byte view of `cache` and, for each slot, the byte offsets of
    its data and of its scales."""
    n = cache.untyped_storage().nbytes() - cache.storage_offset()
    flat = torch.as_strided(cache, (n,), (1,))
    slots = slots.to(cache.device).long()
    b, o = slots // block, slots % block
    return (
        flat,
        b * cache.stride(0) + o * DATA,
        b * cache.stride(0) + block * DATA + o * 8,
    )


def _write_records(
    cache: torch.Tensor, block: int, slots: torch.Tensor, kv: torch.Tensor
) -> None:
    """`fp8_ds_mla` records of the bf16 kv rows `kv` at `slots`: the 448 nope
    dims in e4m3 with a UE8M0 a 64, the 64 rope dims in bf16, as vLLM's insert
    lays them out."""
    nope_dims = HEAD_DIM - 64
    nope = kv.float()[:, :nope_dims].view(-1, 7, 64)
    exponent = torch.ceil(torch.log2(nope.abs().amax(-1).clamp_min(1e-4) / 448.0))
    quantized = (nope * torch.exp2(-exponent)[..., None]).clamp(-448, 448)
    data = torch.cat(
        [
            quantized.reshape(-1, nope_dims).to(torch.float8_e4m3fn).view(torch.uint8),
            kv[:, nope_dims:].to(torch.bfloat16).contiguous().view(torch.uint8),
        ],
        1,
    )
    scales = torch.zeros(kv.shape[0], 8, dtype=torch.uint8, device=kv.device)
    scales[:, :7] = (exponent + 127).clamp(0, 255).to(torch.uint8)
    flat, at_data, at_scales = _record_offsets(cache, block, slots)
    column = torch.arange(DATA, device=kv.device)
    flat[(at_data[:, None] + column).reshape(-1)] = data.reshape(-1)
    column = torch.arange(8, device=kv.device)
    flat[(at_scales[:, None] + column).reshape(-1)] = scales.reshape(-1)


def _filled_cache(
    blocks: int, block: int, generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """A cache whose every slot holds a record of a random normalized kv row.

    Random rather than a consistent history, because nothing in this file
    reads the attention's *value*: the declaration starts at `pend`, which is
    read back from peer memory. What the records have to be is well formed, so
    that the attention produces finite numbers rather than NaNs that every
    comparison below would silently pass."""
    cache = _paged_cache(blocks, block, device)
    rows = blocks * block
    kv = _randn((rows, HEAD_DIM), generator).to(device)
    kv = kv * torch.rsqrt(kv.pow(2).mean(-1, keepdim=True))
    _write_records(cache, block, torch.arange(rows, device=device), kv.bfloat16())
    return cache


# ---------------------------------------------------------------- weights
# A generator draws on its own device and nowhere else, so these take the
# device off the generator rather than off the caller: the replicated tensors
# below come from a CPU generator, so that two ranks seeded alike draw the same
# bits, and the MoE's are drawn straight onto the GPU, because at TP8 `w13`
# alone is a gigabyte and does not want a CPU copy on the way.
def _randn(shape: tuple[int, ...], g: torch.Generator) -> torch.Tensor:
    return torch.randn(shape, generator=g, device=g.device)


def _randint(
    low: int, high: int, shape: tuple[int, ...], g: torch.Generator
) -> torch.Tensor:
    return torch.randint(
        low, high, shape, generator=g, device=g.device, dtype=torch.uint8
    )


def _fp8(
    rows: int,
    columns: int,
    generator: torch.Generator,
    device: torch.device,
    stride: int | None = None,
) -> torch.Tensor:
    """A random e4m3 weight `[rows, columns]`, optionally with its rows
    `stride` apart, which is how vLLM pads an FP8 weight whose K is a multiple
    of 512 (`dims.ld`) and what `AttnWeights.check` holds `wq_b` and `wo_a`
    to."""
    values = _randn((rows, columns), generator).clamp(-6.0, 6.0)
    values = values.to(torch.float8_e4m3fn).to(device)
    if stride is None:
        return values.contiguous()
    padded = torch.zeros((rows, stride), dtype=torch.float8_e4m3fn, device=device)
    padded[:, :columns] = values
    return padded[:, :columns]


def _e8m0(
    shape: tuple[int, ...], generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """Random E8M0 scale codes. 118..122 are `2^-9 .. 2^-5`, which puts a
    group in the same range as the bf16 activations it meets, and stays well
    clear of 255, the code that means NaN."""
    return _randint(118, 123, shape, generator).to(device)


def _fp4(
    shape: tuple[int, ...], generator: torch.Generator, device: torch.device
) -> torch.Tensor:
    """A random packed `fp4x2` weight. Every byte pattern is a pair of finite
    E2M1 values, so this needs no clamping the way e4m3 does."""
    return _randint(0, 256, shape, generator).to(device).view(torch.float4_e2m1fn_x2)


def _rope_table(device: torch.device) -> torch.Tensor:
    """A GPT-J rope table `[MAX_POSITION, 64]` fp32, cos then sin.

    Built here rather than from `build_deepseek_v4_rope`, which would need the
    checkpoint's config and so a model download, for one step of a test whose
    declaration does not reach the rope at all. What the kernel requires of it
    is the dtype and the width, which `AttnWeights.check` asserts."""
    position = torch.arange(MAX_POSITION, dtype=torch.float64)
    inverse = 1.0 / (10000.0 ** (torch.arange(32, dtype=torch.float64) * 2 / 64))
    angle = position[:, None] * inverse[None, :]
    table = torch.cat([angle.cos(), angle.sin()], dim=-1)
    return table.float().to(device).contiguous()


# ---------------------------------------------------------------- inputs
@dataclass(frozen=True, slots=True)
class FFNInputs:
    """One decode step's operands: the kernel's own layouts for `run`, and the
    float64 logicals the declaration reads.

    Only this rank's weights, unlike DeepSeek-V4.1's adapter, which holds every
    rank's attention partial because it supplies them. Here the attention's
    all-reduce has already happened by the time the declaration starts, and
    `MonoRunner.attn_view` hands back both the sum and the partials it summed,
    so the ranks never have to agree on anything the declaration reads.

    Everything a rank does *not* draw for itself is drawn from a CPU generator
    seeded off `seed` alone, so every rank arrives at the same layer inputs,
    the same router and the same seam without a collective."""

    width: int
    tp: int
    rank: int
    device: torch.device

    # ---- what `forward` takes
    weights: Any  # MonoLayerWeights
    x: torch.Tensor  # [M, HIDDEN] bf16
    residual: torch.Tensor  # [M, HC, HIDDEN] bf16
    post_mix: torch.Tensor  # [M, HC, 1] f32
    res_mix: torch.Tensor  # [M, HC, HC] f32
    positions: torch.Tensor  # [M] int64
    slot_mapping: torch.Tensor  # [M] int64
    swa_cache: torch.Tensor  # [blocks, SWA_BLOCK, RECORD] uint8
    swa_indices: torch.Tensor  # [M, WINDOW] int32
    swa_lens: torch.Tensor  # [M] int32
    token_to_req: torch.Tensor  # [M] int32
    topk_indices: torch.Tensor  # [M, KEY_WIDTH] int32, compressed slots
    comp_cache: torch.Tensor  # [blocks, COMP_ENTRIES, RECORD] uint8

    # ---- float64 logicals, what `declare` reads
    gate_w: torch.Tensor  # [EXPERTS, HIDDEN]
    bias: torch.Tensor  # [EXPERTS]
    ffn_norm: torch.Tensor  # [HIDDEN]


def build_inputs(
    width: int, seed: int, tp: int, rank: int, device: torch.device
) -> FFNInputs:
    """One step's weights, activations and metadata."""
    from vllm.models.deepseek_v4.amd.mono.dims import Dims
    from vllm.models.deepseek_v4.amd.mono.runner import AttnWeights, MonoLayerWeights

    dims = Dims(tp)
    heads, groups = dims.heads, dims.groups
    inter, sh_inter, group_k = dims.inter, dims.sh_inter, dims.group_k

    def generator(tag: int) -> torch.Generator:
        """A CPU generator, so that two ranks drawing the same tag draw the
        same bits whatever their device's RNG stream does."""
        return torch.Generator().manual_seed(seed * 1_000_003 + tag)

    def device_generator(tag: int) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed(seed * 1_000_003 + tag)
        return g

    g = generator(0)
    bf16 = torch.bfloat16

    # ---- replicated: every rank's seam, router and layer input are the same
    # bits, or the all-reduce at the end is summing eight different layers.
    residual = torch.randn((width, HC, HIDDEN), generator=g)
    residual = residual * torch.rsqrt(residual.pow(2).mean(-1, keepdim=True))
    residual = residual.to(bf16).to(device)
    x = (torch.randn((width, HIDDEN), generator=g) * 0.5).to(bf16).to(device)
    # The ranges the fold really sees: the gate publishes `post` as
    # `2 sigmoid(.)` and `comb` as a Sinkhorn-normalized matrix.
    post_mix = (torch.sigmoid(torch.randn((width, HC, 1), generator=g)) * 2).to(device)
    res_mix = torch.rand((width, HC, HC), generator=g) + 0.1
    for _ in range(20):
        res_mix = res_mix / res_mix.sum(-1, keepdim=True)
        res_mix = res_mix / res_mix.sum(-2, keepdim=True)
    res_mix = res_mix.to(device)

    gate_w = (torch.randn((EXPERTS, HIDDEN), generator=g) * 0.02).to(bf16).to(device)
    bias = (torch.randn((EXPERTS,), generator=g) * 0.02).to(device)
    seam: dict[str, dict[str, torch.Tensor]] = {}
    for part in ("attn", "ffn"):
        seam[part] = dict(
            fn=(torch.randn((MIX, HC * HIDDEN), generator=g) * 0.01).to(device),
            scale=((torch.randn((3,), generator=g) * 0.5).abs() + 0.5).to(device),
            base=(torch.randn((MIX,), generator=g) * 0.1).to(device),
            norm=(1 + torch.randn((HIDDEN,), generator=g) * 0.1).to(bf16).to(device),
        )

    # ---- the step's metadata. One request a token, each with a full window
    # of its own and a full HCA key table of its own, so the slot mapping is
    # the identity and there is no block table to get wrong: the attention is
    # an input to this declaration, not part of it. An HCA layer's key table
    # holds compressed slots rather than indices through a block table
    # (`global_keys`), so no table is built and `forward` passes its dummy.
    positions = torch.arange(width, dtype=torch.int64) * WINDOW + (WINDOW - 1)
    positions = positions.to(device)
    slot_mapping = positions.clone()
    swa_indices = (
        torch.arange(width, dtype=torch.int32)[:, None] * WINDOW
        + torch.arange(WINDOW, dtype=torch.int32)[None, :]
    ).to(device)
    swa_lens = torch.full((width,), WINDOW, dtype=torch.int32, device=device)
    token_to_req = torch.arange(width, dtype=torch.int32, device=device)
    topk_indices = (
        torch.arange(width, dtype=torch.int32)[:, None] * KEY_WIDTH
        + torch.arange(KEY_WIDTH, dtype=torch.int32)[None, :]
    ).to(device)
    gc = generator(1)
    swa_cache = _filled_cache(width * WINDOW // SWA_BLOCK, SWA_BLOCK, gc, device)
    comp_cache = _filled_cache(
        width * KEY_WIDTH // COMP_ENTRIES, COMP_ENTRIES, gc, device
    )

    # ---- this rank's shards. Nothing below is read by the declaration, so
    # neither the preshuffles nor the scale pairing are reproduced; see the
    # module docstring.
    ga, gd = generator(2 + rank), device_generator(2 + rank)
    attn = AttnWeights(
        layer_id=0,
        wqkv=_fp8(QKV_ROWS, HIDDEN, ga, device),
        wqkv_scale=_e8m0((QKV_ROWS // 32, HIDDEN // 32), ga, device),
        q_norm=(1 + torch.randn((Q_RANK,), generator=ga) * 0.1).to(bf16).to(device),
        kv_norm=(1 + torch.randn((HEAD_DIM,), generator=ga) * 0.1).to(bf16).to(device),
        wq_b=_fp8(heads * HEAD_DIM, Q_RANK, ga, device, stride=Q_RANK + 256),
        wq_b_scale=_e8m0((heads * HEAD_DIM // 32, Q_RANK // 32), ga, device),
        wo_a=_fp8(groups * O_RANK, group_k, ga, device, stride=group_k + 256),
        wo_a_scale=_e8m0((groups * 32, group_k // 32), ga, device),
        wo_b=_fp8(HIDDEN, groups * O_RANK, ga, device),
        wo_b_scale=_e8m0((HIDDEN // 32, groups * 32), ga, device),
        attn_sink=torch.randn((heads,), generator=ga).to(device),
        cos_sin=_rope_table(device),
        ratio=COMPRESS,
    )
    weights = MonoLayerWeights(
        attn=attn,
        hc_attn_fn=seam["attn"]["fn"],
        hc_attn_scale=seam["attn"]["scale"],
        hc_attn_base=seam["attn"]["base"],
        attn_norm=seam["attn"]["norm"],
        hc_ffn_fn=seam["ffn"]["fn"],
        hc_ffn_scale=seam["ffn"]["scale"],
        hc_ffn_base=seam["ffn"]["base"],
        ffn_norm=seam["ffn"]["norm"],
        gate_w=gate_w,
        bias=bias,
        w13=_fp4((EXPERTS, 2 * inter, HIDDEN // 2), gd, device),
        w13_s=_e8m0((EXPERTS * 2 * inter, HIDDEN // MXFP8_GROUP), gd, device),
        w2=_fp4((EXPERTS, HIDDEN, inter // 2), gd, device),
        w2_s=_e8m0((EXPERTS * HIDDEN, dims.down_scale_cols), gd, device),
        sgu=_fp8(2 * sh_inter, HIDDEN, ga, device),
        sgu_s=_e8m0((2 * sh_inter // 32, HIDDEN // 32), ga, device),
        sw2=_fp8(HIDDEN, sh_inter, ga, device),
        sw2_s=_e8m0((HIDDEN // 32, sh_inter // 32), ga, device),
    )
    attn.check(dims)
    weights.check(dims)

    return FFNInputs(
        width=width,
        tp=tp,
        rank=rank,
        device=device,
        weights=weights,
        x=x,
        residual=residual,
        post_mix=post_mix,
        res_mix=res_mix,
        positions=positions,
        slot_mapping=slot_mapping,
        swa_cache=swa_cache,
        swa_indices=swa_indices,
        swa_lens=swa_lens,
        token_to_req=token_to_req,
        topk_indices=topk_indices,
        comp_cache=comp_cache,
        gate_w=gate_w.double(),
        bias=bias.double(),
        ffn_norm=seam["ffn"]["norm"].double(),
    )


def _sentinel_outs(inputs: FFNInputs) -> tuple[torch.Tensor, ...]:
    """The five buffers `forward` writes its outputs into, with the MoE output
    pre-filled with NaN.

    `MonoRunner._outs` allocates them with `torch.empty`, so a token row the
    MoE never writes would hold whatever the caching allocator last left
    there: finite, non-zero, and silently past both halves of
    `test_the_moe_output_is_live`. The failure that check exists for, a token
    tiling that drops a row at some odd width, is exactly the one that would
    go green. Starting from NaN makes it loud, and `out` is written and never
    read by the kernel (`stages/moe` stores to it twice and loads from it
    nowhere), so the sentinel cannot reach the arithmetic.

    Only `out` is poisoned. `res_out` is compared elementwise against a
    declaration carrying zero error, which already fails on an unwritten
    element, and the other three are the next layer's mixes, which this step
    does not use. Mirrors `MonoRunner._outs`; the shapes are asserted by the
    checks that read them."""
    width, device = inputs.width, inputs.device
    f32 = dict(dtype=torch.float32, device=device)
    return (
        torch.full((width, HIDDEN), float("nan"), dtype=torch.bfloat16, device=device),
        torch.empty_like(inputs.residual),
        torch.empty(width, HC, 1, **f32),
        torch.empty(width, HC, HC, **f32),
        torch.empty(width, HC, **f32),
    )


# ------------------------------------------------------------ declaration
def _pend(view: Any, tp: int) -> B.Bounded:
    """The attention output the FFN seam folded, declared from the partials it
    was summed from (`MonoRunner.attn_view`).

    `common/ops.sum_partials`: fp32, rank order 0 .. tp - 1, then bf16. Every
    partial sum is emulated rather than charged (`bounds.emulated_rounding`,
    which reproduces the rounding into the reference instead of charging it),
    because every operand is a bf16 the kernel receives bit for bit: the
    reduce is reproduced exactly, down to the tie-break of the bf16 store, and
    `pend` comes out carrying no error at all. Charging the fp32 roundings
    instead would cost roughly one element in ten a whole bf16 step, since a
    sum of eight bf16s lands on a bf16 tie about that often, and the RMSNorm
    below would spread that over every element.

    Past `dims.TWO_HOP_ROWS` the all-reduce takes two hops and a rank holds
    partials only for the columns it owns; the rest arrive already summed and
    already bf16, so for those the kernel's own bits are the declaration
    (`AttnView.owned` says which is which)."""
    parts = view.parts.double()
    summed = B.Bounded.exact(parts[0])
    for src in range(1, tp):
        summed = B.emulated_rounding(
            B.Bounded(summed.value + parts[src], summed.error), torch.float32
        )
    summed = B.emulated_rounding(summed)
    owned = view.owned
    if (owned.start, owned.stop) == (0, HIDDEN):
        return summed
    replayed = torch.zeros(HIDDEN, dtype=torch.bool, device=summed.value.device)
    replayed[owned] = True
    gathered = view.pend.double()
    return B.Bounded(
        torch.where(replayed, summed.value, gathered),
        torch.where(replayed, summed.error, torch.zeros_like(summed.error)),
    )


def _fold(
    pend: B.Bounded,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
) -> B.Bounded:
    """`seam.slice_row` replayed: the owed post folded into the four residual
    streams. -> `res_out`, declared.

    The fold applies the mixes the *previous* seam handed out, which is what
    "delayed" means: the mixes this seam publishes feed the next launch, not
    this one, so no Sinkhorn lies on the path to `res_out` or to the router,
    and none is declared. Output stream by output stream: `post pend +
    comb_0 r_0`, then the two middle terms added one at a time, then the last
    folded in by the one explicit `fma` in the routine, which rounds its
    product and its sum together and so is written as one `f32_rne` of the whole
    expression."""
    post = post_mix.double().unsqueeze(-1)  # [M, HC out, 1]
    comb = res_mix.double().transpose(-1, -2)  # [M, HC out, HC source]
    streams = residual.double()  # [M, HC source, HIDDEN]
    fold = R.f32_rne(
        R.f32_rne(post * pend.value.unsqueeze(-2))
        + R.f32_rne(comb[..., 0:1] * streams[..., 0:1, :])
    )
    for h in range(1, HC - 1):
        fold = R.f32_rne(
            fold + R.f32_rne(comb[..., h : h + 1] * streams[..., h : h + 1, :])
        )
    fold = R.f32_rne(comb[..., HC - 1 :] * streams[..., HC - 1 :, :] + fold)
    N.assert_same_expression(
        fold,
        R.mhc_post(pend.value, residual, post_mix, res_mix),
        "the mHC fold",
    )
    # `pend` reaches every stream through its own mix and nothing else, so its
    # error propagates by that one factor. It is zero whenever the TP reduce
    # settled, which is what makes `res_out` an equality.
    error = (post.abs() * pend.error.unsqueeze(-2)).expand_as(fold).contiguous()
    magnitude = (post * pend.value.unsqueeze(-2)).abs() + comb.abs() @ streams.abs()
    return B.emulated_rounding(
        _charged(B.Bounded(fold, error), magnitude, FOLD_ROUNDINGS)
    )


def _collapse(folded: B.Bounded, pre: torch.Tensor) -> B.Bounded:
    """`seam.collapse_chunk` replayed: the four bf16 streams the fold just
    stored, by the pre-mix, summed **pairwise**. -> the RMSNorm's input, fp32.

    `pre` is an exact operand rather than a declared one: `seam.stage_gate`
    stores the same fp32 value both to `pre_out`, which `forward` returns, and
    to the `prem` mailbox this stage polls. So the Sinkhorn and the gate's own
    transcendentals stay out of the declaration entirely, which is the whole
    reason the read-back is worth having."""
    streams = folded.value  # [M, HC, HIDDEN]
    mix = pre.double().unsqueeze(-1)  # [M, HC, 1]
    low = R.f32_rne(
        R.f32_rne(mix[:, 0] * streams[:, 0]) + R.f32_rne(mix[:, 1] * streams[:, 1])
    )
    high = R.f32_rne(
        R.f32_rne(mix[:, 2] * streams[:, 2]) + R.f32_rne(mix[:, 3] * streams[:, 3])
    )
    value = R.f32_rne(low + high)
    N.assert_same_expression(value, R.mhc_collapse(folded.value, pre), "the collapse")
    error = (mix.abs() * folded.error).sum(-2)
    magnitude = (mix.abs() * streams.abs()).sum(-2)
    return _charged(B.Bounded(value, error), magnitude, COLLAPSE_ROUNDINGS)


def _normed(collapsed: B.Bounded, norm_weight: torch.Tensor) -> B.Bounded:
    """`seam.stage_norm` replayed on the collapsed row `[M, HIDDEN]`:
    `bf16((bf16(x) w) rsq(x.x / H + eps))`. -> the router's input, declared.

    The sum of squares is not a reduction whose order has to be guessed. 256
    threads each take 32 columns, `8 tt + 2048 ch`, square and accumulate them
    in series; a 6-step lane butterfly reduces the wave, four wave totals go
    through a 2-step butterfly, and `common/ops.butterfly` applies its offsets
    in the order it is given, which that routine's docstring names as the
    numerical contract. All of it is replayed, so wherever the collapse settled
    the sum is the kernel's own and not a bound on it. Note which value goes
    where: the squares are taken
    on the fp32 collapse, while the row that is scaled and stored is its bf16
    rounding.

    The mean is a `div_rn`, Markstein's correctly-rounded divide, so the
    float64 quotient rounded to fp32 is the same number the hardware returns.
    What is left is `hw_rsq`, one ulp, and the two fp32 multiplies that apply
    it, which are charged rather than replayed: an error already the size of an
    fp32 step cannot be emulated through an fp32 rounding (the step the two
    values may disagree by is wider than the roundoff being avoided), so
    emulating there would cost more than it saves. The final store to bf16 is
    emulated again, because by then the error is four orders below a bf16
    step."""
    value, device = collapsed.value, collapsed.value.device
    width = value.shape[0]
    thread = torch.arange(NORM_THREADS, device=device)
    chunk = torch.arange(NORM_CHUNKS, device=device)
    base = thread[:, None] * NORM_QUAD + chunk[None, :] * NORM_CHUNK
    taken = base < HIDDEN  # [NORM_THREADS, NORM_CHUNKS]
    at = base.clamp(max=HIDDEN - NORM_QUAD)[..., None] + torch.arange(
        NORM_QUAD, device=device
    )
    mine = torch.where(
        taken[..., None], value[:, at.reshape(-1)].view(-1, *at.shape), 0.0
    )

    # 32 squares a thread, chunk by chunk and column by column inside a chunk.
    square = mine.reshape(width, NORM_THREADS, NORM_CHUNKS * NORM_QUAD)
    total = torch.zeros(width, NORM_THREADS, dtype=value.dtype, device=device)
    for column in range(NORM_CHUNKS * NORM_QUAD):
        total = R.f32_rne(total + R.f32_rne(square[..., column] * square[..., column]))

    lane = torch.arange(WAVE, device=device)
    total = total.reshape(width, NORM_WAVES, WAVE)
    for offset in LANE_OFFSETS:
        total = R.f32_rne(total + total[..., lane ^ offset])
    waves = total[..., 0]  # [M, NORM_WAVES], lane 0's store to `red`
    slot = torch.arange(NORM_WAVES, device=device)
    for offset in WAVE_OFFSETS:
        waves = R.f32_rne(waves + waves[..., slot ^ offset])

    mean = R.f32_rne(waves[..., :1] / float(HIDDEN))
    argument = R.f32_rne(mean + R.f32_rne(_like(value, NORM_EPS)))
    # The collapse's own error reaches the root through the sum of squares.
    taken_all = taken[..., None].expand(*at.shape).reshape(-1)
    live = torch.zeros(HIDDEN, dtype=torch.bool, device=device)
    live[at.reshape(-1)[taken_all]] = True
    spread = 2.0 / HIDDEN * (value.abs() * collapsed.error * live).sum(-1, keepdim=True)
    root = argument.rsqrt()
    rstd = B.elementwise(
        _charged(B.Bounded(argument, spread), argument.abs(), NORM_ROUNDINGS),
        root,
        -0.5 * argument.pow(-1.5),
        relative=B.TRANSCENDENTAL_RELATIVE,
        absolute=B.TRANSCENDENTAL_FLUSH,
    )

    stored = B.emulated_rounding(collapsed)  # the bf16 row the scale is applied to
    weighted = B.mul(stored, B.Bounded.exact(norm_weight))
    return B.emulated_rounding(B.mul(weighted, rstd))


def _scores(inputs: FFNInputs, normed: B.Bounded) -> B.Bounded:
    """The quantity the router takes its top-k by: `sqrt(softplus(logit))` plus
    the correction bias, declared, `[M, EXPERTS]`.

    The bias steps back out of the arithmetic afterwards (a pick's weight comes
    off the score alone), but it is in the comparison, so it is what the tie
    margin has to be measured on. The router sums its four parts in fp32, not
    bf16, and `ROUTER_DEPTH` is the chain that sum really has.

    `stages.moe._score` writes the softplus out as `log2(1 + exp2(x log2e))
    ln2`, three hardware transcendentals and two fp32 multiplies by a
    constant, rather than calling a softplus. Each is charged where it falls,
    and the logit past 20 takes the kernel's own branch, which returns the
    logit itself (so does `reference.sqrt_softplus_score`, which the walk is
    checked against)."""
    logits = B.dot(normed, B.Bounded.exact(inputs.gate_w), depth=ROUTER_DEPTH)
    # `moe.LOG2E` and `moe.LN2` reach the arithmetic as `fx.Float32`, so the
    # declaration multiplies by the fp32 numbers the kernel holds and not by
    # the float64 ones they were written as.
    log2e = B.Bounded.exact(R.f32_rne(_like(logits.value, R.LOG2E)))
    ln2 = B.Bounded.exact(R.f32_rne(_like(logits.value, math.log(2.0))))
    exponential = B.exp2(B.mul(logits, log2e))
    one_plus = B.add(B.Bounded.exact(torch.ones_like(exponential.value)), exponential)
    logarithm = B.elementwise(
        one_plus,
        torch.log2(one_plus.value),
        1.0 / (one_plus.value * math.log(2.0)),
        relative=B.TRANSCENDENTAL_RELATIVE,
        absolute=B.TRANSCENDENTAL_FLUSH,
    )
    softplus = B.mul(logarithm, ln2)
    big = logits.value > 20.0
    softplus = B.Bounded(
        torch.where(big, logits.value, softplus.value),
        torch.where(big, logits.error, softplus.error),
    )
    root = softplus.value.clamp(min=0.0).sqrt()
    # `d sqrt / dx` is unbounded at zero, and the clamp only keeps it finite,
    # not small: a softplus that underflowed would hand every expert a score
    # bound wide enough to make every row of the width undetermined, and
    # `max_overlapping` would fail pointing at the reduction's depth. What
    # keeps it from firing is the `0.02` scale `build_inputs` draws `gate_w`
    # at: over K = 7168 bf16 columns that puts the logits near N(0, 1.69), so
    # the softplus stays above 1e-4 and this derivative below ~50. Widen that
    # scale and this is the line that has to be revisited.
    score = B.elementwise(
        softplus,
        root,
        0.5 / root.clamp(min=R.FLT_MIN),
        relative=B.TRANSCENDENTAL_RELATIVE,
        absolute=B.TRANSCENDENTAL_FLUSH,
    )
    N.assert_same_expression(
        score.value, R.sqrt_softplus_score(logits.value), "the router's score"
    )
    return B.add(score, B.Bounded.exact(inputs.bias))


@dataclass(frozen=True, slots=True)
class Declared:
    """One width's declaration. Held together because all three come out of
    one walk of the seam, which is the part worth not repeating."""

    res: B.Bounded  # [M, HC, HIDDEN], the kernel's `res_out`
    normed: B.Bounded  # [M, HIDDEN], the row the router scores
    scores: B.Bounded  # [M, EXPERTS]


def declare_ffn(inputs: FFNInputs, runner: Any, outs: tuple) -> Declared:
    """The FFN seam of the launch that has just run, declared: the float64
    values and the bounds on them, from one walk of the same expression.

    Takes the launch's own read-backs rather than rebuilding them, because two
    of the seam's operands reach no argument; see the module docstring. The
    three that do are K1 outputs this runner holds, cloned here so that a later
    launch cannot move a value a comparison has already been made against."""
    width = inputs.width
    pend = _pend(runner.attn_view(width), inputs.tp)
    folded = _fold(
        pend,
        runner.res_mid[:width].clone(),
        runner.post_a[:width].clone(),
        runner.comb_a[:width].clone(),
    )
    assert folded.value.shape == (width, HC, HIDDEN), folded.value.shape
    normed = _normed(_collapse(folded, outs[4].clone()), inputs.ffn_norm)
    assert normed.value.shape == (width, HIDDEN), normed.value.shape
    return Declared(res=folded, normed=normed, scores=_scores(inputs, normed))


# ---------------------------------------------------------------- the spec
@dataclass(slots=True)
class DSV4MonoFFN:
    """`DecodeSpec` over `MonoRunner.forward`'s FFN seam on one TP rank.

    Stateful only in its caches. Every check of the suite runs against one
    instance at one width, and the declaration is the expensive half of this
    file, so `build`, `declare` and `run` are each memoized: recomputing the
    declaration would double the step for nothing, and re-running the kernel
    would leave `attn_view` and `route_view` reading a different launch's
    memory than the one the bound was compared against."""

    runner: Any
    rank: int
    tp: int
    device: torch.device
    widths: tuple[int, ...]
    max_width: int
    # Nothing is excused. Carried over from the DeepSeek-V4.1 adapter, where
    # the kernel picked the reference's six experts in every row of the sweep;
    # this package has not been swept on gfx950 yet, and this number is the
    # one claim in the file that a green run would not establish on its own.
    max_undetermined: float = 0.0
    # How wide the bound is, the separate question: how many rows of a width
    # may have the top-6 boundary inside it at all. Also carried over, where it
    # left a row of headroom over a measured maximum of 1. The seam's
    # arithmetic is the same shape here, but K is 7168 rather than 5120 and the
    # collapse sums pairwise, so this is the number to revisit first if a
    # gfx950 sweep disagrees.
    max_overlapping: int = 2
    max_excused: float = 0.0  # `vllm()` is None, so there is nothing to excuse
    _built: dict[int, FFNInputs] = field(default_factory=dict)
    _declared: dict[int, Declared] = field(default_factory=dict)
    _ran: dict[int, tuple] = field(default_factory=dict)

    def build(self, width: int, seed: int) -> FFNInputs:
        if width not in self._built:
            self._built[width] = build_inputs(
                width, seed, self.tp, self.rank, self.device
            )
        return self._built[width]

    def _launch(self, inputs: FFNInputs) -> tuple:
        """One memoized launch, as `forward` returns it.

        The whole layer runs: the attention, the FFN seam, the router, both
        expert paths and the MoE's all-reduce. The read-backs the declaration
        needs are left in peer memory and in scratch by this launch and no
        other.

        `select` does nothing. On a production HCA layer it is vLLM's
        compressor, which writes the step's compressed rows into `comp_cache`
        between the kernels. `build_inputs` has already filled that cache with
        well formed random records and `topk_indices` with fixed slots into
        it, so there is nothing for the callback to supply: the attention is
        an input to this declaration, not part of it."""
        if inputs.width not in self._ran:
            outs = self.runner.forward(
                inputs.weights,
                inputs.x,
                inputs.residual,
                inputs.post_mix,
                inputs.res_mix,
                inputs.positions,
                inputs.slot_mapping,
                inputs.swa_cache,
                inputs.swa_indices,
                inputs.swa_lens,
                inputs.token_to_req,
                topk_indices=inputs.topk_indices,
                comp_cache=inputs.comp_cache,
                select=lambda normed, qr: None,
                outs=_sentinel_outs(inputs),
                topk=KEY_WIDTH,
                global_keys=True,
            )
            torch.accelerator.synchronize()
            self._ran[inputs.width] = outs
        return self._ran[inputs.width]

    def _declaration(self, inputs: FFNInputs) -> Declared:
        if inputs.width not in self._declared:
            outs = self._launch(inputs)
            self._declared[inputs.width] = declare_ffn(inputs, self.runner, outs)
        return self._declared[inputs.width]

    def declare(self, inputs: FFNInputs) -> B.Bounded:
        return self._declaration(inputs).res

    def declare_router_input(self, inputs: FFNInputs) -> B.Bounded:
        """The RMSNorm's output, declared: what the router's own declaration
        rests on, and the one quantity between `res_out` and the picks that no
        check of the contract itself confronts."""
        return self._declaration(inputs).normed

    def run(self, inputs: FFNInputs) -> torch.Tensor:
        """The launch's `res_out`, the folded mHC streams the next layer reads.

        `out` is the one thing this file does not *bound*, for the reason the
        module docstring gives. It is still held to being finite and written,
        by `test_the_moe_output_is_live`, which reads it through
        `moe_output`."""
        return self._launch(inputs)[1]

    def moe_output(self, inputs: FFNInputs) -> torch.Tensor:
        """The launch's `out`, the MoE result after the top-6 combine and the
        all-reduce. Same launch as `run`, not a second one."""
        return self._launch(inputs)[0]

    def router_input(self, inputs: FFNInputs) -> torch.Tensor:
        """The bf16 row `seam.stage_norm` handed the router, out of the
        scratch region the router reads it from. Same launch as `run`."""
        from vllm.models.deepseek_v4.amd.mono.layer import scratch_layout

        self._launch(inputs)
        width = inputs.width
        at, _ = scratch_layout(width, self.tp, KEY_WIDTH)["normed"]
        row = self.runner.scratch(width, KEY_WIDTH)[at : at + width * HIDDEN * 2]
        return row.view(torch.bfloat16).view(width, HIDDEN).clone()

    def supports(self, width: int) -> bool:
        return self.runner.supports(width)

    def vllm(self, inputs: FFNInputs) -> torch.Tensor | None:
        return None

    def route(self, inputs: FFNInputs) -> N.Routing:
        # The picks live in scratch, which only the launch writes, so the
        # launch has to have happened. `run` is memoized, so this is the step
        # the bound was compared against rather than a second one.
        self._launch(inputs)
        chosen, _ = self.runner.route_view(inputs.width, TOPK, KEY_WIDTH)
        return N.Routing(
            chosen=chosen.long(),
            scores=self._declaration(inputs).scores,
            topk=TOPK,
        )


# --------------------------------------------------------------- the suite
def _widths() -> tuple[int, ...]:
    """The step widths this decode is swept at.

    Named here rather than read off the package, which is the one place this
    adapter cannot follow DeepSeek-V4.1's: that package merges a step to one of
    a fixed `MERGE_WIDTHS`, and this one has no such table. `mono_decode` takes
    whatever row count the step has and `MonoRunner.kernels` compiles a build
    for it, so every count from 1 to `MAX_TOKENS` is a width that reaches
    production and none of them is privileged.

    So these are the counts where something about the kernel changes:
    `dims.TWO_HOP_ROWS` (42), where both all-reduces switch to two hops and
    `attn_view` starts reading the SUM region instead of replaying the
    partials; and the multiples of 7 the deployment actually produces, one
    request being a token plus six DSpark drafts, up to the 8 requests
    `MAX_TOKENS` is sized for. `sweep_widths` adds each one's neighbours and
    the small counts, which is where an off-by-one in the padding shows up."""
    from vllm.models.deepseek_v4.amd.mono.dims import TWO_HOP_ROWS

    return (7, 14, 28, TWO_HOP_ROWS, 56)


def _max_width() -> int:
    from vllm.models.deepseek_v4.amd.mono.runner import MAX_TOKENS

    return MAX_TOKENS


class DSV4MonoFFNNumerics(N.DecodeNumerics):
    """The adapter: which package this decode is, which widths it is held at,
    and the object the workers run the suite's checks on.

    Deliberately not named `Test...`, so pytest does not collect it, because it
    cannot be: its spec needs a `MonoRunner`, whose constructor performs a
    peer-memory handshake collective over the TP group, and the collecting
    process has no TP group. The collected surface is
    `test_the_layer_meets_its_declared_numerics` below, which starts the
    workers; this class is what each of them instantiates once and walks with
    `check_all`."""

    # A string literal rather than `PACKAGE`: the static gate reads this
    # without importing the file, and a name it would have to resolve reads as
    # no declaration at all.
    package = "vllm/models/deepseek_v4/amd/mono"
    # Which collected test runs this class, since pytest does not collect it by
    # name. Without it the gate cannot tell a deliberately uncollected adapter
    # from one that is silently never run.
    driven_by = "test_the_layer_meets_its_declared_numerics"
    widths = _widths()
    max_width = _max_width()

    def test_the_routers_input_lands_within_its_declared_bound(
        self, spec: "DSV4MonoFFN", width: int
    ):
        """The RMSNorm's output, against the declaration the routing rests on.

        `test_the_decode_lands_within_its_declared_bound` compares `res_out`,
        which the fold produces before the collapse or the norm runs, and the
        routing check compares picks rather than scores. So without this the
        collapse and the RMSNorm are declared and never confronted: a
        transcription slip in either would widen the score bound, and a wider
        score bound excuses rather than fails. `max_overlapping` holds that
        width down in aggregate; this holds the row itself."""
        inputs = spec.build(width, seed=width)
        declared = spec.declare_router_input(inputs)
        row = spec.router_input(inputs).double()
        assert row.shape == declared.value.shape, (
            f"width {width}: the router's input is {tuple(row.shape)}, not "
            f"{tuple(declared.value.shape)}"
        )
        N.assert_finite(row, "the router's input", width)
        over = (row - declared.value).abs() > declared.error
        assert not over.any(), (
            f"width {width}: {int(over.sum())} elements of the row the router "
            "scores are outside the bound the collapse and the RMSNorm "
            "declare, so the score bounds the routing check rests on are not "
            "describing this kernel."
        )

    def test_the_moe_output_is_live(self, spec: "DSV4MonoFFN", width: int):
        """`out` cannot be bounded, for the reason the module docstring gives,
        but it is still two FP8 GEMVs, a requantization, the top-6 combine and
        an all-reduce that no other check here reaches. Left unexamined, that
        whole expert path could return NaN or never be written with this suite
        green. Being unable to say how close `out` is to right is not a reason
        to decline to notice it is missing.

        `_sentinel_outs` hands the launch an `out` of NaNs, which is what gives
        the finite check its teeth: without it an unwritten row holds recycled
        allocator memory, which is finite and non-zero and would pass both
        halves of this."""
        out = spec.moe_output(spec.build(width, seed=width))
        assert out.shape == (width, HIDDEN), (
            f"width {width}: the MoE output is {tuple(out.shape)}, not "
            f"{(width, HIDDEN)}"
        )
        N.assert_finite(out, "the MoE output", width)
        empty = ~(out != 0).any(dim=-1)
        assert not empty.any(), (
            f"width {width}: {int(empty.sum())} token rows of the MoE output "
            f"are entirely zero, first at {int(empty.nonzero()[0])}. Nothing "
            "the experts or the combine produced reached those tokens."
        )


def _numerics_worker(monkeypatch, tp_size, pp_size, rank, port, width):
    from vllm.v1.worker.workspace import init_workspace_manager

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        init_workspace_manager(device)

        from vllm.distributed import get_tp_group
        from vllm.models.deepseek_v4.amd.mono.runner import MonoRunner

        suite = DSV4MonoFFNNumerics()
        spec = DSV4MonoFFN(
            runner=MonoRunner(tp_size, rank, get_tp_group().cpu_group, device),
            rank=rank,
            tp=tp_size,
            device=device,
            widths=suite.widths,
            max_width=suite.max_width,
        )
        # Read off the class rather than listed here, so a check added to the
        # contract reaches this adapter without this file being edited.
        ran = suite.check_all(spec, width)
        assert len(ran) >= 6, (
            f"rank {rank} ran only {len(ran)} checks ({list(ran)}), which is "
            "fewer than the four of the contract plus this adapter's two"
        )


@ray.remote(num_gpus=1, max_calls=1)
def _layer_numerics(monkeypatch, tp_size, pp_size, rank, distributed_init_port, width):
    _numerics_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port, width)


@dataclass(frozen=True, slots=True)
class _At:
    """`multi_process_parallel` calls `test_target.remote(monkeypatch, tp, pp,
    rank, port)` and passes nothing of the caller's own, so the width rides on
    the target instead of on the call."""

    width: int

    def remote(self, *args):
        return _layer_numerics.remote(*args, self.width)


def _on_cdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() == 4


@pytest.mark.skipif(not _on_cdna4(), reason="the mono kernels target CDNA4")
@pytest.mark.skipif(torch.accelerator.device_count() < TP, reason=f"needs {TP} devices")
@pytest.mark.parametrize(
    "width",
    N.sweep_widths(DSV4MonoFFNNumerics.widths, DSV4MonoFFNNumerics.max_width),
)
def test_the_layer_meets_its_declared_numerics(
    monkeypatch: pytest.MonkeyPatch, width: int
):
    """Every check of the T2 suite at one width, at TP8.

    One id a width rather than one a check, because each id costs a Ray
    cluster, a runner build on every rank, a FlyDSL compile of both kernels at
    that width and a float64 declaration over most of 384 experts: a launch per
    check would pay all of that over again to assert one more thing about the
    same numbers. The sweep stays one id a width, which is what lets a CI step
    name a single one."""
    pytest.importorskip("flydsl")
    multi_process_parallel(monkeypatch, TP, 1, _At(width))
