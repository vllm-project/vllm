# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Float64 definitions of the formats and layer math a specialized decode uses.

Any model's decode tests can use these. A test names the rule it expects
(`bf16_rne`, `to_e4m3_rne`, an E8M0 code rule, an RMSNorm, a softmax) and
compares its kernel against it, instead of inheriting whatever rounding some
other implementation happens to do.

The rule here: a definition is not derived from the implementation it checks,
and does not call a helper that implementation also calls. Otherwise a shared
bug cancels and the test passes.

One exception. A gate layout is an architecture spec, not mathematics, so
there is nothing to derive it from: the mHC functions (`sinkhorn`, `mhc_post`,
`mhc_mixes`, `mhc_delayed_seam`) transcribe
`vllm/model_executor/kernels/mhc/torch.py`. `mhc_mixes` says what that costs.

Two things the caller supplies rather than this file deciding:

- **Summation order.** Float32 addition does not associate, so the order a
  reduction runs in is part of what a kernel computes, not a detail of how.
  `ordered_sum` takes it as an argument, as do the definitions built on it.
- **Where the rounding falls.** Everything below is float64 throughout. A
  caller that wants its kernel's intermediate bf16 or MXFP8 rounding asks for
  it (`bf16_rne`, `mx_quantize`) at the point that kernel rounds. How far a
  kernel may then land from a definition here is a tolerance question; error
  bounds live in `bounds.py`.

A cache layout is a third kind of thing. The `records` section says what bytes
a KV writer puts where and what slots a key table names, and both are checked
by equality, never by a bound: a store has no arithmetic in it beyond the one
rounding the format already defines, and an index has none at all.

Formats, reduction orders and error metrics are the primitive tier (T1) of
#68016. The layer math is the yardstick the `DecodeNumerics` contract (T2)
measures against -- shared, so that it measures every model the same way."""

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch
import torch.nn.functional as F

F64 = torch.float64
# The smallest positive normal float32, which the E8M0 code rules floor at,
# under the name the device code gives it (attention/device.py, stages/moe.py).
FLT_MIN = 2.0**-126
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Indexed by the 4-bit E2M1 code: the sign is bit 3, so the negatives follow
# the positives in the same order.
E2M1_VALUES = torch.tensor(
    _E2M1_MAGNITUDES + tuple(-v for v in _E2M1_MAGNITUDES), dtype=F64
)
_FP8_BYTE_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
)


# ---------------------------------------------------------------- formats
def e8m0(codes: torch.Tensor) -> torch.Tensor:
    """Decode OCP E8M0 scales, where byte 0xFF encodes NaN."""
    scales = torch.exp2(codes.double() - 127)
    return scales.masked_fill(codes == 0xFF, torch.nan)


def _expand(scale: torch.Tensor, block: tuple[int, int]) -> torch.Tensor:
    return scale.repeat_interleave(block[0], -2).repeat_interleave(block[1], -1)


def dequant_fp8(
    quantized: torch.Tensor,
    scales: torch.Tensor,
    block: tuple[int, int],
    fnuz: bool,
) -> torch.Tensor:
    """E4M3 [..., N, K] (OCP, or FNUZ: the same bytes at half the value) with
    E8M0 codes [..., N / block[0], K / block[1]] -> float64 [..., N, K]."""
    assert quantized.dtype in _FP8_BYTE_DTYPES, (
        f"`quantized` holds fp8 bytes, got {quantized.dtype}"
    )
    assert not scales.is_floating_point(), (
        f"`scales` holds E8M0 codes, got {scales.dtype}"
    )
    fp8_dtype = torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn
    values = quantized.view(torch.uint8).view(fp8_dtype).double()
    return values * _expand(e8m0(scales), block)


def dequant_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp4x2 bytes [..., K / 2] (the low nibble the lower K) with E8M0 codes
    [..., K / 32] -> float64 [..., K]."""
    assert codes.dtype == torch.uint8, f"`codes` holds fp4x2 bytes, got {codes.dtype}"
    assert not scales.is_floating_point(), (
        f"`scales` holds E8M0 codes, got {scales.dtype}"
    )
    table = E2M1_VALUES.to(codes.device)
    nibbles = torch.stack([table[(codes & 15).long()], table[(codes >> 4).long()]], -1)
    return nibbles.flatten(-2) * e8m0(scales).repeat_interleave(32, -1)


# ---------------------------------------------------------------- rounding
def round_float(
    x: torch.Tensor,
    mantissa_bits: int,
    min_exponent: int,
    fmax: float | None = None,
) -> torch.Tensor:
    """`x` rounded to nearest-even onto a binary format with `mantissa_bits`
    mantissa bits and normal exponents >= `min_exponent` (subnormals below),
    saturating at `fmax` if given, else overflowing to inf at 2^(emax+1)."""
    x = x.double()
    if fmax is not None:
        x = x.clamp(-fmax, fmax)
    exponent = (torch.frexp(x.abs()).exponent.long() - 1).clamp(min=min_exponent)
    # float64, or exp2 of an integer tensor gives the quantum in the default
    # dtype and 2^(exponent - mantissa_bits) is past float32's range for a
    # large x.
    quantum = torch.exp2((exponent - mantissa_bits).double())
    rounded = torch.where(
        torch.isfinite(x) & (x != 0), torch.round(x / quantum) * quantum, x
    )
    if fmax is None:
        rounded = torch.where(
            rounded.abs() >= 2.0**128, rounded * float("inf"), rounded
        )
    return rounded


def bf16_rne(x: torch.Tensor) -> torch.Tensor:
    return round_float(x, 7, -126)


def f32_rne(x: torch.Tensor) -> torch.Tensor:
    return round_float(x, 23, -126)


def to_e4m3_rne(x: torch.Tensor, fnuz: bool) -> torch.Tensor:
    """The E4M3 value of `x` clamped to the format maximum (448 OCP, 224
    FNUZ), RNE."""
    return round_float(x, 3, -7 if fnuz else -6, 224.0 if fnuz else 448.0)


def _ceil_log2(value: torch.Tensor) -> torch.Tensor:
    mantissa, exponent = torch.frexp(value.double())
    return torch.where(
        value > 0, exponent.long() - (mantissa == 0.5).long(), -(1 << 20)
    )


def ceil_code(value: torch.Tensor) -> torch.Tensor:
    """The E8M0 round-up rule on an f32 `value` >= 0: its exponent field, plus
    one if its mantissa field is not zero (the smallest power of two >= the
    value for a normal one; 1 for a subnormal, 0 for zero)."""
    value = value.double()
    return torch.where(value < FLT_MIN, (value > 0).long(), _ceil_log2(value) + 127)


def mx_code_vllm(amax: torch.Tensor, fmax: float) -> torch.Tensor:
    """VLLM's `mxfp8_e4m3_quantize`: ceil(log2(RN_f32(max(amax, FLT_MIN)
    / fmax))) + 127, clamped to [0, 254] (0 for an all-zero group)."""
    scaled = f32_rne(amax.double().clamp(min=FLT_MIN) / fmax)
    return (_ceil_log2(scaled) + 127).clamp(0, 254)


# ---------------------------------------------------------------- route
def sqrt_softplus_score(logits: torch.Tensor) -> torch.Tensor:
    """`sqrt(softplus(logits))`, the DeepSeek-V4.1 router score. Like the
    kernels, `F.softplus` returns the logit itself above 20."""
    return torch.sqrt(F.softplus(logits.double()))


# ---------------------------------------------------------------- reductions
# Lanes per wave on CDNA.
WAVE = 64


def wave_butterfly(
    values: torch.Tensor, offsets: tuple[int, ...], op: str
) -> torch.Tensor:
    """Lane-xor butterfly reduction of `values` (float32, whole waves) with
    `op` ('add' or 'max'): for each offset in order, lane l combines with lane
    `l ^ offset`. The order matters because float32 addition is not
    associative."""
    assert op in ("add", "max"), f"unknown butterfly op {op!r}"
    assert values.numel() % WAVE == 0, (
        f"the butterfly folds whole waves, got {values.numel()} values"
    )
    combine = torch.maximum if op == "max" else torch.add
    folded = values.view(-1, WAVE)
    lane = torch.arange(WAVE, device=values.device)
    for offset in offsets:
        folded = combine(folded, folded[:, lane ^ offset])
    return folded.flatten()


# ---------------------------------------------------------------- metrics
# (mantissa bits, minimum normal exponent) per dtype, as `round_float` takes.
_FORMATS = {torch.float32: (23, -126)}


def ulp(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The ulp of `dtype` at `|x|` (the denormal spacing below its smallest
    normal). `x` is usually a float64 reference, hence the explicit `dtype`."""
    assert dtype in _FORMATS, f"no ulp for {dtype}"
    mantissa_bits, min_exponent = _FORMATS[dtype]
    exponent = torch.floor(torch.log2(x.double().abs())).clamp(min=min_exponent)
    return torch.exp2(exponent - mantissa_bits)


# ---------------------------------------------------------------- operands
def unshuffle_weight(weight: torch.Tensor, rows: int = 16) -> torch.Tensor:
    """A weight held in AITER's `shuffle_weight` preshuffle, back in row-major
    [..., N, K] order so that a dequantizer can read it.

    The preshuffle stores `[N / rows][K / lane][row][lane]`, the order an
    MFMA's operand loads want, so undoing it is that transpose the other way
    round. A lane is always 16 bytes, which is `16 / element_size` stored
    values: 16 fp8 codes (so half of a packed fp4x2 weight's K) but only 8
    bf16 ones. `shuffle_weight` takes its width as `16 / x.element_size()` for
    that reason, and the width is derived the same way here.

    There is no `cols`. AITER's layout is a pair, but its second value only
    sets a K block that is then split into lanes, and the block index and the
    sub-index recombine into the lane index, so it cancels out of the
    permutation: `(16, 16)` and `(16, 32)` shuffle a weight identically. Every
    call site in vLLM passes `(16, 16)` anyway. Taking it as a parameter would
    offer a knob that only ever scrambles the result, so `rows` (AITER's `IN`,
    which does change the grouping) is the one that stays.

    Written here because AITER ships the forward permutation and no inverse,
    and these tests run on CPU, where AITER does not import at all. If an
    inverse ever lands in AITER, this should call it: a layout written down in
    two places is a layout that drifts.
    """
    n, k = weight.shape[-2:]
    lane = 16 // weight.element_size()
    assert n % rows == 0 and k % lane == 0, (
        f"a ({rows}, 16) byte shuffle needs whole blocks, got [{n}, {k}] "
        f"of {weight.element_size()}-byte values"
    )
    blocks = weight.reshape(-1, n // rows, k // lane, rows, lane)
    return blocks.transpose(-3, -2).reshape(weight.shape)


def unshuffle_scale(scales: torch.Tensor) -> torch.Tensor:
    """E8M0 codes [..., rows, cols] held in AITER's `shuffle_scale` order,
    back in row-major order.

    `shuffle_scale` is `view(rows / 32, 2, 16, cols / 8, 2, 4).permute(0, 3,
    5, 2, 4, 1)`. Write `row = 32 r + 16 a + b` and `col = 8 c + 4 d + e`; the
    codes then come out in `(r, c, e, b, d, a)` order. That puts one 32-row
    block's scales -- both 16-row halves, all of K -- in a contiguous run.
    This function is that permutation inverted.

    The padding is the caller's to remove. AITER reaches this permutation
    through `e8m0_shuffle` (`aiter/utility/fp4_utils.py`), which first pads
    the rows up to a multiple of 256 and the columns up to a multiple of 8.
    The permutation stays within a 32-row block, so inverting it on the
    padded array is correct and the padding comes back where it went in, but
    it does come back: a caller holding a real `[m, n]` scale tensor wants
    `unshuffle_scale(padded)[..., :m, :n]`.
    """
    rows, cols = scales.shape[-2:]
    assert rows % 32 == 0 and cols % 8 == 0, (
        f"`shuffle_scale` needs [..., 32k, 8k] codes, got [{rows}, {cols}]"
    )
    stored = scales.reshape(-1, rows // 32, cols // 8, 4, 16, 2, 2)
    return stored.permute(0, 1, 6, 4, 2, 5, 3).reshape(scales.shape)


def mx_quantize(
    x: torch.Tensor, fmax: float, group: int = 32, fnuz: bool = False
) -> torch.Tensor:
    """`x` [..., K] through one MX block quantization and back out: the E8M0
    code `mx_code_vllm` gives each group of `group` values from that group's
    amax, then E4M3 round-to-nearest-even of the values divided by it.

    Float64 in, float64 out: the result is the operand a kernel's GEMM
    multiplies, not the bytes it stores. A definition that needs to know what
    an activation lost on its way in calls this where the kernel quantizes,
    and stays in float64 either side.

    `fmax` is what the scale code aims the group's amax at; `fnuz` picks the
    E4M3 the values then round onto. The two have to agree. Aiming past the
    format's own maximum saturates every group whose amax lands near the top
    of its range -- a clip of up to 2x that returns numbers rather than
    raising. Aiming below it is headroom, and the caller's business.
    """
    e4m3_max = 224.0 if fnuz else 448.0
    assert fmax <= e4m3_max, (
        f"the scale code aims at `fmax` and the rounding saturates at the "
        f"E4M3 maximum, so `fmax` is at most {e4m3_max} for "
        f"{'FNUZ' if fnuz else 'OCP'}, got {fmax}"
    )
    assert x.shape[-1] % group == 0, (
        f"`x`'s last axis is whole groups of {group}, got {x.shape[-1]}"
    )
    grouped = x.double().unflatten(-1, (-1, group))
    scale = e8m0(mx_code_vllm(grouped.abs().amax(-1, keepdim=True), fmax))
    return (to_e4m3_rne(grouped / scale, fnuz) * scale).flatten(-2)


# ---------------------------------------------------------------- records
# The DeepSeek-V4 `fp8_ds_mla` KV record, as
# `vllm/v1/attention/backends/mla/flashmla_sparse.py` documents it: 584 bytes
# a token, of which 576 are data (448 E4M3 latent dims, then the 64
# already-rotated RoPE dims as bf16, unquantized) and 8 are scale (7 UE8M0
# codes, one per 64 E4M3 dims, then one pad byte). DeepSeek-V4.1's own record
# is a different 528-byte layout; the V4 one here is shared with DSv4-Pro.
DS_MLA_DIMS = 512
DS_MLA_NOPE = 448
# One UE8M0 code per this many E4M3 dims.
DS_MLA_BLOCK = 64
DS_MLA_CODES = DS_MLA_NOPE // DS_MLA_BLOCK
DS_MLA_DATA = DS_MLA_NOPE + 2 * (DS_MLA_DIMS - DS_MLA_NOPE)
DS_MLA_SCALES = 8
DS_MLA_RECORD = DS_MLA_DATA + DS_MLA_SCALES
# The decode kernel's TMA stride, which a page is rounded up to.
DS_MLA_TMA = 576
# The amax floor every V4 writer applies before taking the scale code
# (`attention/front.py`, `common/ops/cache_utils.py`, and the CUDA
# `fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu`, all `1e-4`).
DS_MLA_AMAX_FLOOR = 1e-4


def ds_mla_code(amax: torch.Tensor, fnuz: bool) -> torch.Tensor:
    """The UE8M0 code a V4 writer gives a 64-dim block from its `amax`:
    `mx_code_vllm` of the amax floored at 1e-4, aimed at the E4M3 maximum
    (448 OCP, 224 FNUZ).

    The floor is all this adds over `mx_code_vllm`, and it is why the rule
    lives here rather than in an adapter: an all-tiny block gets code 105
    (OCP) and not what its own amax asks for, so a writer that drops the floor
    disagrees visibly rather than by a rounding step.

    `front.py` takes exactly this path. The Triton and CUDA writers reach the
    code through a float32 `log2f`, which can differ by one at a binade
    boundary, so a block whose floored amax divides to an exact power of two
    tests the transcendental rather than this rule.
    """
    e4m3_max = 224.0 if fnuz else 448.0
    return mx_code_vllm(amax.double().clamp(min=DS_MLA_AMAX_FLOOR), e4m3_max)


def ds_mla_record(
    values: torch.Tensor, codes: torch.Tensor, fnuz: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """One token's latent `values` [..., 512] and its 7 UE8M0 `codes` [..., 7]
    as the bytes a V4 writer stores: `(data uint8 [..., 576], scales uint8
    [..., 8])`.

    Two returns, not one 584-byte row: the regions are not adjacent. A page
    holds every token's data row first and every token's scale row after, so
    584 is only ever a page-arithmetic number (`ds_mla_page_bytes`).

    `codes` is an input rather than something this derives, which keeps the
    result a pure function of a layout and the assertion over it an equality;
    `ds_mla_code` is the rule a writer picks them by. The store's only
    rounding is the E4M3 one that `to_e4m3_rne` defines, and the cast after it
    is exact because the value is already on the grid. That clamp is also what
    keeps FNUZ right: torch saturates OCP past 448 but sends an FNUZ value
    past 224 to NaN.

    The RoPE dims are stored, not rounded, so a value that is not already
    bf16-exact is a caller error here and not a silent second rounding
    (`front.py` rounds them first, `cache_utils.py` asserts it).

    Byte 7 of the scale row is padding, written zero. No reader looks at it,
    but a writer that leaves it stale is writing bytes it did not mean to.
    """
    values = values.double()
    assert values.shape[-1] == DS_MLA_DIMS, (
        f"a record holds all {DS_MLA_DIMS} latent dims, got {values.shape[-1]}"
    )
    assert codes.shape[-1] == DS_MLA_CODES, (
        f"a record carries seven codes, one per {DS_MLA_BLOCK} E4M3 dims, "
        f"got {codes.shape[-1]}"
    )
    assert not codes.is_floating_point(), f"`codes` holds E8M0 codes, got {codes.dtype}"
    assert codes.numel() == 0 or (int(codes.min()) >= 0 and int(codes.max()) <= 0xFF), (
        f"an E8M0 code is one byte, got [{int(codes.min())}, {int(codes.max())}]"
    )
    rope = values[..., DS_MLA_NOPE:]
    assert torch.equal(rope, bf16_rne(rope)), (
        "the RoPE dims are stored as bfloat16 and not rounded here, so they "
        "arrive bfloat16-exact"
    )
    scale = e8m0(codes).repeat_interleave(DS_MLA_BLOCK, -1)
    quantized = to_e4m3_rne(values[..., :DS_MLA_NOPE] / scale, fnuz)
    fp8 = quantized.to(torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn)
    data = torch.cat(
        [fp8.view(torch.uint8), rope.to(torch.bfloat16).view(torch.uint8)], -1
    )
    scales = torch.zeros(
        codes.shape[:-1] + (DS_MLA_SCALES,), dtype=torch.uint8, device=codes.device
    )
    scales[..., :DS_MLA_CODES] = codes.to(torch.uint8)
    return data, scales


def ds_mla_values(data: torch.Tensor, scales: torch.Tensor, fnuz: bool) -> torch.Tensor:
    """A record's `data` [..., 576] and `scales` [..., 8] back as float64
    [..., 512]: the E4M3 dims times their block's decoded scale, then the
    RoPE dims read as bf16.

    The codes decode through `e8m0`, the file's E8M0 decoder, not the
    `(byte << 23)` bit shortcut a kernel uses. The two disagree at both ends:
    byte 0 is 2^-127 here and 0.0 to the shortcut, byte 0xFF is NaN here and
    infinite there. Neither end is reachable from a cache a V4 writer filled
    (the 1e-4 floor puts an OCP code near 105), and a second disagreeing
    decoder here would contradict `dequant_fp8` and `mx_quantize`.
    """
    # Before the shape check, because the `.view` below reinterprets: a 576
    # element bf16 row would pass the shape check and decode to 800 dims.
    assert data.element_size() == 1 and scales.element_size() == 1, (
        f"a record arrives as bytes, got {data.dtype} and {scales.dtype}"
    )
    assert data.shape[-1] == DS_MLA_DATA, (
        f"a data row is {DS_MLA_DATA} bytes, got {data.shape[-1]}"
    )
    assert scales.shape[-1] == DS_MLA_SCALES, (
        f"a scale row is {DS_MLA_SCALES} bytes, got {scales.shape[-1]}"
    )
    bytes_ = data.view(torch.uint8)
    codes = scales.view(torch.uint8)[..., :DS_MLA_CODES]
    nope = dequant_fp8(
        bytes_[..., :DS_MLA_NOPE].contiguous().unsqueeze(-2),
        codes.unsqueeze(-2),
        (1, DS_MLA_BLOCK),
        fnuz,
    ).squeeze(-2)
    rope = bytes_[..., DS_MLA_NOPE:].contiguous().view(torch.bfloat16).double()
    return torch.cat([nope, rope], -1)


def ds_mla_page_bytes(block_size: int) -> int:
    """The bytes a V4 page takes for `block_size` tokens: `block_size * 584`
    rounded up to the decode kernel's 576-byte TMA stride, which is what
    `MLAAttentionSpec(alignment=576)` applies. Not rounded to 584: the record
    width is not what the kernel strides by.
    """
    assert block_size > 0, f"a page holds at least one token, got {block_size}"
    real = block_size * DS_MLA_RECORD
    return ((real + DS_MLA_TMA - 1) // DS_MLA_TMA) * DS_MLA_TMA


def ds_mla_offsets(
    slots: torch.Tensor, block_size: int, page_bytes: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Byte offsets, from the base of the cache, of each physical slot's data
    row and scale row: `(data int64, scales int64)`, both the shape of
    `slots`.

    A slot sits in page `slot // block_size` at row `slot % block_size`.
    Within a page the data rows come first at a stride of 576, and the scale
    rows start at `block_size * 576` at a stride of 8. Not
    `block_size * 584`: the 584 bytes of a record are never contiguous.

    `page_bytes` overrides the default rule, which production allows. It still
    has to hold the records, since a page short of that aliases one slot's row
    onto the next page's.
    """
    assert block_size > 0, f"a page holds at least one token, got {block_size}"
    if page_bytes is None:
        page = ds_mla_page_bytes(block_size)
    else:
        assert page_bytes >= block_size * DS_MLA_RECORD, (
            f"a page of {page_bytes} bytes does not hold {block_size} records "
            f"of {DS_MLA_RECORD}, so two slots would share an address"
        )
        page = page_bytes
    slots = slots.long()
    assert slots.numel() == 0 or int(slots.min()) >= 0, (
        "`ds_mla_offsets` takes resolved physical slots, so an absent one is "
        "the caller's to drop before it asks for an address"
    )
    page_base = (slots // block_size) * page
    row = slots % block_size
    data = page_base + row * DS_MLA_DATA
    scales = page_base + block_size * DS_MLA_DATA + row * DS_MLA_SCALES
    return data, scales


# A key table entry naming no key. The kernels test `val != -1`.
KEY_ABSENT = -1
# Bit 31, which tags an entry as naming a compressed row rather than a window
# row. The kernels test `val < 0` on the int32, which is the same bit.
KEY_COMPRESSED = 1 << 31


def paged_slots(
    local: torch.Tensor, block_table: torch.Tensor, rows: int
) -> torch.Tensor:
    """Request-local compressed indices `local` [T, N] resolved to physical
    slots through `block_table` [T, B] of `rows` rows a block:
    `block_table[t, i // rows] * rows + i % rows`. An absent pick (< 0) stays
    absent. -> int64 [T, N].

    `block_table` is already one row a token, so a caller holding a
    per-request table indexes it by its token-to-request map first.

    The kernel clamps the index to zero before the lookup and throws the
    result away (`attention/front.py::_kt_round`). That is address generation,
    not meaning: a pick of -1 names no key, it does not name row 0 of the
    request's first block, and resolving it would assert the clamp instead of
    the table.

    In `global_keys` mode a kernel is handed the slots themselves and there is
    no block table, so the caller skips this.
    """
    assert rows > 0, f"a block holds at least one row, got {rows}"
    local = local.long()
    block_table = block_table.long()
    index = local.clamp(min=0)
    blocks = index // rows
    assert blocks.numel() == 0 or int(blocks.max()) < block_table.shape[-1], (
        f"`block_table` has {block_table.shape[-1]} blocks a row, which does "
        f"not cover index {int(local.max())} at {rows} rows a block"
    )
    slot = block_table.gather(-1, blocks) * rows + index % rows
    return torch.where(local < 0, torch.full_like(slot, KEY_ABSENT), slot)


def key_table(
    slots: torch.Tensor,
    positions: torch.Tensor,
    swa_lens: torch.Tensor,
    swa_slots: torch.Tensor,
    row: int,
    topk_slots: torch.Tensor | None = None,
    ratio: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The key table a DeepSeek-V4 decode writes for `T` tokens:
    `(table int32 [T, row], kv_len int64 [T])`.

    A row is a concatenation: the token's `ntopk` compressed keys, each a
    physical slot with bit 31 set; then its `nswa` window keys, each a plain
    physical slot; then `KEY_ABSENT` to the end. `ntopk` is
    `min((position + 1) // ratio, topk_slots.shape[-1])` and `nswa` is
    `swa_lens[t]`, both zero on a pad row (`slots[t] < 0`), which therefore
    has no keys whatever its position or window length.

    `slots` is the token's own KV slot, read only for that liveness test.
    `swa_slots` [T, W] and `topk_slots` [T, N] are physical, so a caller
    holding request-local compressed indices runs them through `paged_slots`
    first. A layer with no compressed keys passes neither `ratio` nor
    `topk_slots`; one without the other is rejected, since it would quietly
    produce a window-only table. `row` is required rather than defaulted,
    because the width a kernel allocates (`d.keys = topk_width + WINDOW`) is a
    planner decision and not part of what a row means.

    The two groups are not deduplicated against each other, by design: the tag
    sends an entry to a different cache with a different block size and page
    stride (`attention/back.py::key_rec`), so the same physical number in both
    groups is two different keys and appears twice. An entry is absent three
    ways: past `kv_len`, inside the compressed group where the indexer named
    nothing, and everywhere on a pad row.

    Two things this does not claim. The order within the compressed group is
    the indexer's emission order, radix-bin rather than descending logit, and
    this takes `topk_slots` as given, so it says nothing about whether the
    indexer named the right keys; that is the indexer's own test. And in
    `global_keys` mode a kernel writes only `kv_len` entries and leaves the
    rest of the row as it found it, so a comparison stops at `kv_len`.
    """
    assert row > 0, f"`row` is the width of the table, got {row}"
    tokens = slots.shape[0]
    live = slots.long() >= 0
    nswa = torch.where(live, swa_lens.long(), 0)
    assert (topk_slots is not None) == (ratio > 0), (
        "a compress `ratio` and the `topk_slots` it draws on go together, so "
        "one without the other silently loses a layer's compressed keys"
    )
    if topk_slots is None:
        ntopk = torch.zeros(tokens, dtype=torch.int64, device=slots.device)
    else:
        width = topk_slots.shape[-1]
        ntopk = torch.where(live, ((positions.long() + 1) // ratio).clamp(max=width), 0)
    kv_len = ntopk + nswa
    widest = int(nswa.max()) if tokens else 0
    assert widest <= swa_slots.shape[-1], (
        f"`swa_lens` asks for up to {widest} window slots and `swa_slots` is "
        f"{swa_slots.shape[-1]} wide"
    )
    longest = int(kv_len.max()) if tokens else 0
    assert longest <= row, f"a row of {row} does not hold {longest} keys"
    table = torch.full(
        (tokens, row), KEY_ABSENT, dtype=torch.int64, device=slots.device
    )
    for t in range(tokens):
        taken = int(ntopk[t]), int(nswa[t])
        groups = []
        if taken[0]:
            # taken[0] > 0 means ntopk > 0, which only happens when topk_slots is given
            assert topk_slots is not None
            compressed = topk_slots[t, : taken[0]].long()
            assert int(compressed.max()) < KEY_COMPRESSED - 1, (
                f"slot {int(compressed.max())} tags to 0xFFFFFFFF, which the "
                f"kernels read as absent"
            )
            groups.append(
                torch.where(
                    compressed < 0,
                    torch.full_like(compressed, KEY_ABSENT),
                    compressed | KEY_COMPRESSED,
                )
            )
        if taken[1]:
            window = swa_slots[t, : taken[1]].long()
            assert int(window.min()) >= 0, (
                f"a window key inside `swa_lens` is a real slot, got the "
                f"negative {int(window.min())}"
            )
            groups.append(window)
        if groups:
            table[t, : sum(taken)] = torch.cat(groups)
    return table.to(torch.int32), kv_len


# ---------------------------------------------------------------- layers
def ordered_sum(
    terms: torch.Tensor,
    dim: int = -1,
    order: Sequence[int] | None = None,
    round_to: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """`terms` summed along `dim` one term at a time, in `order` (every index
    in turn by default), each running total -- the first term included -- put
    through `round_to` if given.

    Float32 addition does not associate, so the order is part of what a kernel
    computes, not a detail of how: a router sums its K parts in part order, a
    token its experts in top-k order, an all-reduce its partials in rank
    order. Which one applies is the caller's kernel's choice, hence the
    argument.
    """
    terms = terms.double()
    count = terms.shape[dim]
    order = list(range(count)) if order is None else list(order)
    # A reordering, not a selection: an order that drops a term or names one
    # twice would still return a well-formed total, and a reference that
    # quietly answers the wrong question is worse than one that stops.
    assert sorted(order) == list(range(count)), (
        f"`order` is a permutation of the {count} terms along dim {dim}, got {order}"
    )
    total = None
    for i in order:
        term = terms.select(dim, i)
        total = term if total is None else total + term
        if round_to is not None:
            total = round_to(total)
    assert total is not None, "`order` names at least one term"
    return total


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None = None, eps: float = 0.0
) -> torch.Tensor:
    """`x` [..., H] over the root mean square of its own row, times `weight`
    if given: `x * rsqrt(mean(x^2) + eps)`.

    Mean of the squares, not sum: `eps` sits next to a quantity that does not
    grow with H, which is why the same `eps` means the same thing at every
    hidden size.

    Written out rather than calling `F.rms_norm`, which the layers under test
    call themselves: a yardstick that shares a helper with the thing it
    measures cancels that helper's bugs instead of catching them.
    """
    x = x.double()
    normed = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return normed if weight is None else normed * weight.double()


def sinkhorn(logits: torch.Tensor, eps: float, repeat: int) -> torch.Tensor:
    """`logits` [..., M, M] softmaxed along its rows, then pushed toward
    doubly stochastic: columns once, then rows and columns `repeat - 1` more
    times, `eps` added to the softmax output and to every denominator.

    `eps` in the denominators is part of the definition, not a guard: it
    leaves the result near doubly stochastic rather than exactly so, and a
    kernel that dropped it would converge somewhere else.
    """
    # `range(repeat - 1)` is empty for 0 and for every negative value, so
    # without this a caller asking for no passes at all silently gets one.
    assert repeat >= 1, (
        f"`repeat` counts column passes, so it is at least 1, got {repeat}"
    )
    comb = torch.softmax(logits.double(), dim=-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return comb


def mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
) -> torch.Tensor:
    """The mHC post fold: a sublayer's output `x` [T, H] folded into the
    residual streams `residual` [T, M, H], stream j becoming
    `sum_i comb[t, i, j] r[t, i] + post[t, j] x[t]`.

    `post_mix` is [T, M] and `comb_mix` [T, M, M]: the mixes the *previous*
    seam handed out, which is what makes the seam delayed. They are also the
    shapes `mhc_mixes` publishes, so one seam's output feeds the next with
    nothing reshaped in between.
    """
    residual, x = residual.double(), x.double()
    m = residual.shape[-2]
    assert post_mix.shape[-1] == m and tuple(comb_mix.shape[-2:]) == (m, m), (
        f"`residual` carries {m} streams, so `post_mix` is [..., {m}] and "
        f"`comb_mix` [..., {m}, {m}], got {tuple(post_mix.shape)} and "
        f"{tuple(comb_mix.shape)}"
    )
    mixed = torch.einsum("...ij,...ih->...jh", comb_mix.double(), residual)
    return mixed + post_mix.double().unsqueeze(-1) * x.unsqueeze(-2)


def mhc_collapse(residual: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """The streams `residual` [T, M, H] collapsed to the one input a sublayer
    sees, [T, H], by the pre mix [T, M]: `sum_i pre[t, i] r[t, i]`."""
    m = residual.shape[-2]
    # A `pre_mix` of [..., 1] -- squeezed, or built for M = 1 -- broadcasts
    # over every stream and returns `pre * sum_i r_i`: the right shape, the
    # wrong function. Other wrong widths fail the broadcast on their own.
    assert pre_mix.shape[-1] == m, (
        f"`residual` carries {m} streams, so `pre_mix` is [..., {m}], got "
        f"{tuple(pre_mix.shape)}"
    )
    return (pre_mix.double().unsqueeze(-1) * residual.double()).sum(-2)


class Mixes(NamedTuple):
    """One seam's three mix tensors, which the next seam consumes.

    Named rather than positional because `pre` and `post` are both [T, M]: a
    swap between them would land in a slot of the right shape, fold or
    collapse with the wrong mix, and agree with itself ever after. A tuple of
    three tensors cannot be checked by any assertion inside the functions that
    take it, so the names carry the check instead.
    """

    pre: torch.Tensor  # [T, M], collapses the streams to a sublayer input
    post: torch.Tensor  # [T, M], weights the sublayer output back in
    comb: torch.Tensor  # [T, M, M], mixes the streams among themselves


def mhc_mixes(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    rms_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_mult: float,
    sinkhorn_repeat: int,
) -> Mixes:
    """The mixes a seam hands the next one, read off the folded residual
    `residual` [T, M, H] by the gate projection `fn` [M (M + 2), M H] of the
    flattened streams, scaled by their own RMS.

    The projection's `M (M + 2)` rows split three ways: pre, post, then the
    M x M comb. Each row group takes its own entry of `hc_scale` and its own
    slice of `hc_base`. -> `Mixes`.

    The pre mix has `pre_eps` added rather than multiplied, so no stream can
    be switched off entirely. The post mix is a sigmoid times `post_mult`, so
    it is bounded. The comb mix goes through `sinkhorn`.

    Provenance, the exception the module docstring names: this block is
    transcribed from `mhc_pre_delayed_torch` in
    `vllm/model_executor/kernels/mhc/torch.py`, because a row-group layout has
    no independent derivation. The cost is that a misreading of the
    architecture there is inherited here, and no test can see it. What it does
    not cost: the kernel T2 measures (`deepseek_v41/amd/mono/stages/seam.py`)
    is separate code, and the arithmetic -- `rms_norm`, the `mhc_post` einsum,
    `sinkhorn` -- is checked on its own terms.

    The RMS rescale comes after the projection, as in `torch.py`. The
    projection is linear, so either order gives the same answer.
    """
    m = residual.shape[-2]
    rows = m * (m + 2)
    assert fn.shape[0] == rows, (
        f"the gate projection has M (M + 2) = {rows} rows for {m} streams, "
        f"got {fn.shape[0]}"
    )
    assert hc_scale.numel() == 3 and hc_base.numel() == rows, (
        f"one `hc_scale` per row group and one `hc_base` per row: 3 and "
        f"{rows}, got {hc_scale.numel()} and {hc_base.numel()}"
    )
    flat = residual.double().flatten(-2)
    scale, base = hc_scale.double(), hc_base.double()
    mixes = (flat @ fn.double().t()) * torch.rsqrt(
        flat.square().mean(-1, keepdim=True) + rms_eps
    )
    pre = torch.sigmoid(mixes[..., :m] * scale[0] + base[:m]) + pre_eps
    post = torch.sigmoid(mixes[..., m : 2 * m] * scale[1] + base[m : 2 * m]) * post_mult
    comb = mixes[..., 2 * m :].unflatten(-1, (m, m)) * scale[2] + base[2 * m :].view(
        m, m
    )
    return Mixes(pre, post, sinkhorn(comb, sinkhorn_eps, sinkhorn_repeat))


def mhc_delayed_seam(
    x: torch.Tensor,
    residual: torch.Tensor,
    mixes: Mixes,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor | None = None,
    *,
    norm_eps: float,
    rms_eps: float,
    pre_eps: float,
    sinkhorn_eps: float,
    post_mult: float,
    sinkhorn_repeat: int,
) -> tuple[torch.Tensor, torch.Tensor, Mixes]:
    """One delayed mHC seam, in four steps:

    1. fold `x` into the residual with the mixes the previous seam left
       (`mhc_post`);
    2. collapse the folded streams with the pre mix it also left
       (`mhc_collapse`);
    3. normalize that into the next sublayer's input, if `norm_weight` is
       given;
    4. read this seam's own mixes off the same folded residual.

    -> (residual [T, M, H], layer input [T, H], this seam's `Mixes`).

    Delayed means a seam does not apply the mixes it computes. It applies the
    previous seam's and publishes its own, so the projection reading the
    residual need not finish before the sublayer input leaves. Chaining is
    therefore `_, y, mixes = seam(x, residual, mixes, ...)` with the mixes
    going straight back in, which is why they travel as one named value and
    not as three positions that could be rotated.

    `norm_weight` of None means no normalization, not an unweighted RMSNorm.
    `_apply_mhc_norm` (`vllm/model_executor/layers/mhc.py`) returns the
    collapsed residual untouched when it has no weight, because the unfused
    path normalizes in a separate layer. Normalizing anyway would fail a
    correct kernel.
    """
    folded = mhc_post(x, residual, mixes.post, mixes.comb)
    collapsed = mhc_collapse(folded, mixes.pre)
    layer_input = (
        collapsed if norm_weight is None else rms_norm(collapsed, norm_weight, norm_eps)
    )
    return (
        folded,
        layer_input,
        mhc_mixes(
            folded,
            fn,
            hc_scale,
            hc_base,
            rms_eps=rms_eps,
            pre_eps=pre_eps,
            sinkhorn_eps=sinkhorn_eps,
            post_mult=post_mult,
            sinkhorn_repeat=sinkhorn_repeat,
        ),
    )


def rope_pairs(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    """GPT-J rotary embedding of `x` [..., 2 P] with `cos` and `sin`
    [..., P]: the pair `(e, o)` becomes `(e cos - o sin, e sin + o cos)`, or
    `(e cos + o sin, o cos - e sin)` if `inverse`.

    Adjacent pairs, not split halves: dimensions `2 p` and `2 p + 1` rotate
    together. A model whose tables are laid out for the split-half convention
    rotates `(x[p], x[P + p])` instead and is a different function, not the
    same one in a different order.

    Each pair is a plane rotation. So the inverse is the transpose, the round
    trip is exact to float64 round-off, and a pair's norm survives because
    `cos ** 2 + sin ** 2` is one -- none of which is assumed here.
    """
    pairs = cos.shape[-1]
    assert x.shape[-1] == 2 * pairs, (
        f"`cos` holds {pairs} pairs, so `x` holds {2 * pairs} values, got {x.shape[-1]}"
    )
    x, cos, sin = x.double(), cos.double(), sin.double()
    even, odd = x[..., 0::2], x[..., 1::2]
    if inverse:
        rotated = (even * cos + odd * sin, odd * cos - even * sin)
    else:
        rotated = (even * cos - odd * sin, even * sin + odd * cos)
    return torch.stack(rotated, -1).flatten(-2)


# A base-2 softmax is the same function as a base-e one, since the factor
# cancels between numerator and denominator. Kernels take it that way because
# exp2 is one instruction and exp is a sequence ending in one.
LOG2E = math.log2(math.e)


def mla_decode(
    q: torch.Tensor,
    keys: torch.Tensor,
    scale: float,
    sink: torch.Tensor | None = None,
    chunks: Sequence[int] | None = None,
    order: Sequence[int] | None = None,
    p_round_to: Callable[[torch.Tensor], torch.Tensor] | None = None,
    round_partial: Callable[[torch.Tensor], torch.Tensor] | None = None,
    round_to: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """One token's MLA decode: queries `q` [H, D] against the latent KV
    records `keys` [K, D], which are their own values, scores `scale q . k`
    softmaxed over the keys. -> [H, D].

    `scale` is in natural units (`D ** -0.5` as a rule). The log2(e) that
    turns the exponential into an exp2 is part of how the softmax is taken, so
    it is applied here rather than asked of the caller.

    `sink` [H] is a per-head logit, in those same units, that joins the
    denominator with no value of its own. A head can then put weight on
    nothing and shrink its output, instead of being forced to average
    something; the weights over the keys sum to less than one.

    `chunks` gives the key counts of the flash-decoding partials. Each is
    exponentiated against its own maximum, then rescaled to the final one as
    it is combined, in `order`, after the sink term.

    The three roundings are separate because a kernel's are. `p_round_to`
    rounds a chunk's softmax weights where they become the PV product's
    operand, and only there: the denominator keeps the exact weights.
    `round_partial` rounds each chunk's PV partial where a kernel writes it
    out, before the rescale that merges it. `round_to` rounds the running
    numerator and denominator after the sink seed and after every chunk, which
    is `ordered_sum`'s convention.

    DSv4.1's combine (`deepseek_v41/.../back.py::stage_combine`) is the second
    alone: the PV partial is stored bf16, the `(max, sum)` pair fp32, and
    nothing narrows the accumulators in between. DSv4-Pro's `split_chunk`
    (`deepseek_v4/.../back.py`) asks for the first two, both bf16: it sums its
    denominator from the unrounded fp32 `p`, then converts that same `p` to
    bf16 for the PV MFMA's B operand alone. That asymmetry is why `p_round_to`
    stops short of the denominator. One hook over both would claim a rounding
    the kernel does not do, and no tolerance recovers it, because the two are
    divided by each other.

    `p_round_to` is elementwise: no shared exponent, no 2^k factor, no block
    scale. Its weights lie in (0, 1] with the chunk's own argmax at exactly
    1.0, so a rounding never saturates at the top. It can still underflow at
    the bottom, since a key far enough below its chunk's maximum gives a
    weight a narrow format flushes to zero, and a caller gets that because the
    kernel's own fp32 `p` does the same.

    Only `round_to` makes `order` matter. The float64 combine is associative,
    so every order agrees to round-off, which is what makes flash decoding
    sound. Rounding each partial once, before any of them are added, leaves
    that alone: the terms are the same whatever order they are summed in. It
    takes a rounding *between* the adds to make the order part of the answer.

    `chunks` is the other way round, since both `p_round_to` and
    `round_partial` make it matter. For `round_partial` a different split is a
    regroup: two chunks merged is one rounding where there were two. For
    `p_round_to` it is sharper, since a weight is `exp2(logit - that chunk's
    own max)`, so re-chunking multiplies every weight by
    `exp2(old max - new max)`, a power of two only when the two maxima differ
    by an integer, and a binade-relative rounding does not commute with the
    general case. A caller that asks for either passes the split its kernel
    runs.
    """
    q, keys = q.double(), keys.double()
    sizes = [keys.shape[0]] if chunks is None else list(chunks)
    assert sizes and min(sizes) > 0 and sum(sizes) == keys.shape[0], (
        f"`chunks` splits all {keys.shape[0]} keys into non-empty parts, got {sizes}"
    )
    order = list(range(len(sizes))) if order is None else list(order)
    # Same reason as `ordered_sum`: a chunk left out of `order` drops from
    # the numerator and the denominator together, so the result stays a
    # finite, normalized-looking attention output and nothing complains.
    assert sorted(order) == list(range(len(sizes))), (
        f"`order` is a permutation of the {len(sizes)} chunks, got {order}"
    )
    logits = (q @ keys.t()) * (scale * LOG2E)
    parts = logits.split(sizes, -1)
    values = keys.split(sizes, 0)
    maxes = torch.stack([part.amax(-1) for part in parts])
    top = maxes.amax(0)
    if sink is not None:
        top = torch.maximum(top, sink.double() * LOG2E)
        denominator = torch.exp2(sink.double() * LOG2E - top)
        if round_to is not None:
            denominator = round_to(denominator)
    else:
        denominator = torch.zeros_like(top)
    numerator = torch.zeros_like(q)
    for c in order:
        weights = torch.exp2(parts[c] - maxes[c].unsqueeze(-1))
        rescale = torch.exp2(maxes[c] - top)
        # `weights` stays exact for the denominator; `operand` is what the PV
        # product multiplies.
        operand = weights if p_round_to is None else p_round_to(weights)
        partial = operand @ values[c]
        if round_partial is not None:
            partial = round_partial(partial)
        denominator = denominator + weights.sum(-1) * rescale
        numerator = numerator + partial * rescale.unsqueeze(-1)
        if round_to is not None:
            denominator, numerator = round_to(denominator), round_to(numerator)
    return numerator / denominator.unsqueeze(-1)


def moe_route(
    logits: torch.Tensor,
    bias: torch.Tensor | None = None,
    topk: int = 1,
    renormalize: bool = True,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """VLLM's `topk_hash_softplus_sqrt` route, without the hash: score every
    expert with `sqrt_softplus_score`, pick the `topk` highest of the scores
    plus `bias`, and weight each pick by its score *without* the bias --
    renormalized to sum to one if `renormalize`, then times `scale`.
    -> (ids [T, topk] int64, weights [T, topk]).

    The bias picks the experts and then steps out of the arithmetic, so it can
    be tuned for load balance without moving the output. Ties go to the lower
    expert id. That has to be defined rather than left to a sort, because
    `bias` is shared across tokens and two experts can draw exactly.

    Not modelled here, so not defined here: the hash route
    (`hash_indices_table`), the vision bias and sentinel (`bias_vl`,
    `image_sentinel_lo`), padded rows (`is_padding`), and `division_eps` /
    `multiplier`. A model that sets any of them needs its own definition --
    this one would quietly measure a different function.
    """
    assert 1 <= topk <= logits.shape[-1], (
        f"`topk` is at most the {logits.shape[-1]} experts, got {topk}"
    )
    scores = sqrt_softplus_score(logits)
    choice = scores if bias is None else scores + bias.double()
    ids = torch.argsort(choice, dim=-1, descending=True, stable=True)[..., :topk]
    weights = scores.gather(-1, ids)
    if renormalize:
        # The kernel divides by 1 when the picked scores are all zero
        # (topk_softplus_sqrt_kernels.cuh:475), which a padded row or a
        # softplus underflow reaches. Dividing by the sum instead gives NaN,
        # and the T2 comparison then reports a NaN rather than the routing
        # difference it actually found.
        total = weights.sum(-1, keepdim=True)
        weights = weights / torch.where(total > 0, total, torch.ones_like(total))
    return ids, weights * scale


def swiglu_clamp(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """VLLM's `silu_and_mul_with_clamp`: `silu(min(gate, limit)) *
    clamp(up, -limit, limit)`.

    One-sided on the gate and two-sided on the up: silu is bounded below
    already, so only the gate's upper tail needs capping, and the cap is on
    the gate before the silu rather than on the product after it.

    Fixed at the op's `alpha = 1, beta = 0` (activation.py passes those), so
    `silu` is `g sigmoid(g)` and the up projection is not offset. A model on
    a different alpha -- gpt-oss uses 1.702 -- needs its own definition.
    """
    gate = gate.double().clamp(max=limit)
    return gate * torch.sigmoid(gate) * up.double().clamp(-limit, limit)


def moe_expert(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """One expert on `x` [..., H]: the gate and up projections [I, H], a
    clamped SwiGLU between them, then the down projection [H, I].

    Gate and up are separate arguments because the layout that interleaves
    them is a storage decision (`unshuffle_weight`), not part of the math.
    """
    x = x.double()
    hidden = swiglu_clamp(
        x @ gate_weight.double().t(), x @ up_weight.double().t(), limit
    )
    return hidden @ down_weight.double().t()


def moe_combine(
    outputs: torch.Tensor,
    weights: torch.Tensor,
    order: Sequence[int] | None = None,
    round_to: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """A token's expert outputs [T, topk, H], each scaled by its routing
    weight [T, topk] and summed in `order`. The default is the top-k order the
    route returned, which is the order a kernel accumulates in.

    `round_to` is applied to every running total (`ordered_sum`), which is how
    a kernel keeping its accumulator in bf16 is described.
    """
    terms = outputs.double() * weights.double().unsqueeze(-1)
    return ordered_sum(terms, dim=-2, order=order, round_to=round_to)
