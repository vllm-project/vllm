# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import flydsl.compiler as flyc
import flydsl.expr as fx

from vllm.model_executor.layers.fused_moe.activation import MoEActivation

from .config import PALETTE_WORDS, SCALE_CODES


def _expert_rows(packed, scales, expert):
    # Widen before applying the expert stride, before any buffer descriptor
    # is built. Offsets within the resulting matrices still fit in int32.
    index64 = expert.to(fx.Int64)
    weights = fx.slice(packed, (index64, None, None))
    factors = fx.slice(scales, (index64, None, None))
    return weights, factors


def _softcap(x, beta):
    # Compute beta * tanh(x / beta) without a tanhf libcall or exp overflow.
    z = fx.absf(x) * (1.0 / beta)
    decay = fx.exp2(z * (-2.0 * math.log2(math.e)))
    capped = fx.copysign((1.0 - decay) / (1.0 + decay) * beta, x)
    # Avoid cancellation near zero, where tanh(z) rounds to z in FP32.
    return (z < 2.0**-12).select(x, capped)


def _activate_and_mul(gate, up, act):
    activation, beta, linear_beta = act
    # Match vLLM's BF16 projection rounding.
    gate = gate.to(fx.BFloat16).to(fx.Float32)
    up = up.to(fx.BFloat16).to(fx.Float32)
    if activation == MoEActivation.SITU.value:
        # SiTU uses the original gate for sigmoid and rounds only the product.
        sigmoid = 1.0 / (1.0 + fx.exp2(gate * -math.log2(math.e)))
        if linear_beta > 0:
            up = _softcap(up, linear_beta)
        return (_softcap(gate, beta) * sigmoid * up).to(fx.BFloat16)
    if activation == MoEActivation.SILU.value:
        arg = gate
    elif activation == MoEActivation.GELU_TANH.value:
        # (1 + tanh(x)) / 2 = sigmoid(2x). Avoid a device tanhf libcall.
        cube = gate * gate * gate
        arg = (gate + cube * 0.044715) * math.sqrt(8.0 / math.pi)
    else:
        raise ValueError(f"Unsupported RDNA 3 NVFP4 MoE activation: {activation}")
    value = gate / (1.0 + fx.exp2(arg * -math.log2(math.e)))
    return (value.to(fx.BFloat16).to(fx.Float32) * up).to(fx.BFloat16)


def _output_coordinates(rows, columns, threads):
    coordinates = fx.make_view(
        fx.make_int_tuple((0, 0)), fx.make_identity_layout((rows, columns))
    )
    coordinate_tiles = fx.flat_divide(coordinates, (1, threads))
    block_coordinates = fx.slice(
        coordinate_tiles, (0, None, fx.block_idx.y, fx.block_idx.x)
    )
    coordinate = block_coordinates[fx.thread_idx.x]
    return fx.get_scalar(coordinate[0]), fx.get_scalar(coordinate[1])


def _decode_e4m3_scale(b_scale_byte):
    """Decode E4M3FN scale bits into FP32, including subnormals and NaN."""
    magnitude = (b_scale_byte & 127).to(fx.Uint32)
    normal_bits = fx.Uint32(0x3C000000) + (magnitude << 20)
    subnormal = (magnitude & 7).to(fx.Float32) * (2.0**-9)
    bits = (magnitude < 8).select(subnormal.bitcast(fx.Uint32), normal_bits)
    sign = (b_scale_byte.to(fx.Uint32) & 128) << 24
    bits = (magnitude == 127).select(fx.Uint32(0x7FC00000), bits | sign)
    return bits.bitcast(fx.Float32)


def _permute(hi, lo, selector):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(hi), fx.Uint32(lo), fx.Uint32(selector))
    )


def _decode_word(word, palette):
    # Interleave the two nibble streams into selectors for four adjacent K.
    decoded = fx.make_rmem_tensor(4, fx.Uint32)
    for half in fx.range_constexpr(2):
        codes = _permute(word >> 4, word, 0x05010400 + half * 0x02020202)
        indices = codes & 0x07070707
        low = _permute(palette[1], palette[0], indices)
        signs = (codes << 4) & 0x80808080
        high = _permute(palette[3], palette[2], indices) ^ signs
        decoded[2 * half] = _permute(high, low, 0x05010400)
        decoded[2 * half + 1] = _permute(high, low, 0x07030602)
    return decoded.load().bitcast(fx.BFloat16)


def _write_palette(table, row, key, scale, factor):
    level = scale * factor
    values = fx.make_rmem_tensor(8, fx.BFloat16)
    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    for i in fx.range_constexpr(8):
        values[i] = (level * levels[i]).to(fx.BFloat16)
    pairs = values.load().bitcast(fx.Uint32)
    registers = fx.make_rmem_tensor(4, fx.Int32)
    for j in fx.range_constexpr(2):
        low = _permute(pairs[2 * j + 1], pairs[2 * j], 0x06040200)
        high = _permute(pairs[2 * j + 1], pairs[2 * j], 0x07050301)
        registers[j] = low.bitcast(fx.Int32)
        registers[j + 2] = high.bitcast(fx.Int32)
    rows = fx.flat_divide(table, (1, 1, 4))
    dest = fx.slice(rows, (0, 0, None, row, key, 0))
    fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), registers, dest)


def _tensor_cache_metadata(tensors, dynamic_dims):
    metadata = []
    for tensor, dims in zip(tensors, dynamic_dims, strict=True):
        dynamic = set(dims)
        shape = tuple(
            0 if index in dynamic else int(size)
            for index, size in enumerate(tensor.shape)
        )
        metadata.append((tensor.device, tensor.dtype, shape, tensor.stride()))
    return tuple(metadata)


def _cached_launch(
    cache,
    launcher,
    tensors,
    dynamic_dims,
    constexpr_args,
    stream,
):
    """Dispatch a FlyDSL launcher with a shape-independent compiled callable.

    Runtime dimensions are read from tensor shapes inside the kernels. The
    Python callable is keyed only by static compile-time configuration, tensor
    device/dtype/strides and static tensor shape dims, so varying token, route
    and workspace counts reuse one compiled artifact and skip Python tracing.
    """
    key = (
        tuple(constexpr_args),
        _tensor_cache_metadata(tensors, dynamic_dims),
    )
    compiled = cache.get(key)
    if compiled is not None:
        compiled(*tensors, *constexpr_args, stream)
        return
    args = []
    for tensor, dims in zip(tensors, dynamic_dims, strict=True):
        arg = flyc.from_torch_tensor(tensor, use_32bit_stride=True)
        if dims:
            arg.mark_shape_dynamic(list(dims))
        args.append(arg)
    args.extend(constexpr_args)
    args.append(stream)
    compiled = flyc.compile(launcher, *args)
    if compiled is not None:
        cache[key] = compiled


@flyc.kernel
def _palette_impl(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
):
    # Short direct batches own one bank per route, including duplicate IDs.
    banks = fx.get_scalar(table.shape[0]) // 2
    bank = fx.block_idx.x % banks
    expert = bank
    # A local schedule can have fewer routes than experts while using the
    # expert-banked table; do not read routing past its end when banks == E.
    if banks < E:
        expert = routing[bank]
    valid = (expert >= 0) & (expert < E)
    if fx.const_expr(USE_COUNTS):
        valid = routing[bank] > 0
    if valid:
        key = fx.thread_idx.x
        factor = (fx.block_idx.x < banks).select(g1[expert], g2[expert])
        _write_palette(table, fx.block_idx.x, key, _decode_e4m3_scale(key), factor)


@flyc.jit
def _palette_launcher(
    g1: fx.Tensor,
    g2: fx.Tensor,
    table: fx.Tensor,
    routing: fx.Tensor,
    E: fx.Constexpr,
    USE_COUNTS: fx.Constexpr,
    stream: fx.Stream,
):
    banks = fx.get_scalar(table.shape[0]) // 2
    _palette_impl(g1, g2, table, routing, E, USE_COUNTS).launch(
        grid=(2 * banks, 1, 1), block=(SCALE_CODES, 1, 1), stream=stream
    )


_COMPILED_PALETTE = {}


def _launch_palette_impl(
    g1,
    g2,
    table,
    routing,
    E,
    USE_COUNTS,
    stream,
):
    _cached_launch(
        _COMPILED_PALETTE,
        _palette_launcher,
        (g1, g2, table, routing),
        ((), (), (0,), (0,)),
        (E, USE_COUNTS),
        stream,
    )


def _lookup_palette(rows, load, bank, code):
    key = fx.Int32(code) & 255
    source = fx.slice(rows, (0, 0, None, bank, key, 0))
    entry = fx.make_rmem_tensor(PALETTE_WORDS, fx.Int32)
    fx.copy(load, source, entry)
    return entry.load().bitcast(fx.Uint32)
