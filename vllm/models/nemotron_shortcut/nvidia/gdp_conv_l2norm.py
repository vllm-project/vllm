# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP prefill conv + head split + q/k L2 norm in one kernel.

For the GDP layer shape the kernels are built for (value 120 x 64, key
120 x 128 and query 40 x 128 conv channels on a rank, conv width 4, BF16), one
pass over the conv input rows of the in_proj output writes value [T, 120, 64]
and the L2-normalized key [T, 120, 128] and query [T, 40, 128] as
`causal_conv1d_fn` (SiLU) followed by `split_heads_l2norm` writes them. The
gates then run on their own (`gdp_gates`).

Not bit-identical to those kernels: SiLU is computed as `h + h * tanh(h)` with
`h = x / 2` and the hardware tanh approximation, and the L2 norm uses an
approximate rsqrt. Value, key and query are within one BF16 step of the exact
form.

One launch per call, chosen by the token count T: `direct_small` (T <= 160)
and `direct` (T <= 448) keep a warp's rows in registers; `staged` streams the
rows through a two-stage shared-memory ring filled by bulk async copies, with
L2 prefetches ahead of the streams.

The kernels read the in_proj rows at a fixed row stride (`ROW_STRIDE`, the
width of the layer's in_proj output), from a flat view starting at the conv
slice, so any column offset of the slice works. They read the incoming conv
state windows from the mixer's pool through its strides (either conv state
layout) and do not write them: a sequence's first rows can sit in two blocks
that both read its slot. A second launch then updates the windows as
`causal_conv1d_fn` does.
"""

import functools
from pathlib import Path

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

HEADS = (120, 120, 40)  # value (64 wide), key and query (128 wide) heads
CHANNELS = 120 * 64 + (120 + 40) * 128
# The in_proj row stride the kernels are built for: [gate | conv | b | a].
ROW_STRIDE = 40 * 64 + CHANNELS + 4 * 40
WIDTH = 4
STATE_LEN = WIDTH - 1

_ARCHES = {100: "100a", 103: "103a"}
_DIR = Path(__file__).parent
# (kernel, source, nvcc flags): `direct_small` is `direct` built for more
# resident blocks per SM.
_SOURCES = (
    ("direct_small", "gdp_conv_l2norm_direct", ["-DLAUNCH_MIN_BLOCKS=7"]),
    ("direct", "gdp_conv_l2norm_direct", ["-DLAUNCH_MIN_BLOCKS=6"]),
    ("staged", "gdp_conv_l2norm_staged", []),
)
_DIRECT_SMALL_MAX_T = 160
_DIRECT_MAX_T = 448
_DIRECT_ROWS = 4  # rows per warp of the direct kernels
_COLUMNS = 110  # 256-channel columns
_STAGED_WARPS = 2
_PREFETCH_STREAMS = 10
_PREFETCH_MIN_T = 4096
_TAIL_PREFETCH_ROWS = 704
_TAIL_PREFETCH_MIN_T = 2048
_HEAD_STREAMS = 22
_MAX_GRID_Y = 65535
_STATE_BLOCK = 1024


def _arch() -> str | None:
    if not current_platform.is_cuda():
        return None
    capability = current_platform.get_device_capability()
    return None if capability is None else _ARCHES.get(capability.to_int())


def supported(
    heads: tuple[int, int, int],
    head_dim: int,
    key_head_dim: int,
    kernel_size: int,
    row_width: int,
    dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> bool:
    """Whether the kernels serve a GDP layer of these shapes here: the heads,
    head widths, conv width and in_proj row width they are built for, BF16
    activations and conv state, on SM100 or SM103."""
    return (
        heads == HEADS
        and (head_dim, key_head_dim, kernel_size) == (64, 128, WIDTH)
        and row_width == ROW_STRIDE
        and dtype == state_dtype == torch.bfloat16
        and _arch() is not None
    )


@functools.lru_cache(maxsize=4096)
def plan(num_tokens: int, num_seqs: int) -> tuple[str, tuple[int, ...], tuple]:
    """(kernel, its scalar arguments, grid) of a call."""
    steps = max(num_seqs - 1, 0).bit_length()
    if num_tokens <= _DIRECT_MAX_T:
        name = "direct_small" if num_tokens <= _DIRECT_SMALL_MAX_T else "direct"
        grid_y = triton.cdiv(num_tokens, 4 * _DIRECT_ROWS)
        return name, (num_tokens, num_seqs, steps), (_COLUMNS, grid_y, 1)
    rows = 16  # rows per stream; doubled until the grid fits
    while triton.cdiv(num_tokens, rows) > _MAX_GRID_Y:
        rows *= 2
    head_streams = min(_HEAD_STREAMS, num_tokens // (2 * rows))
    grid_y = head_streams + triton.cdiv(num_tokens - 2 * rows * head_streams, rows)
    if num_tokens >= _PREFETCH_MIN_T:
        prefetch_from = 0
    elif num_tokens >= _TAIL_PREFETCH_MIN_T:
        prefetch_from = num_tokens - _TAIL_PREFETCH_ROWS
    else:
        prefetch_from = num_tokens
    scalars = (
        num_tokens,
        num_seqs,
        steps,
        rows,
        _PREFETCH_STREAMS,
        prefetch_from,
        head_streams,
    )
    return "staged", scalars, (_COLUMNS // _STAGED_WARPS, grid_y, 1)


@functools.cache
def _kernels() -> dict:
    """Each kernel's TVM-FFI entry, built by FlashInfer's JIT on first use for
    the device's architecture."""
    from flashinfer.jit.core import gen_jit_spec

    arch = _arch()
    gencode = f"-gencode=arch=compute_{arch},code=sm_{arch}"
    kernels = {}
    for name, source, flags in _SOURCES:
        spec = gen_jit_spec(
            f"gdp_conv_l2norm_{name}_sm{arch}",
            [_DIR / f"{source}_kernel.cu", _DIR / f"{source}_binding.cu"],
            extra_cuda_cflags=[gencode, *flags],
            extra_include_paths=[_DIR],
            use_fast_math=False,
        )
        kernels[name] = spec.build_and_load().run
    return kernels


@functools.cache
def _stream_api():
    """What `tvm_ffi.use_torch_stream()` uses: TVM-FFI's stream setter, the
    CUDA DLPack device type and torch's raw current stream."""
    import tvm_ffi

    return (
        tvm_ffi.core._env_set_current_stream,
        tvm_ffi.device("cuda", 0).dlpack_device_type(),
        torch._C._cuda_getCurrentRawStream,
    )


@triton.jit
def _window_position(x, s_x, window, s_pos, start, length, initial, c, mask, p, K):
    # Position p of a sequence's new conv window: its input length - K + p, or
    # its old window's position p + length (zeros without one) before it.
    src = length - K + p
    new = tl.load(x + (start + src).to(tl.int64) * s_x + c, mask=mask & (src >= 0))
    old = tl.load(
        window + (p + length) * s_pos, mask=mask & (src < 0) & initial, other=0.0
    )
    return tl.where(src < 0, old, new)


@triton.jit(do_not_specialize=["s_x", "s_slot", "s_dim", "s_pos"])
def _state_update_kernel(
    x,
    s_x,
    state,
    s_slot,
    s_dim,
    s_pos,
    slots,
    has_initial_state,
    query_start_loc,
    DIM: tl.constexpr,
    K: tl.constexpr,
    NULL_SLOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The conv window (K = 3 positions) of every non-empty sequence b on a slot
    # that is neither the null block nor the pad slot (-1). Each thread reads
    # its channels' old positions before it overwrites them.
    b = tl.program_id(0)
    slot = tl.load(slots + b).to(tl.int64)
    start = tl.load(query_start_loc + b)
    length = tl.load(query_start_loc + b + 1) - start
    if (length > 0) & (slot != NULL_SLOT) & (slot >= 0):
        initial = tl.load(has_initial_state + b) != 0
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = c < DIM
        w = state + slot * s_slot + c * s_dim
        v0 = _window_position(x, s_x, w, s_pos, start, length, initial, c, mask, 0, K)
        v1 = _window_position(x, s_x, w, s_pos, start, length, initial, c, mask, 1, K)
        v2 = _window_position(x, s_x, w, s_pos, start, length, initial, c, mask, 2, K)
        tl.store(w, v0, mask=mask)
        tl.store(w + s_pos, v1, mask=mask)
        tl.store(w + 2 * s_pos, v2, mask=mask)


def conv_l2norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(value [T, 120, 64], key [T, 120, 128], query [T, 40, 128]) of the
    conv (SiLU), head split and q/k L2 norm of `x`, with the conv state window
    of each non-empty sequence updated in `conv_state`.

    `x` is the conv slice of the in_proj rows ([T, CHANNELS], row stride
    `ROW_STRIDE`, 16-byte aligned), `weight` the [CHANNELS, 4] conv taps
    (contiguous), `conv_state` the [slots, CHANNELS, >= 3] state pool (any
    strides; positions 0..2 are the conv's), `cache_indices` the sequences'
    int32 slots, `has_initial_state` and `query_start_loc` the step's
    contiguous bool and int32 tables.
    """
    num_tokens, num_seqs = x.size(0), query_start_loc.numel() - 1
    name, scalars, grid = plan(num_tokens, num_seqs)
    cache_indices = cache_indices.contiguous()
    initial = has_initial_state.view(torch.uint8)
    value = x.new_empty((num_tokens, HEADS[0], 64))
    key = x.new_empty((num_tokens, HEADS[1], 128))
    query = x.new_empty((num_tokens, HEADS[2], 128))
    # The elements the rows span, from the slice's first one.
    rows = x.as_strided(((num_tokens - 1) * ROW_STRIDE + CHANNELS,), (1,))
    set_stream, device_type, raw_stream = _stream_api()
    index = x.device.index
    previous = set_stream(device_type, index, raw_stream(index))
    try:
        _kernels()[name](
            rows,
            weight,
            conv_state,
            cache_indices,
            initial,
            query_start_loc,
            value,
            key,
            query,
            *scalars,
            *grid,
        )
    finally:
        set_stream(device_type, index, previous)
    _state_update_kernel[(num_seqs, triton.cdiv(CHANNELS, _STATE_BLOCK))](
        x,
        x.stride(0),
        conv_state,
        *conv_state.stride(),
        cache_indices,
        initial,
        query_start_loc,
        CHANNELS,
        STATE_LEN,
        NULL_BLOCK_ID,
        _STATE_BLOCK,
    )
    return value, key, query


@functools.cache
def prepare(device_index: int) -> None:
    """Build the kernels and launch each once on the device: CUDA loads a
    kernel at its first launch, which would otherwise stall the first prefill
    step that takes it. A build error raises."""
    device = torch.device("cuda", device_index)
    weight = torch.zeros(CHANNELS, WIDTH, dtype=torch.bfloat16, device=device)
    state = torch.zeros(2, CHANNELS, STATE_LEN, dtype=weight.dtype, device=device)
    slots = torch.ones(1, dtype=torch.int32, device=device)
    has_initial_state = torch.ones(1, dtype=torch.bool, device=device)
    # One call per kernel: direct_small, direct and staged.
    for num_tokens in (1, _DIRECT_SMALL_MAX_T + 1, _DIRECT_MAX_T + 1):
        rows = torch.zeros(num_tokens, ROW_STRIDE, dtype=weight.dtype, device=device)
        query_start_loc = torch.tensor(
            [0, num_tokens], dtype=torch.int32, device=device
        )
        conv_l2norm(
            rows[:, :CHANNELS], weight, state, slots, has_initial_state, query_start_loc
        )
    torch.accelerator.synchronize(device)
