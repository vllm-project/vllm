# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared expert's SiluAndMul and its down projection's input quant in one
kernel.

`silu_quant(gate_up)` returns what `act_and_mul` followed by
`per_token_group_quant_fp8_packed_for_deepgemm` (UE8M0) makes of
`gate_up [tokens, 2 * inter]`: the FP8 codes `[tokens, inter]` and the packed
scale words (`[tokens, inter / 512]`, stride `(1, tokens rounded up to 4)`),
bit for bit. The activation is computed as `act_and_mul` does: BF16 silu
(`expf`, IEEE divide), then the BF16 product with `up + 0`.

One CTA per row of the scale layout (rows past `tokens` write zero scale
bytes, as the stock quant does), one warp per 128-value group, four values per
thread.
"""

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from .cutedsl.host import stream
from .cutedsl.primitives import (
    add_rn,
    div_rn,
    float_bits,
    load_words,
    pack_fp8,
    store_words,
    unpack_bf16,
    warp_max_abs,
)
from .gemv import GROUP, _round_bf16, _ue8m0_scale
from .oneshot import _store_u8

MAX_INTER = 4096


def supported(gate_up: torch.Tensor) -> bool:
    inter = gate_up.shape[-1] // 2
    return (
        gate_up.dim() == 2
        and gate_up.dtype == torch.bfloat16
        and gate_up.is_contiguous()
        and gate_up.data_ptr() % 16 == 0
        and inter % GROUP == 0
        and inter <= MAX_INTER
    )


class _Kernel:
    def __init__(self, inter: int):
        self.inter = inter

    @cute.jit
    def __call__(
        self, gate_up: Int64, codes: Int64, scales: Int64, tokens: Int32,
        mn: Int32, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(gate_up, codes, scales, tokens, mn).launch(
            grid=(mn, 1, 1), block=(self.inter // 4, 1, 1), stream=st, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self, gate_up: Int64, codes: Int64, scales: Int64, tokens: Int32, mn: Int32
    ):
        inter = self.inter
        groups = inter // GROUP
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        group = tid // 32
        byte = scales + (Int64(group // 4) * Int64(mn) + Int64(row)) * 4 + group % 4
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if row < tokens:
            base = gate_up + (Int64(row) * (2 * inter) + tid * 4) * 2
            gates = load_words(base, count=2, mutable=True)
            ups = load_words(base + inter * 2, count=2, mutable=True)
            values = []
            for i in cutlass.range_constexpr(2):
                for gate, up in zip(unpack_bf16(gates[i]), unpack_bf16(ups[i])):
                    silu = div_rn(
                        gate, Float32(1.0) + cute.math.exp(-gate, fastmath=False)
                    )
                    product = _round_bf16(silu) * add_rn(up, Float32(0.0))
                    values.append(_round_bf16(product))
            amax = Float32(0.0)
            for v in values:
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            scale, inverse = _ue8m0_scale(warp_max_abs(amax))
            word = pack_fp8(tuple(v * inverse for v in values))
            store_words(codes + Int64(row) * inter + tid * 4, (word,))
            if tid % 32 == 0:
                _store_u8(byte, Uint32(float_bits(scale)) >> Uint32(23))
        elif tid % 32 == 0:
            _store_u8(byte, Uint32(0))
        # The last word's bytes past the groups are zero, as the stock quant
        # leaves them.
        for pad in cutlass.range_constexpr(groups % 4 or 4, 4):
            if tid == (groups - 1) * 32:
                _store_u8(byte + (pad - (groups - 1) % 4), Uint32(0))


_compiled: dict[int, Any] = {}


def silu_quant(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 codes and DeepGEMM's packed UE8M0 scales of `SiluAndMul(gate_up)`
    (see the module docstring); `gate_up` must be `supported`."""
    tokens, width = gate_up.shape
    inter = width // 2
    mn = (tokens + 3) // 4 * 4
    device = gate_up.device
    codes = torch.empty(tokens, inter, dtype=torch.float8_e4m3fn, device=device)
    packs = (inter // GROUP + 3) // 4
    scales = torch.empty(packs * mn, dtype=torch.int32, device=device)
    args = (
        Int64(gate_up.data_ptr()),
        Int64(codes.data_ptr()),
        Int64(scales.data_ptr()),
        Int32(tokens),
        Int32(mn),
        stream(device),
    )
    compiled = _compiled.get(inter)
    if compiled is None:
        compiled = _compiled[inter] = cute.compile(_Kernel(inter), *args)
    compiled(*args)
    return codes, scales.as_strided((tokens, packs), (1, mn))
