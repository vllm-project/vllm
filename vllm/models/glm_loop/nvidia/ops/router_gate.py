# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE router gate ahead of the one-kernel routed experts (`MegaMx`) at
1-4 decode tokens.

`ll_bf16_gemm`'s dot-product kernel with its PDL staging changed, not its
arithmetic: the dependents launch at entry, so `MegaMx`'s launch and prologue
(barriers, TMEM, zeroed token tiles) run under the gate instead of after it,
and the gate's weight stripes are loaded before its PDL wait. `MegaMx` reads
the step's logits and activations only after its own PDL wait, which returns
once this grid has completed. The kernel asks for the SM's whole shared-memory
carve-out, as `MegaMx` needs it: an SM runs kernels of one shared-memory
configuration at a time, so `MegaMx` could not start under a gate with the
default one. Each thread accumulates the same products in the same order and
the reductions are the stock kernel's, so the logits are bit-identical to
`ll_bf16_gemm`'s.
"""

from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch

from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
from vllm.model_executor.kernels.linear.cute_dsl._ll_bf16_dotprod import LLBf16Dotprod
from vllm.model_executor.kernels.linear.cute_dsl._ll_router_common import use_pdl

from .cutedsl.host import prepare_shared_carveout, stream, to_cute

MAX_TOKENS = 4
# Weight stripes a thread holds in registers across the PDL wait.
_MAX_TILES = 8


class _EarlyGate(LLBf16Dotprod):
    """`LLBf16Dotprod` for K a multiple of `8 * bs`: every weight stripe is
    loaded before the PDL wait and the dependents launch at entry."""

    def __init__(self, k: int, bs: int):
        super().__init__(k, bs=bs, use_pdl=True, prefetch_pdl_weights=True)
        assert self.k_main_elems == k and 0 < self.main_tiles <= _MAX_TILES
        assert self.main_prefetch_tiles == self.main_tiles

    @cute.kernel
    def kernel(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gC: cute.Tensor,
        M: cutlass.Constexpr,
        main_vec_width: cutlass.Constexpr,
        tail_vec_width: cutlass.Constexpr,
        bs: cutlass.Constexpr,
        num_warps: cutlass.Constexpr,
        k_main_elems: cutlass.Constexpr,
        k_tail_elems: cutlass.Constexpr,
        k_done_all: cutlass.Constexpr,
        ks_full: cutlass.Constexpr,
        ks_part: cutlass.Constexpr,
        k_scalar_full: cutlass.Constexpr,
        k_part_offset: cutlass.Constexpr,
        main_tiles: cutlass.Constexpr,
        tail_tiles: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        n_idx, _, _ = cute.arch.block_idx()
        wid = cute.arch.warp_idx()

        # The routed-expert kernel reads nothing of this step before its own
        # PDL wait, which returns when this grid has completed.
        cute.arch.griddepcontrol_launch_dependents()

        acc = cute.make_rmem_tensor((M,), cutlass.Float32)
        acc.fill(0.0)

        gA_main = self._make_k_slice(gA, 0, k_main_elems)
        gB_main = self._make_k_slice(gB, 0, k_main_elems)
        gA_vec = cute.logical_divide(gA_main, (None, main_vec_width))
        gB_vec = cute.logical_divide(gB_main, (None, main_vec_width))
        tA, tB = self._make_thread_vector_slice(gA_vec, gB_vec, tidx, n_idx, bs)
        prefetch_tiles: cutlass.Constexpr = self.main_prefetch_tiles
        prefetched_b = cute.make_rmem_tensor(
            cute.make_layout(
                (prefetch_tiles, main_vec_width), stride=(main_vec_width, 1)
            ),
            cutlass.BFloat16,
        )
        for tile in cutlass.range_constexpr(prefetch_tiles):
            cute.autovec_copy(tB[None, tile], prefetched_b[tile, None])

        cute.arch.griddepcontrol_wait()

        self._vector_dotprod_prefetched(
            acc, tA, tB, prefetched_b, M, main_tiles, prefetch_tiles
        )

        for m in cutlass.range_constexpr(M):
            acc[m] = cute.arch.warp_reduction_sum(acc[m])

        smem_red_layout = cute.make_layout((M, num_warps), stride=(num_warps, 1))
        smem = cutlass.utils.SmemAllocator()
        sm = smem.allocate_tensor(cutlass.Float32, smem_red_layout, byte_alignment=16)
        with cute.arch.elect_one():
            for m in cutlass.range_constexpr(M):
                sm[m, wid] = acc[m]

        cute.arch.sync_threads()
        if tidx == 0:
            for m in cutlass.range_constexpr(M):
                partials = sm[m, None].load()
                gC[m, n_idx] = cutlass.Float32(
                    partials.reduce(
                        cute.ReductionOp.ADD,
                        init_val=cutlass.Float32(0.0),
                        reduction_profile=0,
                    )
                ).to(gC.element_type)


_compiled: dict[tuple[int, int, int], Callable] = {}


def _plan(tokens: int, k: int, n: int) -> int | None:
    """The stock dispatch's threads per CTA for this shape (the K stripe
    width, which fixes the summation order), or None if this kernel does not
    cover it."""
    key = ll_bf16.ll_bf16_gemm_kernel.dispatch(M=tokens, K=k, N=n)
    if key.backend != "dotprod" or k % (8 * key.bs) or k // (8 * key.bs) > _MAX_TILES:
        return None
    return key.bs


def supported(gate: torch.nn.Module, x: torch.Tensor) -> bool:
    """Whether `gate(x)` is the stock `ll_bf16_gemm` dot-product kernel on a
    shape this kernel reproduces bit for bit."""
    weight = getattr(gate, "weight", None)
    return (
        getattr(gate, "allow_ll_bf16_gemm", False)
        and weight is not None
        and x.dim() == 2
        and 1 <= x.shape[0] <= min(MAX_TOKENS, gate.LL_BF16_MAX_TOKENS)
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.shape[1] == weight.shape[1]
        and ll_bf16.is_available()
        and use_pdl()
        and _plan(x.shape[0], x.shape[1], weight.shape[0]) is not None
    )


def compile_gate(weight: torch.Tensor, tokens: int) -> None:
    """Compile the kernel for `tokens` (outside graph capture)."""
    n, k = weight.shape
    bs = _plan(tokens, k, n)
    assert bs is not None
    if (tokens, k, bs) in _compiled:
        return
    device = weight.device
    x = torch.zeros(tokens, k, dtype=torch.bfloat16, device=device)
    out = torch.empty(tokens, n, dtype=torch.float32, device=device)
    compiled = cute.compile(
        _EarlyGate(k, bs),
        to_cute(x, 16),
        to_cute(weight, 16),
        to_cute(out, 4),
        tokens,
        k,
        n,
        stream(device),
        options="--ptxas-options -maxrregcount=64",
    )
    # See the module docstring: `MegaMx`'s shared-memory configuration.
    index = device.index
    if index is None:
        index = torch.accelerator.current_device_index()
    _compiled[tokens, k, bs] = prepare_shared_carveout(compiled, index, 100)


def warmup(gate: torch.nn.Module) -> None:
    n, k = gate.weight.shape
    for tokens in range(1, min(MAX_TOKENS, gate.LL_BF16_MAX_TOKENS) + 1):
        if _plan(tokens, k, n) is not None:
            compile_gate(gate.weight, tokens)


def logits(gate: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`gate(x)`'s FP32 router logits `[M, E]`; `supported(gate, x)` holds."""
    weight = gate.weight
    tokens, k = x.shape
    n = weight.shape[0]
    bs = _plan(tokens, k, n)
    assert bs is not None
    if (tokens, k, bs) not in _compiled:
        compile_gate(weight, tokens)
    out = torch.empty(tokens, n, dtype=torch.float32, device=x.device)
    _compiled[tokens, k, bs](
        to_cute(x, 16), to_cute(weight, 16), to_cute(out, 4), n, stream(x.device)
    )
    return out
