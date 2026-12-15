# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-launch CDNA3 configs for the shared GDN prefill kernels."""

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import WarmupChoices
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.triton_utils import triton
from vllm.utils.platform_utils import num_compute_units

from .chunk_delta_h import chunk_gated_delta_rule_fwd_kernel_h_blockdim64
from .chunk_o import chunk_fwd_kernel_o
from .chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd_kernel
from .utils import FLA_CHUNK_SIZE
from .wy_fast import recompute_w_u_fwd_kernel


def _untuned(kernel: Any) -> Any:
    # Shared kernels are heuristics(autotune(jit)); keep the heuristics only.
    return triton.heuristics(kernel.values)(kernel.fn.fn)


_FWD_O_CDNA3 = (
    triton.Config(
        {"BK": 64, "BV": 64, "matrix_instr_nonkdim": 16, "waves_per_eu": 2},
        num_warps=4,
        num_stages=1,
    ),
    triton.Config(
        {"BK": 64, "BV": 128, "matrix_instr_nonkdim": 16, "waves_per_eu": 2},
        num_warps=4,
        num_stages=1,
    ),
)


def _fwd_o_cdna3_config(V: int, chunk_heads: int, device: int) -> triton.Config:
    small, large = _FWD_O_CDNA3
    programs = triton.cdiv(V, large.kwargs["BV"]) * chunk_heads
    return small if programs < num_compute_units(device) else large


def _chunk_fwd_o_warmup_inputs(
    *, dtype: torch.dtype, H: int, Hg: int, K: int, V: int, BT: int = FLA_CHUNK_SIZE
) -> dict[str, Any]:
    # Straddles the threshold in _fwd_o_cdna3_config so both configs are compiled.
    num_batch_heads: Any = WarmupChoices(1, num_compute_units(0))
    return dict(
        q=TritonWarmupTensor(dtype, shape=(1, BT, Hg, K)),
        k=TritonWarmupTensor(dtype, shape=(1, BT, Hg, K)),
        v=TritonWarmupTensor(dtype, shape=(1, BT, H, V)),
        h=TritonWarmupTensor(dtype, shape=(1, 1, H, V, K)),
        g=TritonWarmupTensor(torch.float32, shape=(1, BT, H)),
        o=TritonWarmupTensor(dtype, shape=(1, BT, H, V)),
        cu_seqlens=TritonWarmupTensor(torch.int32, shape=(2,)),
        chunk_indices=TritonWarmupTensor(torch.int32, shape=(1, 2)),
        scale=K**-0.5,
        T=BT,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        num_chunks=1,
        num_batch_heads=num_batch_heads,
        device=0,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_untuned(chunk_fwd_kernel_o),
    warmup_inputs=_chunk_fwd_o_warmup_inputs,
)
def chunk_fwd_o_cdna3(
    q: Any,
    k: Any,
    v: Any,
    h: Any,
    g: Any,
    o: Any,
    cu_seqlens: Any,
    chunk_indices: Any,
    scale: float,
    T: int,
    H: int,
    Hg: int,
    K: int,
    V: int,
    BT: int,
    num_chunks: int,
    num_batch_heads: int,
    device: int,
) -> DispatchSpec:
    launch = _fwd_o_cdna3_config(V, num_chunks * num_batch_heads, device).all_kwargs()

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), num_chunks, num_batch_heads)

    return grid, dict(T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, **launch), o


_KKT_CDNA3 = (
    triton.Config(
        {"BK": 32, "matrix_instr_nonkdim": 16, "waves_per_eu": 0},
        num_warps=4,
        num_stages=2,
    ),
    triton.Config(
        {"BK": 128, "matrix_instr_nonkdim": 16, "waves_per_eu": 0},
        num_warps=4,
        num_stages=1,
    ),
)


def _kkt_cdna3_config(tokens_heads: int) -> triton.Config:
    small, large = _KKT_CDNA3
    return small if tokens_heads <= 65536 else large


def _chunk_kkt_warmup_inputs(
    *,
    dtype: torch.dtype,
    H: int,
    Hg: int,
    K: int,
    BT: int = FLA_CHUNK_SIZE,
    output_dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    # Straddles the threshold in _kkt_cdna3_config so both configs are compiled.
    tokens_heads: Any = WarmupChoices(1, 65537)
    return dict(
        k=TritonWarmupTensor(dtype, shape=(1, BT, Hg, K)),
        g=TritonWarmupTensor(torch.float32, shape=(1, BT, H)),
        beta=TritonWarmupTensor(dtype, shape=(1, BT, H)),
        A=TritonWarmupTensor(output_dtype, shape=(1, BT, H, BT)),
        cu_seqlens=TritonWarmupTensor(torch.int32, shape=(2,)),
        chunk_indices=TritonWarmupTensor(torch.int32, shape=(1, 2)),
        T=BT,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        num_chunks=1,
        num_batch_heads=H,
        tokens_heads=tokens_heads,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_untuned(chunk_scaled_dot_kkt_fwd_kernel),
    warmup_inputs=_chunk_kkt_warmup_inputs,
)
def chunk_scaled_dot_kkt_fwd_cdna3(
    k: Any,
    g: Any,
    beta: Any,
    A: Any,
    cu_seqlens: Any,
    chunk_indices: Any,
    T: int,
    H: int,
    Hg: int,
    K: int,
    BT: int,
    num_chunks: int,
    num_batch_heads: int,
    tokens_heads: int,
) -> DispatchSpec:
    launch = _kkt_cdna3_config(tokens_heads).all_kwargs()
    return (
        (num_chunks, num_batch_heads),
        dict(T=T, H=H, Hg=Hg, K=K, BT=BT, **launch),
        A,
    )


_WU_CDNA3 = (
    triton.Config(
        {"matrix_instr_nonkdim": 16, "waves_per_eu": 2}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"matrix_instr_nonkdim": 16, "waves_per_eu": 2}, num_warps=2, num_stages=2
    ),
)


def _wu_cdna3_config(programs: int, device: int) -> triton.Config:
    small, large = _WU_CDNA3
    return small if programs < 2 * num_compute_units(device) else large


def _recompute_w_u_warmup_inputs(
    *, dtype: torch.dtype, H: int, Hg: int, K: int, V: int, BT: int = FLA_CHUNK_SIZE
) -> dict[str, Any]:
    # Straddles the threshold in _wu_cdna3_config so both configs are compiled.
    programs: Any = WarmupChoices(1, 2 * num_compute_units(0))
    return dict(
        k=TritonWarmupTensor(dtype, shape=(1, BT, Hg, K)),
        v=TritonWarmupTensor(dtype, shape=(1, BT, H, V)),
        beta=TritonWarmupTensor(dtype, shape=(1, BT, H)),
        w=TritonWarmupTensor(dtype, shape=(1, BT, H, K)),
        u=TritonWarmupTensor(dtype, shape=(1, BT, H, V)),
        A=TritonWarmupTensor(dtype, shape=(1, BT, H, BT)),
        g=TritonWarmupTensor(torch.float32, shape=(1, BT, H)),
        cu_seqlens=TritonWarmupTensor(torch.int32, shape=(2,)),
        chunk_indices=TritonWarmupTensor(torch.int32, shape=(1, 2)),
        T=BT,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=64,
        BV=64,
        num_chunks=1,
        num_batch_heads=programs,
        device=0,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_untuned(recompute_w_u_fwd_kernel),
    warmup_inputs=_recompute_w_u_warmup_inputs,
)
def recompute_w_u_fwd_cdna3(
    k: Any,
    v: Any,
    beta: Any,
    w: Any,
    u: Any,
    A: Any,
    g: Any,
    cu_seqlens: Any,
    chunk_indices: Any,
    T: int,
    H: int,
    Hg: int,
    K: int,
    V: int,
    BT: int,
    BK: int,
    BV: int,
    num_chunks: int,
    num_batch_heads: int,
    device: int,
) -> DispatchSpec:
    launch = _wu_cdna3_config(num_chunks * num_batch_heads, device).all_kwargs()
    return (
        (num_chunks, num_batch_heads),
        dict(T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, BK=BK, BV=BV, **launch),
        (w, u),
    )


_FWD_H_CDNA3 = triton.Config(
    {"BV": 32, "matrix_instr_nonkdim": 16, "waves_per_eu": 2}, num_warps=8, num_stages=2
)
_FWD_H_PICK: dict[tuple, triton.Config] = {}
_FWD_H_TUNER = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
_fwd_h_kernel_cdna3 = _untuned(chunk_gated_delta_rule_fwd_kernel_h_blockdim64)


def _fwd_h_cdna3_config(
    V: int, num_seq_heads: int, device: int, key: tuple
) -> triton.Config | None:
    # None on the first call per key, which tunes the stock autotuner as on main.
    pick = _FWD_H_PICK.get(key)
    if pick is None:
        return None
    # Never slower than a stock BV=32 pick, whatever the grid size.
    if pick.kwargs["BV"] == _FWD_H_CDNA3.kwargs["BV"]:
        return _FWD_H_CDNA3
    programs = triton.cdiv(V, _FWD_H_CDNA3.kwargs["BV"]) * num_seq_heads
    return _FWD_H_CDNA3 if programs <= num_compute_units(device) else pick


def chunk_gated_delta_rule_fwd_h_cdna3(
    grid: Any, args: dict[str, Any], num_seq_heads: int
) -> None:
    k = args["k"]
    key = (
        args["H"],
        args["K"],
        args["V"],
        args["BT"],
        k.dtype,
        args["gk"] is None,
        args["h0"] is None,
        args["checkpoint_state"] is None,
    )
    cfg = _fwd_h_cdna3_config(args["V"], num_seq_heads, k.device.index, key)
    if cfg is not None:
        _fwd_h_kernel_cdna3[grid](**args, **cfg.all_kwargs())
        return
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](**args)
    _FWD_H_PICK[key] = _FWD_H_TUNER.best_config
    # The next launch for this key may use it, so compile it now.
    _fwd_h_kernel_cdna3.warmup(grid=grid, **args, **_FWD_H_CDNA3.all_kwargs())


def register_gdn_prefill_warmup(
    *, dtype: torch.dtype, H: int, Hg: int, K: int, V: int, BT: int = FLA_CHUNK_SIZE
) -> None:
    """Compile the per-launch prefill configs in vLLM's JIT warmup."""
    chunk_fwd_o_cdna3.register_warmup(dtype=dtype, H=H, Hg=Hg, K=K, V=V, BT=BT)
    chunk_scaled_dot_kkt_fwd_cdna3.register_warmup(dtype=dtype, H=H, Hg=Hg, K=K, BT=BT)
    recompute_w_u_fwd_cdna3.register_warmup(dtype=dtype, H=H, Hg=Hg, K=K, V=V, BT=BT)
