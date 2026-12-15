# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CDNA3 drop-ins for the shared GDN prefill launchers, with per-launch configs."""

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
from .index import prepare_chunk_indices, prepare_chunk_offsets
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
def _chunk_fwd_o_launch(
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


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    core_attn_out: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if core_attn_out is not None:
        assert core_attn_out.numel() >= v.numel(), (
            f"core_attn_out too small: {core_attn_out.numel()} < {v.numel()}"
        )
        o = core_attn_out[: v.numel()].view(*v.shape)
    else:
        o = torch.empty_like(v)

    return _chunk_fwd_o_launch(
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        num_chunks=NT,
        num_batch_heads=B * H,
        device=q.device.index,
    )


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
def _chunk_scaled_dot_kkt_launch(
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


def chunk_scaled_dot_kkt_fwd(
    k: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    return _chunk_scaled_dot_kkt_launch(
        k=k,
        g=g,
        beta=beta,
        A=torch.empty(B, T, H, BT, device=k.device, dtype=output_dtype),
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        num_chunks=NT,
        num_batch_heads=B * H,
        tokens_heads=B * T * H,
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
        num_chunks=1,
        num_batch_heads=programs,
        device=0,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_untuned(recompute_w_u_fwd_kernel),
    warmup_inputs=_recompute_w_u_warmup_inputs,
)
def _recompute_w_u_launch(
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
    num_chunks: int,
    num_batch_heads: int,
    device: int,
) -> DispatchSpec:
    launch = _wu_cdna3_config(num_chunks * num_batch_heads, device).all_kwargs()
    return (
        (num_chunks, num_batch_heads),
        dict(T=T, H=H, Hg=Hg, K=K, V=V, BT=BT, BK=64, BV=64, **launch),
        (w, u),
    )


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, Hg, K, V = *k.shape, v.shape[-1]
    H = v.shape[-2]
    BT = A.shape[-1]

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    return _recompute_w_u_launch(
        k=k,
        v=v,
        beta=beta,
        w=k.new_empty(B, T, H, K),
        u=torch.empty_like(v),
        A=A,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        num_chunks=NT,
        num_batch_heads=B * H,
        device=k.device.index,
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


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = FLA_CHUNK_SIZE,
    save_new_value: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_exp2: bool = False,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, V, K)
    final_state = (
        k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), N * H)

    args = dict(
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        USE_EXP2=use_exp2,
    )
    key = (
        H,
        K,
        V,
        BT,
        k.dtype,
        gk is None,
        initial_state is None,
        checkpoint_state is None,
    )
    cfg = _fwd_h_cdna3_config(V, N * H, k.device.index, key)
    if cfg is not None:
        _fwd_h_kernel_cdna3[grid](**args, **cfg.all_kwargs())
        return h, v_new, final_state
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](**args)
    _FWD_H_PICK[key] = _FWD_H_TUNER.best_config
    # The next launch for this key may use it, so compile it now.
    _fwd_h_kernel_cdna3.warmup(grid=grid, **args, **_FWD_H_CDNA3.all_kwargs())
    return h, v_new, final_state


def register_gdn_prefill_warmup(
    *, dtype: torch.dtype, H: int, Hg: int, K: int, V: int, BT: int = FLA_CHUNK_SIZE
) -> None:
    """Compile the per-launch prefill configs in vLLM's JIT warmup."""
    _chunk_fwd_o_launch.register_warmup(dtype=dtype, H=H, Hg=Hg, K=K, V=V, BT=BT)
    _chunk_scaled_dot_kkt_launch.register_warmup(dtype=dtype, H=H, Hg=Hg, K=K, BT=BT)
    _recompute_w_u_launch.register_warmup(dtype=dtype, H=H, Hg=Hg, K=K, V=V, BT=BT)
