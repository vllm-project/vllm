# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA prefill and recurrent kernels for XPU.

Drop-in replacements for the Triton functions of the same names in
`vllm.models.kimi_k3.nvidia.ops.third_party.kda`, with the same signatures and
return values. They run the vllm-xpu-kernels SYCL ops and fall back to the
Triton implementation when the ops are missing or do not cover the inputs, so
every input the Triton functions accept either runs on SYCL or on Triton.
Normalizing index and parameter tensors is a no-op for vLLM's own metadata,
and nothing here synchronizes with the host.
"""

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from vllm.models.kimi_k3.nvidia.ops.third_party import kda as triton_kda

_HEAD_DIMS = (32, 64, 128, 256)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@functools.cache
def _has_xpu_op(name: str, required_arg: str) -> bool:
    """Probe the op and an argument of its current schema, so older
    vllm-xpu-kernels builds fall back to Triton."""
    if not hasattr(torch.ops._xpu_C, name):
        return False
    schema = getattr(torch.ops._xpu_C, name).default._schema
    return any(arg.name == required_arg for arg in schema.arguments)


def xpu_kda_prefill_available() -> bool:
    return _has_xpu_op("kda_prefill", "checkpoint_offsets")


def xpu_kda_recurrent_available() -> bool:
    return _has_xpu_op("kda_recurrent", "num_accepted_tokens")


def check_bounded_gate_prefill_supported() -> None:
    """Bounded-gate KDA prefill needs the SYCL op on XPU: the Triton chunk
    kernel it would fall back to fails to load there (SIGFPE)."""
    if not xpu_kda_prefill_available():
        raise RuntimeError(
            "KDA with gate_lower_bound needs torch.ops._xpu_C.kda_prefill on "
            "XPU, since the Triton bounded-gate chunk prefill fallback does "
            "not run there. Install vllm-xpu-kernels with the KDA ops "
            "(vllm-project/vllm-xpu-kernels#480)."
        )


def _has_dense_heads(x: torch.Tensor) -> bool:
    return x.stride(-1) == 1 and x.stride(-2) == x.shape[-1]


def _dense_heads(x: torch.Tensor) -> torch.Tensor:
    """Keep token-strided views; densify anything else."""
    return x if _has_dense_heads(x) else x.contiguous()


def _is_state(t: torch.Tensor | None, q: torch.Tensor, writable: bool) -> bool:
    """`[rows, H, V, K]` with dense rows, float32 or the activation dtype;
    rows written by the kernel must not overlap."""
    if t is None:
        return True
    _, _, H, K = q.shape
    return (
        t.ndim == 4
        and t.shape[1:] == (H, K, K)
        and t.stride()[1:] == (K * K, K, 1)
        and t.dtype in (torch.float32, q.dtype)
        and t.device == q.device
        and (not writable or t.shape[0] <= 1 or t.stride(0) >= H * K * K)
    )


def _is_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    out: torch.Tensor | None,
) -> bool:
    """Whether the SYCL ops cover these activations: square `[1, T, H, D]`
    heads of a supported size, one activation dtype, and a softplus or
    negative-bounded gate."""
    if q.ndim != 4 or q.shape[0] != 1:
        return False
    _, T, H, K = q.shape
    return (
        K in _HEAD_DIMS
        and k.shape == v.shape == raw_g.shape == q.shape
        and q.dtype in _FLOAT_DTYPES
        and k.dtype == v.dtype == raw_g.dtype == q.dtype
        and raw_beta.shape == (1, T, H)
        and raw_beta.dtype in _FLOAT_DTYPES
        and A_log.numel() == H
        and (dt_bias is None or dt_bias.numel() == H * K)
        and (lower_bound is None or lower_bound < 0)
        and (
            out is None
            or (
                out.shape == q.shape
                and out.dtype == q.dtype
                and _has_dense_heads(out)
                and (T <= 1 or out.stride(1) >= H * K)
            )
        )
    )


def _gate_args(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return (
        _dense_heads(raw_g),
        raw_beta if raw_beta.stride(-1) == 1 else raw_beta.contiguous(),
        A_log.to(torch.float32).contiguous(),
        None if dt_bias is None else dt_bias.to(torch.float32).contiguous(),
    )


def _int32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.int32).contiguous()


def chunk_kda_with_fused_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: torch.Tensor | None,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lower_bound: float | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run chunk KDA from raw gate and beta projections."""
    num_seqs = -1 if cu_seqlens is None else cu_seqlens.numel() - 1
    if (
        kwargs
        or cu_seqlens is None
        or cu_seqlens.ndim != 1
        or not xpu_kda_prefill_available()
        or not _is_supported(q, k, v, raw_g, raw_beta, A_log, g_bias, lower_bound, out)
        or not _is_state(initial_state, q, writable=False)
        or (initial_state is not None and initial_state.shape[0] != num_seqs)
        or (checkpoint_state is None) != (checkpoint_offsets is None)
        or not _is_state(checkpoint_state, q, writable=True)
        or (
            checkpoint_state is not None
            and (
                checkpoint_state.shape[0] < num_seqs
                or checkpoint_offsets is None
                or checkpoint_offsets.ndim != 1
                or checkpoint_offsets.numel() < num_seqs
            )
        )
    ):
        return triton_kda.chunk_kda_with_fused_gate(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            g_bias,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            lower_bound=lower_bound,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            cu_seqlens=cu_seqlens,
            out=out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            **kwargs,
        )

    _, _, H, K = q.shape
    if scale is None:
        scale = K**-0.5
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    final_state = (
        q.new_empty(num_seqs, H, K, K, dtype=torch.float32)
        if output_final_state
        else None
    )
    raw_g, raw_beta, A_log, g_bias = _gate_args(raw_g, raw_beta, A_log, g_bias)
    torch.ops._xpu_C.kda_prefill(
        out,
        _dense_heads(q),
        _dense_heads(k),
        _dense_heads(v),
        raw_g,
        raw_beta,
        A_log,
        g_bias,
        scale,
        lower_bound,
        use_qk_l2norm_in_kernel,
        _int32(cu_seqlens),
        initial_state,
        final_state,
        checkpoint_state,
        None if checkpoint_offsets is None else _int32(checkpoint_offsets),
    )
    return out, final_state


def _recurrent_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    out: torch.Tensor | None,
) -> bool:
    num_seqs = cu_seqlens.numel() - 1
    return (
        xpu_kda_recurrent_available()
        and _is_supported(q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound, out)
        and _is_state(state, q, writable=True)
        and cu_seqlens.ndim == 1
        and state_indices.ndim in (1, 2)
        and state_indices.shape[0] >= num_seqs
        and (
            num_accepted_tokens is None
            or (
                state_indices.ndim == 2
                and num_accepted_tokens.ndim == 1
                and num_accepted_tokens.numel() >= num_seqs
            )
        )
    )


def fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    fuse_gate: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run recurrent KDA from raw gate and beta inputs, updating the state
    pool in place."""
    if fuse_gate is False or not _recurrent_supported(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        out,
    ):
        return triton_kda.fused_recurrent_kda(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound,
            initial_state,
            cu_seqlens,
            ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            out=out,
            fuse_gate=fuse_gate,
        )
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    _run_kda_recurrent(
        out,
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        q.shape[-1] ** -0.5,
        lower_bound,
        initial_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
    )
    return out, initial_state


def fused_recurrent_kda_packed_decode(
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one-token KDA decode directly from packed post-conv QKV."""
    _, H, V, K = initial_state.shape
    num_tokens = mixed_qkv.shape[0]
    qkv = _packed_qkv_views(mixed_qkv, H, K, V)
    cu_seqlens = torch.arange(
        num_tokens + 1, dtype=torch.int32, device=mixed_qkv.device
    )
    if (
        qkv is None
        or state_indices.ndim != 1
        or state_indices.shape[0] != num_tokens
        or not _recurrent_supported(
            *qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound,
            initial_state,
            cu_seqlens,
            state_indices,
            None,
            out,
        )
    ):
        return triton_kda.fused_recurrent_kda_packed_decode(
            mixed_qkv,
            raw_g,
            raw_beta,
            A_log,
            dt_bias,
            lower_bound,
            initial_state,
            state_indices,
            scale=scale,
            out=out,
        )
    if out is None:
        out = torch.empty(
            (1, num_tokens, H, V), dtype=mixed_qkv.dtype, device=mixed_qkv.device
        )
    _run_kda_recurrent(
        out,
        *qkv,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        K**-0.5 if scale is None else scale,
        lower_bound,
        initial_state,
        cu_seqlens,
        state_indices,
        None,
    )
    return out, initial_state


def _packed_qkv_views(
    mixed_qkv: torch.Tensor, H: int, K: int, V: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Row-strided `[1, B, H, D]` Q/K/V views into packed post-conv QKV."""
    if (
        mixed_qkv.ndim != 2
        or mixed_qkv.stride(-1) != 1
        or mixed_qkv.shape[1] != 2 * H * K + H * V
    ):
        return None
    q, k, v = (
        x.unflatten(-1, (H, -1)).unsqueeze(0)
        for x in mixed_qkv.split([H * K, H * K, H * V], dim=-1)
    )
    return q, k, v


def _run_kda_recurrent(
    out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    scale: float,
    lower_bound: float | None,
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
) -> None:
    raw_g, raw_beta, A_log, dt_bias = _gate_args(raw_g, raw_beta, A_log, dt_bias)
    torch.ops._xpu_C.kda_recurrent(
        out,
        _dense_heads(q),
        _dense_heads(k),
        _dense_heads(v),
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        scale,
        lower_bound,
        True,
        state,
        _int32(cu_seqlens),
        _int32(state_indices),
        None if num_accepted_tokens is None else _int32(num_accepted_tokens),
    )


class KDAOps(NamedTuple):
    """The three KDA functions a layer calls, with the Triton signatures."""

    chunk_kda_with_fused_gate: Callable[..., Any]
    fused_recurrent_kda: Callable[..., Any]
    fused_recurrent_kda_packed_decode: Callable[..., Any]


KDA_BACKENDS = ("auto", "sycl", "triton")


def get_kda_ops(backend: str = "auto", *, bounded_gate: bool = False) -> KDAOps:
    """Select the KDA functions once, at layer construction.

    `backend` is one of `KDA_BACKENDS`. Unknown backends, a "sycl" request
    without the SYCL ops, and "triton" with a bounded gate raise here rather
    than at the first forward.
    """
    if backend not in KDA_BACKENDS:
        raise ValueError(
            f"Unknown XPU KDA backend {backend!r}; expected one of {KDA_BACKENDS}."
        )
    if backend == "triton":
        if bounded_gate:
            raise ValueError(
                "XPU KDA backend 'triton' does not support a bounded gate: the "
                "Triton bounded-gate chunk prefill does not run on XPU."
            )
        return KDAOps(
            triton_kda.chunk_kda_with_fused_gate,
            triton_kda.fused_recurrent_kda,
            triton_kda.fused_recurrent_kda_packed_decode,
        )
    if backend == "sycl" and not (
        xpu_kda_prefill_available() and xpu_kda_recurrent_available()
    ):
        raise RuntimeError(
            "XPU KDA backend 'sycl' needs torch.ops._xpu_C.kda_prefill and "
            "kda_recurrent from vllm-xpu-kernels."
        )
    if bounded_gate:
        check_bounded_gate_prefill_supported()
    return KDAOps(
        chunk_kda_with_fused_gate,
        fused_recurrent_kda,
        fused_recurrent_kda_packed_decode,
    )
