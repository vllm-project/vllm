# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KDA prefill and recurrent kernels for XPU.

Drop-in replacements for the Triton functions of the same names in
`vllm.models.kimi_k3.nvidia.ops.third_party.kda`, with the same signatures and
return values. They run the vllm-xpu-kernels SYCL ops and fall back to the
Triton implementation when the ops are missing or do not cover the inputs.
"""

import functools

import torch

from vllm.models.kimi_k3.nvidia.ops.third_party import kda as triton_kda

_HEAD_DIMS = (32, 64, 128, 256)
_ACTIVATION_DTYPES = (torch.float16, torch.bfloat16)
_BETA_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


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


def _is_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    state: torch.Tensor | None,
    out: torch.Tensor | None,
) -> bool:
    return (
        q.ndim == 4
        and q.shape[0] == 1
        and q.shape[-1] in _HEAD_DIMS
        and v.shape[-1] in _HEAD_DIMS
        and q.dtype in _ACTIVATION_DTYPES
        and k.dtype == v.dtype == raw_g.dtype == q.dtype
        and raw_beta.dtype in _BETA_DTYPES
        and (state is None or state.dtype in (torch.float32, q.dtype))
        and (out is None or (out.is_contiguous() and out.dtype == q.dtype))
    )


def _dense_heads(x: torch.Tensor) -> torch.Tensor:
    """Keep token-strided views; densify anything else."""
    if x.stride(-1) == 1 and x.stride(-2) == x.shape[-1]:
        return x
    return x.contiguous()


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
    if (
        kwargs
        or cu_seqlens is None
        or not xpu_kda_prefill_available()
        or not _is_supported(q, k, v, raw_g, raw_beta, initial_state, out)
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
    V = v.shape[-1]
    if scale is None:
        scale = K**-0.5
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    final_state = (
        q.new_empty(cu_seqlens.numel() - 1, H, V, K, dtype=torch.float32)
        if output_final_state
        else None
    )
    torch.ops._xpu_C.kda_prefill(
        out,
        _dense_heads(q),
        _dense_heads(k),
        _dense_heads(v),
        raw_g.contiguous(),
        raw_beta,
        A_log,
        g_bias,
        scale,
        lower_bound,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        initial_state.contiguous() if initial_state is not None else None,
        final_state,
        checkpoint_state,
        checkpoint_offsets,
    )
    return out, final_state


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
    if (
        fuse_gate is False
        or not xpu_kda_recurrent_available()
        or not _is_supported(q, k, v, raw_g, raw_beta, initial_state, out)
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
    if (
        not xpu_kda_recurrent_available()
        or mixed_qkv.ndim != 2
        or mixed_qkv.stride(-1) != 1
        or mixed_qkv.shape[1] != 2 * H * K + H * V
        or state_indices.ndim != 1
        or raw_g.shape != (1, num_tokens, H, K)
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
    # Row-strided [1, B, H, D] views into the packed projection.
    q, k, v = (
        x.unflatten(-1, (H, -1)).unsqueeze(0)
        for x in mixed_qkv.split([H * K, H * K, H * V], dim=-1)
    )
    if not _is_supported(q, k, v, raw_g, raw_beta, initial_state, out):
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
    cu_seqlens = torch.arange(
        num_tokens + 1, dtype=torch.int32, device=mixed_qkv.device
    )
    _run_kda_recurrent(
        out,
        q,
        k,
        v,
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
        cu_seqlens,
        state_indices.to(torch.int32).contiguous(),
        None if num_accepted_tokens is None else num_accepted_tokens.to(torch.int32),
    )
