# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.platforms import current_platform


def _load_softplus_flashkda() -> bool:
    try:
        import vllm._flashkda_C  # noqa: F401

        schema = str(torch.ops._flashkda_C.fwd.default._schema)
    except (ImportError, AttributeError, RuntimeError):
        return False
    return "float? lower_bound" in schema


def supports_softplus_flashkda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    lower_bound: float | None,
    checkpoint: object | None,
) -> bool:
    if not torch.cuda.is_available():
        return False
    if torch.cuda.is_current_stream_capturing() or checkpoint is not None:
        return False
    if not q.is_cuda:
        return False
    if lower_bound is not None:
        return False
    capability = current_platform.get_device_capability()
    if capability is None or capability.major != 9 or capability.minor != 0:
        return False
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[1] % 16 != 0:
        return False
    if q.shape[2:] != (16, 128) or any(t.shape != q.shape for t in (k, v, g)):
        return False
    if beta.shape != q.shape[:-1] or initial_state.shape != (1, 16, 128, 128):
        return False
    if A_log.shape != (16,) or dt_bias.numel() != 16 * 128:
        return False
    if cu_seqlens.numel() != 2:
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, g, beta)):
        return False
    if any(
        t.device != q.device
        for t in (k, v, g, beta, A_log, dt_bias, initial_state, cu_seqlens)
    ):
        return False
    return (
        A_log.dtype == torch.float32
        and dt_bias.dtype == torch.float32
        and initial_state.dtype == torch.float32
        and cu_seqlens.dtype == torch.int32
        and _load_softplus_flashkda()
    )


def flashkda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    out: torch.Tensor,
    final_state: torch.Tensor,
    workspace: torch.Tensor,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    import vllm._flashkda_C  # noqa: F401

    torch.ops._flashkda_C.fwd(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta,
        q.shape[-1] ** -0.5,
        out,
        workspace,
        A_log.contiguous(),
        dt_bias.view(-1, q.shape[-1]).contiguous(),
        lower_bound,
        cu_seqlens=cu_seqlens.contiguous(),
        initial_state=initial_state.contiguous(),
        final_state=final_state,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=(
            checkpoint_offsets.contiguous() if checkpoint_offsets is not None else None
        ),
    )
    return out, final_state
