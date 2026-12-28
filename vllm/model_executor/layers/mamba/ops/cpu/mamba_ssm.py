# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm._cpu_ops as ops
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

# The `_C` build with this op also loads on AVX512-BF16 CPUs without AMX.
_HAS_SSD_KERNEL = (
    hasattr(torch.ops._C, "mamba_chunk_scan_fwd_ssd_cpu")
    and torch.cpu._is_amx_tile_supported()
)


def _per_head(t: torch.Tensor | None) -> torch.Tensor | None:
    """Strip broadcast dims from a per-head parameter, e.g. D expanded to
    (nheads, headdim)."""
    if t is None:
        return None
    while t.dim() > 1 and t.stride(-1) == 0:
        t = t[..., 0]
    return t


def _mamba_chunk_scan_fwd_ssd(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    out,
    D,
    dt_bias,
    initial_states,
    return_intermediate_states,
    cu_seqlens,
    cu_chunk_seqlens,
    dt_softplus,
    dt_limit,
    state_dtype,
    final_states_out,
    final_state_indices,
):
    seqlen, nheads, headdim = x.shape
    dstate = B.shape[-1]
    batch = cu_seqlens.size(0) - 1
    if initial_states is not None:
        initial_states = initial_states.to(state_dtype).contiguous()
    chunk_states = None
    if return_intermediate_states:
        chunk_states = x.new_empty(
            cu_chunk_seqlens.size(0) - 1,
            nheads,
            headdim,
            dstate,
            dtype=state_dtype,
        )
    if final_states_out is None:
        final_states_out = x.new_empty(
            batch, nheads, headdim, dstate, dtype=state_dtype
        )
        final_state_indices = torch.arange(batch, dtype=torch.int32)
        returned = final_states_out
    else:
        returned = None
    ops.mamba_chunk_scan_fwd_ssd_cpu(
        out,
        x,
        dt,
        A.float(),
        B,
        C,
        _per_head(D),
        _per_head(dt_bias),
        initial_states,
        cu_seqlens,
        cu_chunk_seqlens,
        chunk_size,
        chunk_states,
        final_states_out,
        final_state_indices,
        dt_softplus,
        float(dt_limit[0]),
        float(dt_limit[1]),
    )
    return chunk_states if chunk_states is not None else returned


def _mamba_chunk_scan_combined_fwd_cpu(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    out,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    return_intermediate_states=False,
    seq_idx=None,
    cu_seqlens=None,
    cu_chunk_seqlens=None,
    last_chunk_indices=None,
    dt_softplus=False,
    dt_limit=(0.0, float("inf")),
    state_dtype=None,
    **kwargs,
):
    seqlen, nheads, headdim = x.shape
    _, ngroups, dstate = B.shape

    assert cu_seqlens is not None
    batch = cu_seqlens.size(0) - 1

    out_dtype = state_dtype if state_dtype is not None else x.dtype
    if (
        _HAS_SSD_KERNEL
        and z is None
        and cu_chunk_seqlens is not None
        and x.dtype == torch.bfloat16
        and B.dtype == C.dtype == dt.dtype == torch.bfloat16
        and out_dtype in (torch.float32, torch.bfloat16)
        and headdim % 32 == 0
        and dstate % 32 == 0
        and nheads % ngroups == 0
    ):
        return _mamba_chunk_scan_fwd_ssd(
            x,
            dt,
            A,
            B,
            C,
            chunk_size,
            out,
            D,
            dt_bias,
            initial_states,
            return_intermediate_states,
            cu_seqlens,
            cu_chunk_seqlens,
            dt_softplus,
            dt_limit,
            out_dtype,
            kwargs.get("final_states_out"),
            kwargs.get("final_state_indices"),
        )

    dt_f = dt.float()
    if dt_bias is not None:
        dt_f = dt_f + dt_bias.float().unsqueeze(0)
    if dt_softplus:
        dt_f = torch.nn.functional.softplus(dt_f)
    if dt_limit[0] > 0.0 or dt_limit[1] < float("inf"):
        dt_f = dt_f.clamp(min=dt_limit[0], max=dt_limit[1])

    all_states = torch.zeros(
        batch, nheads, headdim, dstate, dtype=torch.float32, device=x.device
    )
    if initial_states is not None:
        all_states.copy_(initial_states.float())

    assert out.is_contiguous(), (
        "_mamba_chunk_scan_combined_fwd_cpu: `out` must be "
        "pre-allocated as a contiguous tensor"
    )

    D_1d = None
    if D is not None:
        d = D.float()
        while d.dim() > 1 and d.stride(-1) == 0:
            d = d.squeeze(-1)
        D_1d = d.contiguous()

    chunk_states = None
    if return_intermediate_states:
        assert cu_chunk_seqlens is not None
        chunk_states = all_states.new_empty(
            cu_chunk_seqlens.size(0) - 1, nheads, headdim, dstate
        )

    ops.mamba_chunk_scan_fwd_cpu(
        out,
        all_states,
        x,
        dt_f,
        A,
        B,
        C,
        D_1d,
        z,
        cu_seqlens.to(torch.int32),
        chunk_states,
        cu_chunk_seqlens,
    )

    if chunk_states is not None:
        # Same contract as the Triton path: states at every chunk end.
        return chunk_states.to(out_dtype)
    return all_states.to(out_dtype)


def selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=False,
    state_batch_indices=None,
    dst_state_batch_indices=None,
    null_block_id=NULL_BLOCK_ID,
    out=None,
    num_accepted_tokens=None,
    cu_seqlens=None,
    is_blackwell=False,
    enable_stochastic_rounding=False,
    cache_philox_rounds=0,
):
    """CPU implementation for selective_state_update."""
    # Ensure out tensor exists
    if out is None:
        out = torch.empty_like(x if x.dim() == 2 else x)

    _state = state.unsqueeze(1) if state.dim() == 3 else state
    _x = x.unsqueeze(1) if x.dim() == 2 else x
    _dt = dt.unsqueeze(1) if dt.dim() == 2 else dt
    _A = A.unsqueeze(0) if A.dim() == 2 else A
    _B = B.unsqueeze(1) if B.dim() == 2 else B
    _C = C.unsqueeze(1) if C.dim() == 2 else C
    _D = D.unsqueeze(0) if (D is not None and D.dim() == 1) else D
    _z = z.unsqueeze(1) if (z is not None and z.dim() == 2) else z
    _dt_bias = (
        dt_bias.unsqueeze(0)
        if (dt_bias is not None and dt_bias.dim() == 1)
        else dt_bias
    )
    _out = out.unsqueeze(1) if out.dim() == 2 else out

    _sbi = state_batch_indices
    _dsbi = dst_state_batch_indices
    ops.selective_state_update_cpu(
        _state,
        _x,
        _dt,
        _A,
        _B,
        _C,
        _D,
        _z,
        _dt_bias,
        dt_softplus,
        _sbi,
        _dsbi,
        null_block_id,
        _out,
        num_accepted_tokens,
        cu_seqlens,
    )
    return _out.squeeze(1) if out.dim() == 2 else _out


def _flat_rows(t: torch.Tensor, row_size: int) -> torch.Tensor:
    return t.as_strided((t.size(0), row_size), (t.stride(0), 1), t.storage_offset())


def store_cache_checkpoints_cpu(
    checkpoint_offsets: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    raw_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_len: int,
    recurrent_checkpoint: torch.Tensor | None = None,
    recurrent_state: torch.Tensor | None = None,
    recurrent_rows: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    trackers: torch.Tensor | None = None,
) -> None:
    """CPU version of `store_cache_checkpoints_kernel`."""
    offsets = checkpoint_offsets.long()
    rows = ((state_indices != NULL_BLOCK_ID) & (offsets > 0)).nonzero().flatten()
    if rows.numel() == 0:
        return
    dst = state_indices[rows].long()
    if trackers is not None:
        trackers[dst] = 0

    has_conv = offsets[rows] >= state_len
    conv_rows = rows[has_conv]
    if conv_rows.numel() > 0:
        ends = cu_seqlens[conv_rows].long() + offsets[conv_rows]
        tokens = ends[:, None] - state_len + torch.arange(state_len)
        if token_indices is not None:
            tokens = token_indices[tokens].long()
        width = raw_qkv.shape[-1]
        conv_state[dst[has_conv], :width, :state_len] = (
            raw_qkv[tokens].transpose(1, 2).to(conv_state.dtype)
        )

    if recurrent_checkpoint is not None:
        assert recurrent_state is not None
        src = rows if recurrent_rows is None else recurrent_rows[rows].long()
        # Like the kernel, copy flat rows from each block start, so padded
        # pages keep their padding.
        row_size = recurrent_checkpoint[0].numel()
        assert recurrent_state[0].numel() >= row_size
        _flat_rows(recurrent_state, row_size)[dst] = _flat_rows(
            recurrent_checkpoint, row_size
        )[src].to(recurrent_state.dtype)
