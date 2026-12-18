# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused width-4 causal conv1d update and decay/beta projection for Gated
DeltaNet decode and speculative-verify steps.

Runs the projection as:
- CUDA-core GEMV per (token, row) up to `_MAX_GEMV_BATCH` tokens;
- pipelined split-K tensor-core GEMM above `_MAX_GEMV_BATCH`.
"""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.worker.workspace import current_workspace_manager

_CONV_WIDTH = 4
_MAX_GEMV_BATCH = 24
_GEMV_BLOCK_C = 1024
_GEMV_BLOCK_K = 2048
_GEMM_BLOCK_K = 128
_GEMM_NUM_WARPS = 4
_GEMM_NUM_STAGES = 3
_GEMM_MAX_REGISTERS = 96
# shortcut: _gdn_decode_prep_gemm_kernel loads all rows in one BLOCK_N tile;
# tile N if a rank ever needs more than 128 decay+beta logits.
MAX_NUM_LOGITS = 128
NUM_SEMAPHORES = 1024


@triton.jit
def _conv(
    x_ptr: tl.tensor,
    stride_x_tok: tl.tensor,
    conv_state_ptr: tl.tensor,
    stride_cs_seq: tl.tensor,
    stride_cs_dim: tl.tensor,
    stride_cs_tok: tl.tensor,
    conv_weight_ptr: tl.tensor,
    state_indices_ptr: tl.tensor,
    stride_si: tl.tensor,
    query_start_loc_ptr: tl.tensor,
    num_accepted_tokens_ptr: tl.tensor,
    null_block_id: tl.tensor,
    seq: tl.tensor,
    block: tl.tensor,
    DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    CAST_W_BEFORE_WAIT: tl.constexpr,
) -> None:
    c = block * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c < DIM
    # Filter does not depend on wqkv_gate: prefetch before gdc_wait.
    wt = tl.load(
        conv_weight_ptr + c[:, None] * 4 + tl.arange(0, 4)[None, :], m[:, None], 0.0
    )
    # FP32 products: the GEMV kernel casts the filter here, before `gdc_wait`, off the
    # critical path. This measured slower in the GEMM kernel, whose registers are
    # capped (`_GEMM_MAX_REGISTERS`): it casts at the multiply instead.
    if CAST_W_BEFORE_WAIT:
        wt = wt.to(tl.float32)
    w02, w13 = tl.split(tl.reshape(wt, (BLOCK_C, 2, 2)))
    w0, w2 = tl.split(w02)
    w1, w3 = tl.split(w13)
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    slot = tl.load(state_indices_ptr + seq * stride_si).to(tl.int64)
    if IS_SPEC:
        q_start = tl.load(query_start_loc_ptr + seq).to(tl.int64)
        seqlen = tl.load(query_start_loc_ptr + seq + 1).to(tl.int64) - q_start
        offset = tl.load(num_accepted_tokens_ptr + seq).to(tl.int64) - 1
    else:
        q_start, seqlen, offset = seq, 1, 0
    # CUDA-graph padding rows: no state, as in `causal_conv1d_update`.
    if slot != null_block_id and seqlen > 0:
        base = conv_state_ptr + slot * stride_cs_seq + c * stride_cs_dim
        prior = base + offset * stride_cs_tok
        s0 = tl.load(prior, m, 0.0)
        s1 = tl.load(prior + stride_cs_tok, m, 0.0)
        s2 = tl.load(prior + 2 * stride_cs_tok, m, 0.0)
        tl.store(base, s1, m)
        tl.store(base + stride_cs_tok, s2, m)
        for t in tl.range(seqlen):
            xp = x_ptr + (q_start + t) * stride_x_tok + c
            xv = tl.load(xp, m, 0.0)
            tl.store(base + (2 + t) * stride_cs_tok, xv, m)
            # FP32 products and accumulation order match
            # `_causal_conv1d_update_kernel` bitwise.
            acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            acc += s0.to(tl.float32) * w0.to(tl.float32)
            acc += s1.to(tl.float32) * w1.to(tl.float32)
            acc += s2.to(tl.float32) * w2.to(tl.float32)
            acc += xv.to(tl.float32) * w3.to(tl.float32)
            acc = acc / (1 + tl.exp(-acc))
            tl.store(xp, acc, m)
            s0, s1, s2 = s1, s2, xv.to(s0.dtype)


@triton.jit
def _out_columns(
    rows: tl.tensor, HEADS: tl.constexpr, UPDATES: tl.constexpr
) -> tl.tensor:
    """Store beta update-major so [heads, updates] has Cake's stride-1 head dim."""
    j = rows - HEADS
    return tl.where(rows < HEADS, rows, HEADS + (j % UPDATES) * HEADS + j // UPDATES)


@triton.jit(do_not_specialize=("num_proj_programs",))
def _gdn_decode_prep_gemv_kernel(
    x_ptr: tl.tensor,
    stride_x_tok: tl.tensor,
    conv_state_ptr: tl.tensor,
    stride_cs_seq: tl.tensor,
    stride_cs_dim: tl.tensor,
    stride_cs_tok: tl.tensor,
    conv_weight_ptr: tl.tensor,
    state_indices_ptr: tl.tensor,
    stride_si: tl.tensor,
    query_start_loc_ptr: tl.tensor,
    num_accepted_tokens_ptr: tl.tensor,
    hidden_ptr: tl.tensor,
    stride_hidden: tl.tensor,
    weight_ptr: tl.tensor,
    stride_weight: tl.tensor,
    out_ptr: tl.tensor,
    null_block_id: tl.tensor,
    num_proj_programs: tl.tensor,
    DIM: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    BLOCK_C: tl.constexpr = _GEMV_BLOCK_C,
    BLOCK_K: tl.constexpr = _GEMV_BLOCK_K,
) -> None:
    pid = tl.program_id(0)
    if pid >= num_proj_programs:
        num_conv_blocks: tl.constexpr = tl.cdiv(DIM, BLOCK_C)
        conv_pid = pid - num_proj_programs
        _conv(
            x_ptr,
            stride_x_tok,
            conv_state_ptr,
            stride_cs_seq,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight_ptr,
            state_indices_ptr,
            stride_si,
            query_start_loc_ptr,
            num_accepted_tokens_ptr,
            null_block_id,
            (conv_pid // num_conv_blocks).to(tl.int64),
            conv_pid % num_conv_blocks,
            DIM,
            BLOCK_C,
            IS_SPEC,
            LAUNCH_PDL,
            CAST_W_BEFORE_WAIT=True,
        )
        return
    # `hidden_states` feeds `wqkv_gate`, which waits on the preceding norm via
    # its own PDL wait before triggering dependents, so it is ready here.
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    num_rows: tl.constexpr = HEADS * (1 + UPDATES)
    b = (pid // num_rows).to(tl.int64)
    row = pid % num_rows
    h_base = hidden_ptr + b * stride_hidden
    w_base = weight_ptr + row * stride_weight
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        mask = ks < K
        acc += tl.load(w_base + ks, mask, 0.0).to(tl.float32) * tl.load(
            h_base + ks, mask, 0.0
        ).to(tl.float32)
    tl.store(
        out_ptr + b * num_rows + _out_columns(row, HEADS, UPDATES),
        tl.sum(acc, axis=0),
    )


@triton.jit(do_not_specialize=("batch", "num_gemm_programs"))
def _gdn_decode_prep_gemm_kernel(
    x_ptr: tl.tensor,
    stride_x_tok: tl.tensor,
    conv_state_ptr: tl.tensor,
    stride_cs_seq: tl.tensor,
    stride_cs_dim: tl.tensor,
    stride_cs_tok: tl.tensor,
    conv_weight_ptr: tl.tensor,
    state_indices_ptr: tl.tensor,
    stride_si: tl.tensor,
    query_start_loc_ptr: tl.tensor,
    num_accepted_tokens_ptr: tl.tensor,
    hidden_ptr: tl.tensor,
    stride_hidden: tl.tensor,
    weight_ptr: tl.tensor,
    stride_weight: tl.tensor,
    out_ptr: tl.tensor,
    partials_ptr: tl.tensor,
    semaphores_ptr: tl.tensor,
    batch: tl.tensor,
    null_block_id: tl.tensor,
    num_gemm_programs: tl.tensor,
    DIM: tl.constexpr,
    K: tl.constexpr,
    HEADS: tl.constexpr,
    UPDATES: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_K_BLOCKS: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    IS_SPEC: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
    BLOCK_K: tl.constexpr = _GEMM_BLOCK_K,
    NUM_STAGES: tl.constexpr = _GEMM_NUM_STAGES,
) -> None:
    pid = tl.program_id(0)
    if pid >= num_gemm_programs:
        num_conv_blocks: tl.constexpr = tl.cdiv(DIM, BLOCK_C)
        conv_pid = pid - num_gemm_programs
        _conv(
            x_ptr,
            stride_x_tok,
            conv_state_ptr,
            stride_cs_seq,
            stride_cs_dim,
            stride_cs_tok,
            conv_weight_ptr,
            state_indices_ptr,
            stride_si,
            query_start_loc_ptr,
            num_accepted_tokens_ptr,
            null_block_id,
            (conv_pid // num_conv_blocks).to(tl.int64),
            conv_pid % num_conv_blocks,
            DIM,
            BLOCK_C,
            IS_SPEC,
            LAUNCH_PDL,
            CAST_W_BEFORE_WAIT=False,
        )
        return
    num_rows: tl.constexpr = HEADS * (1 + UPDATES)
    tile = pid // SPLIT_K
    split = pid % SPLIT_K
    rows = tl.arange(0, BLOCK_N)
    row_mask = rows < num_rows
    tokens = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    token_mask = tokens < batch
    k_start = split * NUM_K_BLOCKS * BLOCK_K + tl.arange(0, BLOCK_K)
    w_ptrs = weight_ptr + rows[:, None] * stride_weight + k_start[None, :]
    h_ptrs = (
        hidden_ptr + tokens[:, None].to(tl.int64) * stride_hidden + k_start[None, :]
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for i in tl.range(NUM_K_BLOCKS, num_stages=NUM_STAGES):
        offs = i * BLOCK_K
        k_mask = k_start[None, :] + offs < K
        w = tl.load(
            w_ptrs + offs,
            row_mask[:, None] if EVEN_K else row_mask[:, None] & k_mask,
            0.0,
        )
        h = tl.load(
            h_ptrs + offs,
            token_mask[:, None] if EVEN_K else token_mask[:, None] & k_mask,
            0.0,
        )
        acc = tl.dot(h, tl.trans(w), acc)
    # Wait before touching shared semaphores so back-to-back PDL launches
    # cannot overlap semaphore increments with the prior launch's reset.
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    out_ptrs = (
        out_ptr
        + tokens[:, None].to(tl.int64) * num_rows
        + _out_columns(rows[None, :], HEADS, UPDATES)
    )
    out_mask = token_mask[:, None] & row_mask[None, :]
    if SPLIT_K == 1:
        tl.store(out_ptrs, acc, out_mask)
        return
    tile_partials = (
        partials_ptr
        + tile * SPLIT_K * BLOCK_M * BLOCK_N
        + tl.arange(0, BLOCK_M)[:, None] * BLOCK_N
        + rows[None, :]
    )
    tl.store(tile_partials + split * BLOCK_M * BLOCK_N, acc, out_mask)
    tl.debug_barrier()
    arrived = tl.atomic_add(semaphores_ptr + tile, 1, sem="acq_rel")
    if arrived == SPLIT_K - 1:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for s in range(SPLIT_K):
            acc += tl.load(
                tile_partials + s * BLOCK_M * BLOCK_N,
                out_mask,
                0.0,
                cache_modifier=".cg",
            )
        tl.store(out_ptrs, acc, out_mask)
        tl.store(semaphores_ptr + tile, 0)


def _split_decay_beta(
    decay_beta: torch.Tensor, num_heads: int, num_householder: int
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = decay_beta.shape[0]
    return (
        decay_beta[:, :num_heads],
        decay_beta[:, num_heads:]
        .view(batch, num_householder, num_heads)
        .transpose(1, 2),
    )


def gdn_decode_prep(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    state_indices: torch.Tensor,
    hidden_states: torch.Tensor,
    decay_beta_weight: torch.Tensor,
    num_heads: int,
    num_householder: int,
    null_block_id: int,
    semaphores: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run width-4 silu `causal_conv1d_update` on `mixed_qkv` in place and
    project `hidden_states @ decay_beta_weight.T` into `(decay, beta)` views
    (beta with stride-1 heads for Cake).

    Supports one-token decodes (`query_start_loc=None`) and speculative
    verification windows (`query_start_loc` and `num_accepted_tokens` set).
    Assumes any immediately preceding PDL kernel writes `mixed_qkv`, not
    `hidden_states`.
    """
    num_tokens, dim = mixed_qkv.shape
    num_seqs = state_indices.shape[0]
    hidden = hidden_states.shape[1]
    num_rows = num_heads * (1 + num_householder)
    is_spec = query_start_loc is not None
    assert is_spec == (num_accepted_tokens is not None), (
        "Speculative conv requires both query_start_loc and num_accepted_tokens"
    )
    assert (
        mixed_qkv.stride(1) == 1
        and hidden_states.stride(1) == 1
        and decay_beta_weight.stride(1) == 1
        and conv_weight.is_contiguous()
    ), "Expected contiguous last dims for qkv, hidden_states, and weights"
    assert conv_state.ndim == 3 and conv_state.shape[1] == dim, (
        f"Expected [slots, {dim}, state_len] conv_state, got {conv_state.shape}"
    )
    assert conv_weight.shape == (dim, _CONV_WIDTH), (
        f"Expected [{dim}, {_CONV_WIDTH}] conv_weight, got {conv_weight.shape}"
    )
    assert num_rows <= MAX_NUM_LOGITS and decay_beta_weight.shape == (
        num_rows,
        hidden,
    ), f"Expected [{num_rows} <= {MAX_NUM_LOGITS}, {hidden}] weight"
    assert hidden_states.shape[0] >= num_tokens, (
        f"Expected >= {num_tokens} hidden rows, got {hidden_states.shape}"
    )
    if is_spec:
        assert query_start_loc is not None and num_accepted_tokens is not None
        assert conv_state.shape[2] >= _CONV_WIDTH - 1
        assert query_start_loc.shape == (num_seqs + 1,) and (
            query_start_loc.stride(0) == 1
        ), f"Expected contiguous [{num_seqs + 1}] query_start_loc"
        assert num_accepted_tokens.shape == (num_seqs,) and (
            num_accepted_tokens.stride(0) == 1
        ), f"Expected contiguous [{num_seqs}] num_accepted_tokens"
    else:
        assert conv_state.shape[2] == _CONV_WIDTH - 1 and num_seqs == num_tokens, (
            f"Non-spec expects state_len=3 and {num_tokens} slots, got "
            f"{conv_state.shape=}, {state_indices.shape=}"
        )

    out = hidden_states.new_empty(num_tokens, num_rows)
    if not num_tokens:
        return _split_decay_beta(out, num_heads, num_householder)
    qsl = state_indices if query_start_loc is None else query_start_loc
    accepted = state_indices if num_accepted_tokens is None else num_accepted_tokens
    launch_pdl = current_platform.is_arch_support_pdl()
    common_args = (
        mixed_qkv,
        mixed_qkv.stride(0),
        conv_state,
        *conv_state.stride(),
        conv_weight,
        state_indices,
        state_indices.stride(0),
        qsl,
        accepted,
        hidden_states,
        hidden_states.stride(0),
        decay_beta_weight,
        decay_beta_weight.stride(0),
        out,
    )
    common_kw = {
        "DIM": dim,
        "K": hidden,
        "HEADS": num_heads,
        "UPDATES": num_householder,
        "IS_SPEC": is_spec,
        "LAUNCH_PDL": launch_pdl,
        "launch_pdl": launch_pdl,
    }
    if num_tokens <= _MAX_GEMV_BATCH:
        num_conv_blocks = triton.cdiv(dim, _GEMV_BLOCK_C)
        num_proj_programs = num_tokens * num_rows
        _gdn_decode_prep_gemv_kernel[(num_proj_programs + num_seqs * num_conv_blocks,)](
            *common_args,
            null_block_id,
            num_proj_programs,
            num_warps=8,
            num_stages=2,
            **common_kw,
        )
        return _split_decay_beta(out, num_heads, num_householder)

    block_m, split_k, block_c = (16, 16, 1024) if num_tokens <= 512 else (32, 5, 2048)
    num_conv_blocks = triton.cdiv(dim, block_c)
    num_tiles = triton.cdiv(num_tokens, block_m)
    num_chunks = triton.cdiv(hidden, _GEMM_BLOCK_K)
    split_k = min(split_k, num_chunks)
    num_k_blocks = triton.cdiv(num_chunks, split_k)
    block_n = max(16, triton.next_power_of_2(num_rows))
    num_gemm_programs = num_tiles * split_k
    partials = out
    if split_k > 1:
        if semaphores is None:
            semaphores = current_workspace_manager().get_persistent(
                "gdn_decode_prep_semaphores",
                (NUM_SEMAPHORES,),
                torch.int32,
                zero_init=True,
            )
        assert (
            semaphores.shape == (NUM_SEMAPHORES,)
            and semaphores.dtype == torch.int32
            and num_tiles <= semaphores.numel()
        ), f"Need >= {num_tiles} int32 semaphores, got {semaphores.shape}"
        partials = torch.empty(
            num_tiles * split_k * block_m * block_n,
            dtype=torch.float32,
            device=out.device,
        )
    elif semaphores is None:
        semaphores = out
    _gdn_decode_prep_gemm_kernel[(num_gemm_programs + num_seqs * num_conv_blocks,)](
        *common_args,
        partials,
        semaphores,
        num_tokens,
        null_block_id,
        num_gemm_programs,
        BLOCK_C=block_c,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NUM_K_BLOCKS=num_k_blocks,
        SPLIT_K=split_k,
        EVEN_K=hidden % _GEMM_BLOCK_K == 0 and num_chunks % split_k == 0,
        num_warps=_GEMM_NUM_WARPS,
        num_stages=_GEMM_NUM_STAGES,
        maxnreg=_GEMM_MAX_REGISTERS,
        **common_kw,
    )
    return _split_decay_beta(out, num_heads, num_householder)
