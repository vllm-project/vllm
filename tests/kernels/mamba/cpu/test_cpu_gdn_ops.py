# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import types

import pytest
import torch
import torch.nn.functional as F

import vllm._cpu_ops as ops
from vllm.model_executor.layers.mamba.ops.cpu import gdn_attention
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

set_random_seed(12345)

NUM_HEADS = [
    (2, 4),
    (4, 4),
]
HEAD_DIMS = [
    (32, 32),
    (64, 32),
]
# chunk_gated_delta_rule_cpu (the chunked-prefill kernel) only supports
# head_dim == head_dim_v in {64, 128}; the decode-path update kernel above
# has no such restriction and keeps using the wider HEAD_DIMS list.
CHUNK_HEAD_DIMS = [
    (64, 64),
    (128, 128),
]
CHUNK_SIZE = 64
CONV_DIM = 128
CONV_KERNEL = 4
DECODE_BATCH_SIZES = [1, 3, 5]
PREFILL_SEQ_LENS = [
    [1],
    [1, 2, 3],
    [CHUNK_SIZE - 1],
    [CHUNK_SIZE],
    [CHUNK_SIZE + 1],
    [CHUNK_SIZE - 1, CHUNK_SIZE, CHUNK_SIZE + 1],
    [2 * CHUNK_SIZE - 1, 2 * CHUNK_SIZE, 2 * CHUNK_SIZE + 1],
    [4 * CHUNK_SIZE + 17],
]
DECODE_DTYPE_CASES = [
    *[
        pytest.param(
            batch_size,
            num_heads,
            head_dims,
            torch.float32,
            id=f"fp32-b{batch_size}-h{num_heads}-d{head_dims}",
        )
        for batch_size in [1, 3, 5]
        for num_heads in NUM_HEADS
        for head_dims in HEAD_DIMS
    ],
    pytest.param(3, (2, 4), (32, 32), torch.bfloat16, id="bf16-representative"),
    pytest.param(3, (2, 4), (32, 32), torch.float16, id="fp16-representative"),
]
PREFILL_DTYPE_CASES = [
    *[
        pytest.param(
            num_heads,
            head_dims,
            torch.float32,
            id=f"fp32-h{num_heads}-d{head_dims}",
        )
        for num_heads in NUM_HEADS
        for head_dims in CHUNK_HEAD_DIMS
    ],
    pytest.param((2, 4), (64, 64), torch.bfloat16, id="bf16-representative"),
    pytest.param((2, 4), (64, 64), torch.float16, id="fp16-representative"),
]
SPEC_SHAPE_CASES = [
    pytest.param((2, 4), (32, 32), id="h2x4-d32x32"),
    pytest.param((2, 4), (64, 48), id="h2x4-d64x48-vtail"),
    pytest.param((16, 32), (128, 128), id="qwen3.6"),
]
# (query lens, num_accepted) per request; 0 accepted exercises the clamp.
SPEC_BATCHES = [
    pytest.param([8], [3], id="b1"),
    pytest.param([4, 4], [1, 4], id="b2"),
    pytest.param([8, 1, 3], [0, 2, 1], id="b3-uneven"),
    pytest.param([3, 0, 5], [2, 1, 5], id="b3-empty-row"),
]


@functools.lru_cache(maxsize=128, typed=False)
def tensor_cache(
    elem_num: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    tensor = torch.rand(elem_num, dtype=dtype)
    return tensor


def ref_l2norm(
    x: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-5,
) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def ref_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    softplus_x = F.softplus(a.float() + dt_bias.float(), beta=1.0, threshold=20.0)
    g = -torch.exp(A_log.float()) * softplus_x
    beta = torch.sigmoid(b.float()).to(dtype=b.dtype)
    return g, beta


def ref_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
    state_dtype: torch.dtype = torch.float32,
    state_write_interval: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    g, beta = ref_gdn_gating(A_log, a, b, dt_bias)
    out = torch.empty_like(value)
    final_state = torch.empty_like(initial_state)

    for seq_idx in range(cu_seqlens.numel() - 1):
        begin = int(cu_seqlens[seq_idx].item())
        end = int(cu_seqlens[seq_idx + 1].item())
        q_seq = query[:, begin:end]
        k_seq = key[:, begin:end]
        v_seq = value[:, begin:end]
        g_seq = g[begin:end].unsqueeze(0)
        beta_seq = beta[begin:end].unsqueeze(0)
        initial_dtype = q_seq.dtype

        if use_qk_l2norm_in_kernel:
            q_seq = ref_l2norm(q_seq, dim=-1)
            k_seq = ref_l2norm(k_seq, dim=-1)

        if q_seq.shape[2] != v_seq.shape[2]:
            repeat_factor = v_seq.shape[2] // q_seq.shape[2]
            q_seq = q_seq.repeat_interleave(repeat_factor, dim=2)
            k_seq = k_seq.repeat_interleave(repeat_factor, dim=2)

        q_seq, k_seq, v_seq, beta_seq, g_seq = [
            x.transpose(1, 2).contiguous().to(torch.float32)
            for x in (q_seq, k_seq, v_seq, beta_seq, g_seq)
        ]

        batch_size, num_heads, seq_len, head_dim = q_seq.shape
        v_head_dim = v_seq.shape[-1]
        q_seq = q_seq * (1 / (head_dim**0.5))
        out_seq = torch.empty(
            batch_size,
            num_heads,
            seq_len,
            v_head_dim,
            dtype=v_seq.dtype,
        )
        state = initial_state[seq_idx : seq_idx + 1].to(v_seq)

        for token_idx in range(seq_len):
            q_t = q_seq[:, :, token_idx]
            k_t = k_seq[:, :, token_idx]
            v_t = v_seq[:, :, token_idx]
            g_t = g_seq[:, :, token_idx].exp().unsqueeze(-1).unsqueeze(-1)
            beta_t = beta_seq[:, :, token_idx].unsqueeze(-1)

            state = state * g_t
            kv_mem = (state * k_t.unsqueeze(-2)).sum(dim=-1)
            delta = (v_t - kv_mem) * beta_t
            state = state + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
            out_seq[:, :, token_idx] = (state * q_t.unsqueeze(-2)).sum(dim=-1)
            if state_dtype != torch.float32 and (
                (token_idx + 1) % state_write_interval == 0 or token_idx + 1 == seq_len
            ):
                state = state.to(state_dtype).float()

        out[:, begin:end] = out_seq.transpose(1, 2).contiguous().to(initial_dtype)
        final_state[seq_idx] = state.squeeze(0)

    return out, final_state


def gdn_inputs(
    num_tokens: int,
    num_heads: tuple[int, int],
    head_dims: tuple[int, int],
) -> tuple[torch.Tensor, ...]:
    num_qk_heads, num_v_heads = num_heads
    head_dim, v_head_dim = head_dims
    q_shape = (1, num_tokens, num_qk_heads, head_dim)
    q_numel = num_tokens * num_qk_heads * head_dim
    q = tensor_cache(q_numel, torch.bfloat16).view(q_shape)
    k = tensor_cache(q_numel, torch.bfloat16).view(q_shape)

    v_shape = (1, num_tokens, num_v_heads, v_head_dim)
    v = tensor_cache(num_tokens * num_v_heads * v_head_dim, torch.bfloat16).view(
        v_shape
    )

    gate_shape = (num_tokens, num_v_heads)
    gate_numel = num_tokens * num_v_heads
    a = tensor_cache(gate_numel, torch.bfloat16).view(gate_shape)
    b = tensor_cache(gate_numel, torch.bfloat16).view(gate_shape)
    A_log = tensor_cache(num_v_heads, torch.float32)
    dt_bias = tensor_cache(num_v_heads, torch.bfloat16)
    return q, k, v, a, b, A_log, dt_bias


@pytest.mark.parametrize("num_tokens", [1, 9])
@pytest.mark.parametrize("num_v_heads", [4, 8])
@torch.inference_mode()
def test_fused_gdn_gating_cpu(
    num_tokens: int,
    num_v_heads: int,
) -> None:
    gate_shape = (num_tokens, num_v_heads)
    gate_numel = num_tokens * num_v_heads
    a = tensor_cache(gate_numel, torch.bfloat16).view(gate_shape)
    b = tensor_cache(gate_numel, torch.bfloat16).view(gate_shape)
    A_log = tensor_cache(num_v_heads, torch.float32)
    dt_bias = tensor_cache(num_v_heads, torch.bfloat16)

    g_ref, beta_ref = ref_gdn_gating(A_log, a, b, dt_bias)
    g, beta = ops.fused_gdn_gating_cpu(A_log, a, b, dt_bias)

    torch.testing.assert_close(g, g_ref.unsqueeze(0), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(
        beta.float(), beta_ref.unsqueeze(0).float(), atol=5e-3, rtol=5e-3
    )


# decode path
@pytest.mark.parametrize(
    "batch_size,num_heads,head_dims,state_dtype", DECODE_DTYPE_CASES
)
@torch.inference_mode()
def test_fused_sigmoid_gating_delta_rule_update_cpu(
    batch_size: int,
    num_heads: tuple[int, int],
    head_dims: tuple[int, int],
    state_dtype: torch.dtype,
) -> None:
    q, k, v, a, b, A_log, dt_bias = gdn_inputs(
        num_tokens=batch_size,
        num_heads=num_heads,
        head_dims=head_dims,
    )
    _, num_v_heads = num_heads
    head_dim, v_head_dim = head_dims
    state_indices = torch.arange(batch_size, dtype=torch.int32)
    cu_seqlens = torch.arange(batch_size + 1, dtype=torch.int32)
    state_shape = (batch_size, num_v_heads, head_dim, v_head_dim)
    state = tensor_cache(
        batch_size * num_v_heads * head_dim * v_head_dim, state_dtype
    ).view(state_shape)
    state_ref = state[state_indices].transpose(-1, -2).contiguous()

    out_ref, final_state_ref = ref_gated_delta_rule(
        query=q,
        key=k,
        value=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=state_ref,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        state_dtype=state_dtype,
    )
    out_ref = out_ref.transpose(0, 1).contiguous()

    state_out = state.clone()
    out = ops.fused_sigmoid_gating_delta_rule_update_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state_out,
        initial_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        state_out[state_indices].transpose(-1, -2).float(),
        final_state_ref.float(),
        atol=1e-2,
        rtol=1e-2,
    )


def ref_spec_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    spec_state_indices: torch.Tensor,
    num_accepted: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """q/k: [T, HK, K], v: [T, HV, V], state: [slots, HV, K, V]."""
    g, _ = ref_gdn_gating(A_log, a, b, dt_bias)
    beta = torch.sigmoid(b.float())
    group = v.shape[1] // q.shape[1]
    scale = q.shape[-1] ** -0.5
    q_f = ref_l2norm(q.float()).repeat_interleave(group, dim=1) * scale
    k_f = ref_l2norm(k.float()).repeat_interleave(group, dim=1)
    out = torch.zeros(v.shape, dtype=torch.float32)
    state_out = state.clone()
    for i in range(cu_seqlens.numel() - 1):
        begin, end = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        if end == begin:
            continue
        prev = int(spec_state_indices[i, max(int(num_accepted[i]) - 1, 0)])
        h = state[prev].float()
        for t in range(end - begin):
            tok = begin + t
            h = h * g[tok].exp()[:, None, None]
            kv_mem = torch.einsum("hkv,hk->hv", h, k_f[tok])
            delta = (v[tok].float() - kv_mem) * beta[tok][:, None]
            h = h + k_f[tok][:, :, None] * delta[:, None, :]
            out[tok] = torch.einsum("hkv,hk->hv", h, q_f[tok])
            state_out[int(spec_state_indices[i, t])] = h.to(state.dtype)
    return out.to(v.dtype), state_out


@pytest.mark.parametrize("misaligned_state", [False, True])
@pytest.mark.parametrize("query_lens,num_accepted", SPEC_BATCHES)
@pytest.mark.parametrize("num_heads,head_dims", SPEC_SHAPE_CASES)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_fused_sigmoid_gating_delta_rule_update_spec_cpu(
    query_lens: list[int],
    num_accepted: list[int],
    num_heads: tuple[int, int],
    head_dims: tuple[int, int],
    state_dtype: torch.dtype,
    misaligned_state: bool,
) -> None:
    total_tokens = sum(query_lens)
    q, k, v, a, b, A_log, dt_bias = gdn_inputs(
        num_tokens=total_tokens,
        num_heads=num_heads,
        head_dims=head_dims,
    )
    q, k, v = q.squeeze(0), k.squeeze(0), v.squeeze(0)
    _, num_v_heads = num_heads
    head_dim, v_head_dim = head_dims

    batch_size = len(query_lens)
    num_cols = max(max(query_lens), max(num_accepted))
    # Distinct slots per (request, column), plus spare slots that must stay intact.
    num_slots = batch_size * num_cols + 3
    generator = torch.Generator().manual_seed(0)
    spec_state_indices = (
        torch.randperm(num_slots, generator=generator)[: batch_size * num_cols]
        .view(batch_size, num_cols)
        .to(torch.int32)
    )
    state = torch.randn(
        num_slots, num_v_heads, head_dim, v_head_dim, generator=generator
    ).to(state_dtype)
    cu_seqlens = (
        torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(0).to(torch.int32)
    )
    num_accepted_t = torch.tensor(num_accepted, dtype=torch.int32)

    out_ref, state_ref = ref_spec_gated_delta_rule(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        spec_state_indices,
        num_accepted_t,
        cu_seqlens,
    )

    state_out = state.clone()
    if misaligned_state:
        # Shift by one element so no state row is 64-byte aligned.
        storage = torch.empty(state.numel() + 1, dtype=state_dtype)
        state_out = storage[1:].view_as(state)
        state_out.copy_(state)
    out = ops.fused_sigmoid_gating_delta_rule_update_spec_cpu(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=state_out,
        spec_state_indices=spec_state_indices,
        num_accepted_tokens=num_accepted_t,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        state_out.float(), state_ref.float(), atol=1e-2, rtol=1e-2
    )


# prefill path
@pytest.mark.parametrize("seq_lens", PREFILL_SEQ_LENS)
@pytest.mark.parametrize("num_heads,head_dims,state_dtype", PREFILL_DTYPE_CASES)
@torch.inference_mode()
def test_chunk_gated_delta_rule_cpu(
    seq_lens: list[int],
    num_heads: tuple[int, int],
    head_dims: tuple[int, int],
    state_dtype: torch.dtype,
) -> None:
    total_tokens = sum(seq_lens)
    q, k, v, a, b, A_log, dt_bias = gdn_inputs(
        num_tokens=total_tokens,
        num_heads=num_heads,
        head_dims=head_dims,
    )
    _, num_v_heads = num_heads
    head_dim, v_head_dim = head_dims
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    initial_state_shape = (len(seq_lens), num_v_heads, head_dim, v_head_dim)
    initial_state = tensor_cache(
        len(seq_lens) * num_v_heads * head_dim * v_head_dim, state_dtype
    ).view(initial_state_shape)
    initial_state_ref = initial_state.transpose(-1, -2).contiguous()

    out_ref, final_state_ref = ref_gated_delta_rule(
        query=q,
        key=k,
        value=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state_ref,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
        state_dtype=state_dtype,
        state_write_interval=CHUNK_SIZE,
    )

    g, beta = ref_gdn_gating(A_log, a, b, dt_bias)
    out, final_state = ops.chunk_gated_delta_rule_cpu(
        query=q,
        key=k,
        value=v,
        g=g.unsqueeze(0),
        beta=beta.unsqueeze(0),
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=torch.arange(len(seq_lens), dtype=torch.int32),
    )

    torch.testing.assert_close(out, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        final_state.transpose(-1, -2).float(),
        final_state_ref.float(),
        atol=1e-2,
        rtol=1e-2,
    )


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_chunk_gdn_checkpoints_match_prefix_state(state_dtype: torch.dtype) -> None:
    # Only the second request has a checkpoint. Its cache slot is padded and
    # is separate from the slots holding the two final states.
    lengths = [17, 145]
    q, k, v, a, b, A_log, dt_bias = gdn_inputs(sum(lengths), (2, 4), (64, 64))
    g, beta = ref_gdn_gating(A_log, a, b, dt_bias)
    inputs = (q, k, v, g.unsqueeze(0), beta.unsqueeze(0))
    backing = torch.randn(4, 5, 64, 64, dtype=state_dtype)
    state = backing[:, :4]
    original = state.clone()
    offsets = torch.tensor([0, 128], dtype=torch.int32)
    slots = torch.tensor([0, 3], dtype=torch.int32)
    starts = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32)
    running = torch.tensor([1, 2], dtype=torch.int32)

    def run(
        tensors, pool, starts, running, checkpoint_offsets=None, checkpoint_slots=None
    ):
        q, k, v, g, beta = tensors
        return ops.chunk_gated_delta_rule_cpu(
            q,
            k,
            v,
            g,
            beta,
            pool,
            True,
            starts,
            False,
            True,
            running,
            checkpoint_offsets=checkpoint_offsets,
            checkpoint_slots=checkpoint_slots,
        )[0]

    ref_final = original.clone()
    ref_out = run(inputs, ref_final, starts, running)
    prefix = [t[:, lengths[0] : lengths[0] + 128] for t in inputs]
    ref_checkpoint = original[2:3].clone()
    run(prefix, ref_checkpoint, starts.new_tensor([0, 128]), running.new_zeros(1))

    out = run(
        inputs,
        state,
        starts,
        running,
        checkpoint_offsets=offsets,
        checkpoint_slots=slots,
    )
    torch.testing.assert_close(out, ref_out, rtol=0, atol=0)
    torch.testing.assert_close(state[:3], ref_final[:3], rtol=0, atol=0)
    torch.testing.assert_close(state[3], ref_checkpoint[0], rtol=0, atol=0)


# (total_tokens, split) pairs mimicking where chunked prefill breaks a sequence
# across two scheduler steps: chunk-aligned and non-aligned splits.
TWO_CALL_SPLITS = [
    (2 * CHUNK_SIZE, CHUNK_SIZE),
    (2 * CHUNK_SIZE + 17, CHUNK_SIZE),
    (2 * CHUNK_SIZE + 17, CHUNK_SIZE + 9),
    (4 * CHUNK_SIZE + 17, 2 * CHUNK_SIZE),
    (3 * CHUNK_SIZE, CHUNK_SIZE + 1),
]


@pytest.mark.parametrize("total_tokens, split", TWO_CALL_SPLITS)
@pytest.mark.parametrize("num_heads", [(2, 4)])
@pytest.mark.parametrize("head_dims", [(64, 64)])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_chunk_gated_delta_rule_cpu_two_call_split(
    total_tokens: int,
    split: int,
    num_heads: tuple[int, int],
    head_dims: tuple[int, int],
    state_dtype: torch.dtype,
) -> None:
    """A prefill split into two calls (the second seeded with the first's
    `final_state` and a rebased `cu_seqlens`) must match the single-call
    result, mimicking the cross-scheduler-step handoff in
    `cpu_gdn_attention_core`.
    """
    q, k, v, a, b, A_log, dt_bias = gdn_inputs(
        num_tokens=total_tokens,
        num_heads=num_heads,
        head_dims=head_dims,
    )
    _, num_v_heads = num_heads
    head_dim, v_head_dim = head_dims

    g, beta = ref_gdn_gating(A_log, a, b, dt_bias)
    g = g.unsqueeze(0)  # [1, T, HV]
    beta = beta.unsqueeze(0)

    zero_state = torch.zeros(1, num_v_heads, head_dim, v_head_dim, dtype=state_dtype)

    # Reference: whole sequence in one call, no initial state.
    out_full, final_full = ops.chunk_gated_delta_rule_cpu(
        query=q,
        key=k,
        value=v,
        g=g,
        beta=beta,
        initial_state=zero_state,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, total_tokens], dtype=torch.int32),
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=torch.zeros(1, dtype=torch.int32),
    )

    # Call 1: tokens [0:split], no initial state, capture final state.
    out1, state1 = ops.chunk_gated_delta_rule_cpu(
        query=q[:, :split],
        key=k[:, :split],
        value=v[:, :split],
        g=g[:, :split],
        beta=beta[:, :split],
        initial_state=zero_state,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, split], dtype=torch.int32),
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=torch.zeros(1, dtype=torch.int32),
    )
    # Call 2: tokens [split:T] seeded with call 1's final state and a cu_seqlens
    # rebased to start at 0, as cpu_gdn_attention_core continues a prefill chunk.
    tail = total_tokens - split
    out2, state2 = ops.chunk_gated_delta_rule_cpu(
        query=q[:, split:],
        key=k[:, split:],
        value=v[:, split:],
        g=g[:, split:],
        beta=beta[:, split:],
        initial_state=state1,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, tail], dtype=torch.int32),
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        initial_state_indices=torch.zeros(1, dtype=torch.int32),
    )

    out_split = torch.cat([out1, out2], dim=1)

    # State must be near-exact; output allows a looser bound for the bf16 round-trip.
    torch.testing.assert_close(state2.float(), final_full.float(), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_split, out_full, atol=2e-2, rtol=2e-2)


def _conv_inputs(total_tokens: int):
    x = tensor_cache(total_tokens * CONV_DIM, torch.bfloat16).view(
        total_tokens, CONV_DIM
    )
    weight = tensor_cache(CONV_DIM * CONV_KERNEL, torch.bfloat16).view(
        CONV_DIM, CONV_KERNEL
    )
    bias = tensor_cache(CONV_DIM, torch.bfloat16)
    return x, weight, bias


def _conv_states(
    num_slots: int,
    state_len: int,
    dim: int = CONV_DIM,
    layout: str = "SD",
) -> torch.Tensor:
    if layout == "SD":
        return torch.zeros(num_slots, state_len, dim, dtype=torch.bfloat16).transpose(
            1, 2
        )
    assert layout == "DS"
    return torch.zeros(num_slots, dim, state_len, dtype=torch.bfloat16)


def _sd_conv_states(
    num_slots: int, state_len: int, dim: int = CONV_DIM
) -> torch.Tensor:
    storage = torch.zeros(num_slots, state_len, dim, dtype=torch.bfloat16)
    return storage.transpose(1, 2)


def _maybe_pack_conv_weight(
    weight: torch.Tensor, is_weight_packed: bool
) -> torch.Tensor:
    return ops.causal_conv1d_weight_pack(weight) if is_weight_packed else weight


@torch.inference_mode()
def test_causal_conv1d_update_cpu_preserves_sd_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SD state and indices reach the native operator unchanged."""
    num_slots = 2
    state_len = CONV_KERNEL - 1
    conv_state = _sd_conv_states(num_slots, state_len)
    state_indices = torch.tensor([1], dtype=torch.int32)
    x = torch.zeros(1, CONV_DIM, dtype=torch.bfloat16)
    recorded = {}

    def record_update(**kwargs):
        recorded.update(kwargs)
        return x

    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(gdn_attention.ops, "causal_conv1d_update_cpu", record_update)
    out = gdn_attention._causal_conv1d_update_cpu(
        x=x,
        conv_states=conv_state,
        weight=torch.zeros(CONV_DIM, CONV_KERNEL, dtype=torch.bfloat16),
        bias=None,
        silu_activation=False,
        conv_state_indices=state_indices,
        is_weight_packed=False,
    )

    assert out is x
    assert recorded["conv_states"] is conv_state
    assert recorded["conv_state_indices"] is state_indices


@torch.inference_mode()
def test_spec_aware_mixed_routing_preserves_token_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    num_tokens = 4
    projection = torch.arange(num_tokens * 16, dtype=torch.float32).view(num_tokens, 16)
    mixed_qkv, b, a = projection[:, :4], projection[:, 4:6], projection[:, 6:8]
    assert all(not tensor.is_contiguous() for tensor in (mixed_qkv, b, a))

    spec_indices = torch.tensor([0, 2])
    nonspec_indices = torch.tensor([1, 3])
    metadata = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=0,
        spec_sequence_masks=torch.ones(1, dtype=torch.bool),
        spec_token_indx=spec_indices,
        non_spec_token_indx=nonspec_indices,
    )
    routed = []

    def record(*args):
        routed.append(args[2:5])
        return args[2]

    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(gdn_attention, "_spec_forward", record)
    monkeypatch.setattr(gdn_attention, "_spec_aware_nonspec_subset", record)

    layer = types.SimpleNamespace(
        kv_cache=[torch.empty(1, 4, 6), torch.empty(1, 1, 1, 1)]
    )
    core_attn_out = torch.empty_like(mixed_qkv)
    gdn_attention._cpu_gdn_attention_spec_aware(
        layer=layer,
        attn_metadata_i=metadata,
        mixed_qkv=mixed_qkv,
        b=b,
        a=a,
        core_attn_out=core_attn_out,
        width=CONV_KERNEL,
        state_len=6,
    )

    expected_inputs = (mixed_qkv, b, a)
    assert len(routed) == 2
    for actual_inputs, indices in zip(routed, (spec_indices, nonspec_indices)):
        for actual, expected in zip(actual_inputs, expected_inputs):
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, expected.index_select(0, indices))
    torch.testing.assert_close(core_attn_out, mixed_qkv)


@torch.inference_mode()
def test_spec_aware_nonspec_materializes_state_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block_table = torch.arange(8, dtype=torch.int32).view(2, 4)
    state_indices = block_table[:, 0]
    assert not state_indices.is_contiguous()

    metadata = GDNAttentionMetadata(
        num_prefills=2,
        num_prefill_tokens=4,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=4,
        non_spec_state_indices_tensor=state_indices,
        non_spec_query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        has_initial_state=torch.tensor([False, False]),
    )

    recorded_indices = None

    def causal_conv1d_fwd_cpu(**kwargs):
        nonlocal recorded_indices
        recorded_indices = kwargs["cache_indices"]
        return kwargs["x"]

    def fused_gdn_gating_cpu(**kwargs):
        return kwargs["a"], kwargs["b"]

    def chunk_gated_delta_rule_cpu(**kwargs):
        out = torch.zeros(1, 4, 1, 1)
        return out, kwargs["initial_state"]

    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: True)
    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(
        gdn_attention.ops, "causal_conv1d_fwd_cpu", causal_conv1d_fwd_cpu
    )
    monkeypatch.setattr(gdn_attention.ops, "fused_gdn_gating_cpu", fused_gdn_gating_cpu)
    monkeypatch.setattr(
        gdn_attention.ops,
        "chunk_gated_delta_rule_cpu",
        chunk_gated_delta_rule_cpu,
    )

    layer = types.SimpleNamespace(
        activation="silu",
        conv1d=types.SimpleNamespace(weight=torch.empty(0), bias=None),
        A_log=torch.empty(0),
        dt_bias=torch.empty(0),
        rearrange_mixed_qkv=lambda x: (
            x[:, :1].view(1, 4, 1, 1),
            x[:, :1].view(1, 4, 1, 1),
            x[:, :1].view(1, 4, 1, 1),
        ),
    )
    gdn_attention._spec_aware_nonspec(
        layer=layer,
        attn_metadata_i=metadata,
        mixed_qkv=torch.zeros(4, 4),
        b=torch.zeros(4, 1),
        a=torch.zeros(4, 1),
        core_attn_out=torch.zeros(4, 1, 1),
        conv_buf=torch.zeros(8, 1, 6),
        ssm_state=torch.zeros(8, 1, 1, 1),
        width=4,
    )

    assert recorded_indices is not None
    assert recorded_indices.is_contiguous()
    torch.testing.assert_close(
        recorded_indices, torch.tensor([0, 4], dtype=torch.int32)
    )


@torch.inference_mode()
@pytest.mark.parametrize(("has_amx", "has_arm_bf16"), [(True, False), (False, True)])
def test_spec_forward_prepares_native_conv_metadata(
    has_amx: bool,
    has_arm_bf16: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    block_table = torch.tensor([[0, 1], [4, 5]], dtype=torch.int32)
    state_indices = block_table[:, 0]
    accepted_counts = torch.tensor([1, 4], dtype=torch.int32)
    assert not state_indices.is_contiguous()
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=8,
        num_actual_tokens=8,
        spec_state_indices_tensor=block_table,
        spec_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        num_accepted_tokens=accepted_counts,
    )
    forwarded_indices = None
    forwarded_counts = None
    forwarded_is_weight_packed = None

    def causal_conv1d_update_cpu(**kwargs):
        nonlocal forwarded_counts, forwarded_indices, forwarded_is_weight_packed
        forwarded_indices = kwargs["conv_state_indices"]
        forwarded_counts = kwargs["num_accepted_tokens"]
        forwarded_is_weight_packed = kwargs["is_weight_packed"]
        return kwargs["x"]

    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: has_amx)
    monkeypatch.setattr(gdn_attention, "is_arm_bf16", lambda: has_arm_bf16)
    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(
        gdn_attention.ops, "causal_conv1d_update_cpu", causal_conv1d_update_cpu
    )
    monkeypatch.setattr(
        gdn_attention.ops,
        "fused_sigmoid_gating_delta_rule_update_spec_cpu",
        lambda **kwargs: kwargs["q"],
    )

    layer = types.SimpleNamespace(
        activation="silu",
        conv1d=types.SimpleNamespace(weight=torch.empty(1, CONV_KERNEL), bias=None),
        A_log=None,
        dt_bias=None,
        rearrange_mixed_qkv=lambda x: (x.unsqueeze(0),) * 3,
    )
    gdn_attention._spec_forward(
        layer=layer,
        attn_metadata_i=metadata,
        mixed_qkv_spec=torch.zeros(8, 1, dtype=torch.bfloat16),
        b_spec=torch.empty(0),
        a_spec=torch.empty(0),
        conv_buf=torch.empty(0),
        ssm_state=torch.empty(0),
        width=CONV_KERNEL,
        state_len=CONV_KERNEL + 2,
    )

    expected = (
        (forwarded_indices, torch.tensor([0, 4], dtype=torch.int32)),
        (forwarded_counts, torch.tensor([1, 4], dtype=torch.int32)),
    )
    for actual, reference in expected:
        assert actual is not None
        assert actual.is_contiguous()
        assert actual.dtype == torch.int32
        assert forwarded_is_weight_packed is True
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("use_native", [False, True])
@torch.inference_mode()
def test_spec_forward_conv_tracks_accepted_tokens(
    use_native: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec-decode steps with uneven draft counts, including a row without
    drafts whose previous step accepted more tokens than it now carries
    (MRV2 keeps such rows as spec rows), must convolve over exactly the
    accepted token history."""
    if use_native and not (
        torch.cpu._is_amx_tile_supported() or gdn_attention.is_arm_bf16()
    ):
        pytest.skip("native causal conv1d requires AMX or Arm BF16 support")
    if not use_native:
        monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: False)
        monkeypatch.setattr(gdn_attention, "is_arm_bf16", lambda: False)
    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(
        gdn_attention.ops,
        "fused_sigmoid_gating_delta_rule_update_spec_cpu",
        lambda **kwargs: kwargs["q"],
    )

    num_spec = 3
    state_len = CONV_KERNEL - 1 + num_spec
    _, weight, bias = _conv_inputs(0)
    layer = types.SimpleNamespace(
        activation="silu",
        conv1d=types.SimpleNamespace(
            weight=_maybe_pack_conv_weight(weight, use_native),
            bias=bias,
            _cpu_unpacked_conv_weight=weight,
        ),
        A_log=None,
        dt_bias=None,
        rearrange_mixed_qkv=lambda x: (x.unsqueeze(0),) * 3,
    )
    slots = [1, 2]
    conv_buf = _sd_conv_states(len(slots) + 1, state_len)
    history = []
    for slot in slots:
        prefix = torch.randn(CONV_KERNEL - 1, CONV_DIM).to(torch.bfloat16)
        conv_buf[slot, :, : CONV_KERNEL - 1] = prefix.T
        history.append(list(prefix))

    # (query lens, accepted counts of the previous step's tokens)
    steps = [
        ([4, 4], [1, 1]),
        ([4, 1], [3, 2]),
        ([2, 4], [4, 1]),
        ([4, 4], [2, 3]),
    ]
    prev_x: list[torch.Tensor] = []
    for step, (q_lens, accepted) in enumerate(steps):
        xs = [torch.randn(q, CONV_DIM).to(torch.bfloat16) for q in q_lens]
        if step > 0:
            for hist, x, n in zip(history, prev_x, accepted):
                hist.extend(x[:n])
        prev_x = xs

        cu = torch.tensor([0, *q_lens]).cumsum(0).to(torch.int32)
        metadata = GDNAttentionMetadata(
            num_prefills=0,
            num_prefill_tokens=0,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=len(slots),
            num_spec_decode_tokens=sum(q_lens),
            num_actual_tokens=sum(q_lens),
            spec_state_indices_tensor=torch.tensor(
                [[slot] + [0] * num_spec for slot in slots], dtype=torch.int32
            ),
            spec_query_start_loc=cu,
            num_accepted_tokens=torch.tensor(accepted, dtype=torch.int32),
        )
        out = gdn_attention._spec_forward(
            layer=layer,
            attn_metadata_i=metadata,
            mixed_qkv_spec=torch.cat(xs),
            b_spec=torch.empty(0),
            a_spec=torch.empty(0),
            conv_buf=conv_buf,
            ssm_state=torch.empty(0),
            width=CONV_KERNEL,
            state_len=state_len,
        )

        for i, (hist, x) in enumerate(zip(history, xs)):
            conv_in = torch.cat([torch.stack(hist[-(CONV_KERNEL - 1) :]), x])
            ref = F.silu(
                F.conv1d(
                    conv_in.T.float().unsqueeze(0),
                    weight.float().unsqueeze(1),
                    bias.float(),
                    groups=CONV_DIM,
                )[0]
            ).T
            torch.testing.assert_close(
                out[cu[i] : cu[i + 1]].float(), ref, atol=2e-2, rtol=2e-2
            )


@torch.inference_mode()
def test_spec_forward_zero_acceptance_preserves_conv_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fully rejected step computes over history without moving the buffer."""
    dim = 96
    num_spec = 4
    state_len = num_spec + CONV_KERNEL - 2
    torch.manual_seed(0)

    stored = torch.randn(1, dim, state_len)
    x_seq = torch.randn(num_spec, dim)
    weight = torch.randn(dim, 1, CONV_KERNEL)
    bias = torch.randn(dim)
    captured = {}

    def grab_rearrange(conv_out):
        captured["conv_out"] = conv_out.clone()
        return tuple(conv_out.unsqueeze(0).chunk(3, dim=-1)[i] for i in range(3))

    layer = types.SimpleNamespace(
        activation="silu",
        conv1d=types.SimpleNamespace(weight=weight, bias=bias),
        A_log=None,
        dt_bias=None,
        rearrange_mixed_qkv=grab_rearrange,
    )
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=num_spec,
        num_actual_tokens=num_spec,
        spec_state_indices_tensor=torch.zeros(1, num_spec, dtype=torch.int32),
        spec_query_start_loc=torch.tensor([0, num_spec], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([0], dtype=torch.int32),
    )

    conv_buf = stored.clone()
    monkeypatch.setattr(
        gdn_attention.ops,
        "fused_sigmoid_gating_delta_rule_update_spec_cpu",
        lambda **kwargs: kwargs["q"],
    )
    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: False)
    monkeypatch.setattr(gdn_attention, "is_arm_bf16", lambda: False)
    gdn_attention._spec_forward(
        layer=layer,
        attn_metadata_i=metadata,
        mixed_qkv_spec=x_seq.clone(),
        b_spec=torch.randn(num_spec, dim),
        a_spec=torch.randn(num_spec, dim),
        conv_buf=conv_buf,
        ssm_state=torch.zeros(1, 2, 2, 2),
        width=CONV_KERNEL,
        state_len=state_len,
    )

    torch.testing.assert_close(conv_buf, stored, atol=0, rtol=0)
    ref_in = torch.cat(
        [stored[0, :, : CONV_KERNEL - 1], x_seq.transpose(0, 1)], dim=-1
    ).unsqueeze(0)
    ref = F.silu(F.conv1d(ref_in, weight, bias, groups=dim))[0].transpose(0, 1)
    torch.testing.assert_close(captured["conv_out"], ref, atol=1e-4, rtol=1e-4)


def test_spec_forward_zero_acceptance_never_reaches_native_conv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch with a fully rejected sequence avoids the native conv kernel."""
    dim = 96
    num_spec = 4
    state_len = num_spec + CONV_KERNEL - 2
    torch.manual_seed(0)

    calls = []

    def spy_causal_conv1d_update_cpu(**kwargs):
        calls.append(kwargs)
        return kwargs["x"]

    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: True)
    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(
        gdn_attention.ops, "causal_conv1d_update_cpu", spy_causal_conv1d_update_cpu
    )
    monkeypatch.setattr(
        gdn_attention.ops,
        "fused_sigmoid_gating_delta_rule_update_spec_cpu",
        lambda **kwargs: kwargs["q"],
    )

    layer = types.SimpleNamespace(
        activation="silu",
        conv1d=types.SimpleNamespace(
            weight=torch.randn(dim, 1, CONV_KERNEL), bias=None
        ),
        A_log=None,
        dt_bias=None,
        rearrange_mixed_qkv=lambda x: tuple(
            x.unsqueeze(0).chunk(3, dim=-1)[i] for i in range(3)
        ),
    )
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=2,
        num_spec_decode_tokens=2 * num_spec,
        num_actual_tokens=2 * num_spec,
        spec_state_indices_tensor=torch.zeros(2, num_spec, dtype=torch.int32),
        spec_query_start_loc=torch.tensor(
            [0, num_spec, 2 * num_spec], dtype=torch.int32
        ),
        num_accepted_tokens=torch.tensor([0, 2], dtype=torch.int32),
    )
    gdn_attention._spec_forward(
        layer=layer,
        attn_metadata_i=metadata,
        mixed_qkv_spec=torch.randn(2 * num_spec, dim),
        b_spec=torch.randn(2 * num_spec, dim),
        a_spec=torch.randn(2 * num_spec, dim),
        conv_buf=torch.randn(2, dim, state_len),
        ssm_state=torch.zeros(2, 2, 2, 2),
        width=CONV_KERNEL,
        state_len=state_len,
    )

    assert calls == []


@torch.inference_mode()
def test_spec_forward_excess_acceptance_uses_valid_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acceptance beyond the stored history uses the latest valid window."""
    dim = 96
    num_spec = 3
    state_len = num_spec + CONV_KERNEL - 2
    torch.manual_seed(0)

    stored = torch.randn(1, dim, state_len)
    x_seq = torch.randn(num_spec, dim)
    weight = torch.randn(dim, 1, CONV_KERNEL)
    bias = torch.randn(dim)
    captured = {}

    def grab_rearrange(conv_out):
        captured["conv_out"] = conv_out.clone()
        return tuple(conv_out.unsqueeze(0).chunk(3, dim=-1)[i] for i in range(3))

    layer = types.SimpleNamespace(
        activation="silu",
        conv1d=types.SimpleNamespace(weight=weight, bias=bias),
        A_log=None,
        dt_bias=None,
        rearrange_mixed_qkv=grab_rearrange,
    )
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=num_spec,
        num_actual_tokens=num_spec,
        spec_state_indices_tensor=torch.zeros(1, num_spec, dtype=torch.int32),
        spec_query_start_loc=torch.tensor([0, num_spec], dtype=torch.int32),
        num_accepted_tokens=torch.tensor([num_spec + 2], dtype=torch.int32),
    )

    conv_buf = stored.clone()
    monkeypatch.setattr(
        gdn_attention.ops,
        "fused_sigmoid_gating_delta_rule_update_spec_cpu",
        lambda **kwargs: kwargs["q"],
    )

    def _native_forbidden(**kwargs):
        raise AssertionError("out-of-contract num_accepted reached native conv")

    monkeypatch.setattr(torch.cpu, "_is_amx_tile_supported", lambda: True)
    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(
        gdn_attention.ops, "causal_conv1d_update_cpu", _native_forbidden
    )
    gdn_attention._spec_forward(
        layer=layer,
        attn_metadata_i=metadata,
        mixed_qkv_spec=x_seq.clone(),
        b_spec=torch.randn(num_spec, dim),
        a_spec=torch.randn(num_spec, dim),
        conv_buf=conv_buf,
        ssm_state=torch.zeros(1, 2, 2, 2),
        width=CONV_KERNEL,
        state_len=state_len,
    )

    prior = stored[0, :, num_spec - 1 : num_spec + CONV_KERNEL - 2]
    conv_in = torch.cat([prior, x_seq.transpose(0, 1)], dim=-1).unsqueeze(0)
    expected_buf = stored.clone()
    expected_buf[0, :, : num_spec + CONV_KERNEL - 2] = conv_in[0, :, 1:]
    torch.testing.assert_close(conv_buf, expected_buf, atol=0, rtol=0)
    ref = F.silu(F.conv1d(conv_in, weight, bias, groups=dim))[0].transpose(0, 1)
    torch.testing.assert_close(captured["conv_out"], ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("total_tokens, split", TWO_CALL_SPLITS)
@torch.inference_mode()
def test_causal_conv1d_torch_two_call_split(total_tokens: int, split: int) -> None:
    """Non-AMX conv-state handoff: a two-call split (the second seeded via
    `has_initial_state=True` from the conv_states the first wrote back) must
    match the single-call result.
    """
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu as causal_conv1d_torch,
    )

    x, weight, bias = _conv_inputs(total_tokens)
    state_len = CONV_KERNEL - 1
    # [num_slots, conv_dim, state_len]; slot 0 used here.
    conv_states_full = torch.zeros(1, CONV_DIM, state_len, dtype=x.dtype)
    conv_states_split = torch.zeros(1, CONV_DIM, state_len, dtype=x.dtype)

    # x is [conv_dim, T] for causal_conv1d_torch.
    xt = x.transpose(0, 1).contiguous()

    out_full = causal_conv1d_torch(
        x=xt,
        weight=weight,
        bias=bias,
        conv_states=conv_states_full,
        query_start_loc=torch.tensor([0, total_tokens], dtype=torch.int32),
        cache_indices=torch.tensor([0], dtype=torch.int32),
        has_initial_state=torch.tensor([False]),
        activation="silu",
    )

    out1 = causal_conv1d_torch(
        x=xt[:, :split],
        weight=weight,
        bias=bias,
        conv_states=conv_states_split,
        query_start_loc=torch.tensor([0, split], dtype=torch.int32),
        cache_indices=torch.tensor([0], dtype=torch.int32),
        has_initial_state=torch.tensor([False]),
        activation="silu",
    )
    out2 = causal_conv1d_torch(
        x=xt[:, split:],
        weight=weight,
        bias=bias,
        conv_states=conv_states_split,
        query_start_loc=torch.tensor([0, total_tokens - split], dtype=torch.int32),
        cache_indices=torch.tensor([0], dtype=torch.int32),
        has_initial_state=torch.tensor([True]),
        activation="silu",
    )
    out_split = torch.cat([out1, out2], dim=1)

    torch.testing.assert_close(out_split, out_full, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (torch.cpu._is_amx_tile_supported() or gdn_attention.is_arm_bf16()),
    reason="native causal conv1d requires AMX or Arm BF16 support",
)
@torch.inference_mode()
def test_causal_conv1d_update_cpu_accepts_wide_state() -> None:
    state_len = CONV_KERNEL - 1
    wide_state_len = state_len + 5
    batch_size = 3
    is_weight_packed = True
    x, weight, bias = _conv_inputs(batch_size)
    conv_state_indices = torch.tensor([2, 0, 1], dtype=torch.int32)

    narrow_state = _sd_conv_states(batch_size, state_len)
    narrow_state.copy_(
        tensor_cache(narrow_state.numel(), torch.bfloat16).view_as(narrow_state)
    )
    wide_state = _sd_conv_states(batch_size, wide_state_len)
    wide_state[:, :, :state_len].copy_(narrow_state)
    wide_state[:, :, state_len:].fill_(7)
    wide_tail = wide_state[:, :, state_len:].clone()

    conv_weight = _maybe_pack_conv_weight(weight, is_weight_packed)
    out_narrow = ops.causal_conv1d_update_cpu(
        x=x,
        conv_states=narrow_state,
        weight=conv_weight,
        bias=bias,
        silu_activation=True,
        conv_state_indices=conv_state_indices,
        is_weight_packed=is_weight_packed,
    )
    out_wide = ops.causal_conv1d_update_cpu(
        x=x,
        conv_states=wide_state,
        weight=conv_weight,
        bias=bias,
        silu_activation=True,
        conv_state_indices=conv_state_indices,
        is_weight_packed=is_weight_packed,
    )

    torch.testing.assert_close(out_wide, out_narrow, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        wide_state[:, :, :state_len], narrow_state, atol=0, rtol=0
    )
    torch.testing.assert_close(wide_state[:, :, state_len:], wide_tail, atol=0, rtol=0)


def _ref_causal_conv1d_update_cpu_multi(
    x: torch.Tensor,
    conv_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    silu_activation: bool,
    conv_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
) -> torch.Tensor:
    batch_size, seq_len, dim = x.shape
    state_len = conv_states.size(2)
    conv_out = torch.empty_like(x)
    conv_weight = weight.unsqueeze(1)

    for i in range(batch_size):
        slot = int(conv_state_indices[i].item())
        offset = int(num_accepted_tokens[i].item()) - 1
        state = conv_states[slot]
        x_seq = x[i].transpose(0, 1).to(state.dtype)
        prior = state[:, offset : offset + CONV_KERNEL - 1]
        conv_in = torch.cat([prior, x_seq], dim=-1).unsqueeze(0)
        out = F.conv1d(conv_in, conv_weight, bias, groups=dim)[0]
        if silu_activation:
            out = F.silu(out)
        conv_out[i] = out.transpose(0, 1).to(conv_out.dtype)
        keep = state[:, offset + 1 : offset + 1 + (state_len - seq_len)]
        state.copy_(torch.cat([keep, x_seq], dim=-1))

    return conv_out


@pytest.mark.skipif(
    not (torch.cpu._is_amx_tile_supported() or gdn_attention.is_arm_bf16()),
    reason="native causal conv1d requires AMX or Arm BF16 support",
)
@pytest.mark.parametrize(
    (
        "batch_size, "
        "seq_len, "
        "accepted_counts, "
        "has_bias, "
        "silu_activation, "
        "is_weight_packed"
    ),
    [
        (1, 1, [1], False, False, False),
        (1, 1, [1], True, True, True),
        (4, 4, [1, 2, 3, 4], False, True, False),
        (4, 4, [4, 3, 2, 1], True, False, True),
        (4, 16, [1, 5, 10, 16], False, False, True),
        (4, 16, [16, 10, 5, 1], True, True, False),
    ],
)
@torch.inference_mode()
def test_causal_conv1d_update_cpu_multi_token_matches_python(
    batch_size: int,
    seq_len: int,
    accepted_counts: list[int],
    has_bias: bool,
    silu_activation: bool,
    is_weight_packed: bool,
) -> None:
    dim = 96
    state_len = seq_len + 2
    x = tensor_cache(batch_size * seq_len * dim, torch.bfloat16).view(
        batch_size, seq_len, dim
    )
    weight = tensor_cache(dim * CONV_KERNEL, torch.bfloat16).view(dim, CONV_KERNEL)
    bias = tensor_cache(dim, torch.bfloat16) if has_bias else None
    conv_state_indices = torch.arange(batch_size - 1, -1, -1, dtype=torch.int32)
    num_accepted_tokens = torch.tensor(accepted_counts, dtype=torch.int32)

    conv_states_ref = _sd_conv_states(batch_size, state_len, dim)
    conv_states_ref.copy_(
        tensor_cache(conv_states_ref.numel(), torch.bfloat16).view_as(conv_states_ref)
    )
    conv_states = conv_states_ref.clone()

    conv_weight = _maybe_pack_conv_weight(weight, is_weight_packed)
    out = ops.causal_conv1d_update_cpu(
        x=x,
        conv_states=conv_states,
        weight=conv_weight,
        bias=bias,
        silu_activation=silu_activation,
        conv_state_indices=conv_state_indices,
        is_weight_packed=is_weight_packed,
        num_accepted_tokens=num_accepted_tokens,
    )
    ref_out = _ref_causal_conv1d_update_cpu_multi(
        x=x,
        conv_states=conv_states_ref,
        weight=weight,
        bias=bias,
        silu_activation=silu_activation,
        conv_state_indices=conv_state_indices,
        num_accepted_tokens=num_accepted_tokens,
    )

    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(conv_states, conv_states_ref, atol=0, rtol=0)


@pytest.mark.skipif(
    not (torch.cpu._is_amx_tile_supported() or gdn_attention.is_arm_bf16()),
    reason="native causal conv1d requires AMX or Arm BF16 support",
)
@pytest.mark.parametrize("num_accepted", [0, 17])
@torch.inference_mode()
def test_causal_conv1d_update_cpu_rejects_invalid_accepted_count(
    num_accepted: int,
) -> None:
    batch_size = 1
    seq_len = 16
    dim = 96
    state_len = seq_len + 2
    x = torch.zeros(batch_size, seq_len, dim, dtype=torch.bfloat16)
    weight = torch.zeros(dim, CONV_KERNEL, dtype=torch.bfloat16)
    conv_states = _sd_conv_states(batch_size, state_len, dim)

    with pytest.raises(RuntimeError, match="num_accepted_tokens must be in.*seqlen"):
        ops.causal_conv1d_update_cpu(
            x=x,
            conv_states=conv_states,
            weight=weight,
            bias=None,
            silu_activation=True,
            conv_state_indices=torch.tensor([0], dtype=torch.int32),
            is_weight_packed=False,
            num_accepted_tokens=torch.tensor([num_accepted], dtype=torch.int32),
        )


@pytest.mark.skipif(
    not (torch.cpu._is_avx512_bf16_supported() or gdn_attention.is_arm_bf16()),
    reason="causal_conv1d_fwd_cpu requires AVX-512BF16"
    " (Intel Xeon or AMD EPYC) or Arm BF16 support",
)
@pytest.mark.parametrize("total_tokens, split", TWO_CALL_SPLITS)
@torch.inference_mode()
def test_causal_conv1d_fwd_cpu_two_call_split(total_tokens: int, split: int) -> None:
    """C++ prefill conv op must honor `has_initial_state` so a two-call split
    matches the single-call result.

    Regression test for `causal_conv1d_fwd_varlen_kernel_impl` (`conv.cpp`)
    ignoring the carried conv state on continued chunks. Runs on aarch64 cpus with
    bf16 support or any AVX-512BF16 CPU since conv.cpp uses VDPBF16PS, not AMX tiles.
    """
    state_len = CONV_KERNEL - 1
    x, weight, bias = _conv_inputs(total_tokens)

    def native(x_seg, conv_states, has_init):
        seq = x_seg.shape[0]
        return ops.causal_conv1d_fwd_cpu(
            x=x_seg.transpose(0, 1),  # [dim, seq]; stride(-2)==1 (view of [seq,dim])
            weight=weight,
            bias=bias,
            conv_states=conv_states,
            query_start_loc=torch.tensor([0, seq], dtype=torch.int32),
            cache_indices=torch.tensor([0], dtype=torch.int32),
            has_initial_state=torch.tensor([has_init]),
            silu_activation=True,
            is_weight_packed=False,
        ).contiguous()

    # conv_state layout passed by the AMX branch: [num_slots, dim, state_len].
    cs_full = torch.zeros(1, CONV_DIM, state_len, dtype=x.dtype)
    out_full = native(x, cs_full, False)

    cs_split = torch.zeros(1, CONV_DIM, state_len, dtype=x.dtype)
    out1 = native(x[:split], cs_split, False)
    out2 = native(x[split:], cs_split, True)
    out_split = torch.cat([out1, out2], dim=1)

    torch.testing.assert_close(out_split, out_full, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (torch.cpu._is_amx_tile_supported() or gdn_attention.is_arm_bf16()),
    reason="native causal conv1d requires AMX or Arm BF16 support",
)
@torch.inference_mode()
def test_causal_conv1d_fwd_cpu_accepts_wide_state() -> None:
    state_len = CONV_KERNEL - 1
    wide_state_len = state_len + 5
    is_weight_packed = True
    seq_lens = [CHUNK_SIZE - 1, CHUNK_SIZE + 5]
    total_tokens = sum(seq_lens)
    x, weight, bias = _conv_inputs(total_tokens)
    query_start_loc = torch.tensor([0, seq_lens[0], total_tokens], dtype=torch.int32)
    cache_indices = torch.tensor([2, 0], dtype=torch.int32)
    has_initial_state = torch.tensor([True, False])

    narrow_state = _sd_conv_states(3, state_len)
    narrow_state.copy_(
        tensor_cache(narrow_state.numel(), torch.bfloat16).view_as(narrow_state)
    )
    wide_state = _sd_conv_states(3, wide_state_len)
    wide_state[:, :, :state_len].copy_(narrow_state)
    wide_state[:, :, state_len:].fill_(7)
    wide_tail = wide_state[:, :, state_len:].clone()

    conv_weight = _maybe_pack_conv_weight(weight, is_weight_packed)
    out_narrow = ops.causal_conv1d_fwd_cpu(
        x=x.transpose(0, 1),
        weight=conv_weight,
        bias=bias,
        conv_states=narrow_state,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        silu_activation=True,
        is_weight_packed=is_weight_packed,
    )
    out_wide = ops.causal_conv1d_fwd_cpu(
        x=x.transpose(0, 1),
        weight=conv_weight,
        bias=bias,
        conv_states=wide_state,
        query_start_loc=query_start_loc,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        silu_activation=True,
        is_weight_packed=is_weight_packed,
    )

    torch.testing.assert_close(out_wide, out_narrow, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        wide_state[:, :, :state_len], narrow_state, atol=0, rtol=0
    )
    torch.testing.assert_close(wide_state[:, :, state_len:], wide_tail, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# C++ conv (conv.cpp) uses AArch64BF16 or VDPBF16PS, not AMX tiles, so it can
# run on any AVX-512BF16 CPU; weight is packed on this same predicate at load time.
# ---------------------------------------------------------------------------

_HAS_AVX512_BF16 = torch.cpu._is_avx512_bf16_supported()

_STATE_LEN = CONV_KERNEL - 1

CONV_EQUIV_SEQ_LENS = [
    [1],
    [7],
    [64],
    [65],
    [1, 2, 3],
    [63, 64, 65],
    [128, 129],
]


def _conv_fp32_oracle(x, weight, bias, seq_lens, activation="silu"):
    """High-precision conv reference: everything in float32, no bf16 rounding.
    x: [total_tokens, dim] (no initial state). Returns [total_tokens, dim]."""
    xf = x.float()
    wf = weight.float().unsqueeze(1)
    bf = bias.float()
    out = torch.empty_like(xf)
    start = 0
    for n in seq_lens:
        seg = xf[start : start + n].transpose(0, 1).unsqueeze(0)  # [1, dim, n]
        conv_in = F.pad(seg, (_STATE_LEN, 0))
        seg_out = F.conv1d(conv_in, wf, bf, padding=0, groups=CONV_DIM)[..., -n:]
        if activation in ("silu", "swish"):
            seg_out = F.silu(seg_out)
        out[start : start + n] = seg_out.squeeze(0).transpose(0, 1)
        start += n
    return out


def _run_prefill_torch(x, weight, bias, seq_lens):
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu as causal_conv1d_torch,
    )

    num_seqs = len(seq_lens)
    conv_states = torch.zeros(num_seqs, CONV_DIM, _STATE_LEN, dtype=x.dtype)
    qsl = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    out = causal_conv1d_torch(
        x=x.transpose(0, 1).contiguous(),
        weight=weight,
        bias=bias,
        conv_states=conv_states,
        query_start_loc=qsl,
        cache_indices=torch.arange(num_seqs, dtype=torch.int32),
        has_initial_state=torch.zeros(num_seqs, dtype=torch.bool),
        activation="silu",
    )
    return out.transpose(0, 1).contiguous(), conv_states


def _run_prefill_cpp(x, weight, bias, seq_lens, is_weight_packed=False):
    num_seqs = len(seq_lens)
    packed_w = ops.causal_conv1d_weight_pack(weight) if is_weight_packed else weight
    if is_weight_packed:
        # C++-branch layout: kv-cache "SD" [slots, state_len, dim] transposed to
        # [slots, dim, state_len] (a non-contiguous view).
        conv_state = torch.zeros(
            num_seqs, _STATE_LEN, CONV_DIM, dtype=x.dtype
        ).transpose(1, 2)
    else:
        conv_state = torch.zeros(num_seqs, CONV_DIM, _STATE_LEN, dtype=x.dtype)
    qsl = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    out = ops.causal_conv1d_fwd_cpu(
        x=x.transpose(0, 1),
        weight=packed_w,
        bias=bias,
        conv_states=conv_state,
        query_start_loc=qsl,
        cache_indices=torch.arange(num_seqs, dtype=torch.int32),
        has_initial_state=torch.zeros(num_seqs, dtype=torch.bool),
        silu_activation=True,
        is_weight_packed=is_weight_packed,
    )
    return out.transpose(0, 1).contiguous(), conv_state


def _python_native_fwd(**kwargs):
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_fn_cpu,
    )

    return causal_conv1d_fn_cpu(
        x=kwargs["x"],
        weight=kwargs["weight"],
        bias=kwargs["bias"],
        conv_states=kwargs["conv_states"],
        query_start_loc=kwargs["query_start_loc"],
        cache_indices=kwargs["cache_indices"],
        has_initial_state=kwargs["has_initial_state"],
        activation=kwargs["silu_activation"],
    )


@torch.inference_mode()
def test_causal_conv1d_fwd_cpu_ds_adapter_varlen_mixed_initial_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dim = 8
    seq_lens = [2, 3]
    state_len = _STATE_LEN
    state_indices = torch.tensor([2, 0], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32)
    has_initial_state = torch.tensor([False, True])
    x_tokens, weight, bias = _conv_inputs(sum(seq_lens))
    x_tokens = x_tokens[:, :dim]
    weight = weight[:dim]
    bias = bias[:dim]
    x = x_tokens.transpose(0, 1).contiguous()
    logical_state = (
        torch.arange(3 * dim * state_len, dtype=torch.float32)
        .view(3, dim, state_len)
        .to(torch.bfloat16)
    )
    state_sd = _conv_states(3, state_len, dim, "SD")
    state_ds = _conv_states(3, state_len, dim, "DS")
    state_sd.copy_(logical_state)
    state_ds.copy_(logical_state)
    recorded = []

    def record_fwd(**kwargs):
        recorded.append(
            (
                kwargs["conv_states"].shape,
                kwargs["conv_states"].stride(),
                kwargs["cache_indices"].clone(),
            )
        )
        return _python_native_fwd(**kwargs)

    monkeypatch.setattr(gdn_attention.ops, "causal_conv1d_fwd_cpu", record_fwd)
    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: False)
    out_sd = gdn_attention._causal_conv1d_fwd_cpu(
        x=x,
        weight=weight,
        bias=bias,
        conv_states=state_sd,
        query_start_loc=query_start_loc,
        cache_indices=state_indices,
        has_initial_state=has_initial_state,
        silu_activation=True,
        is_weight_packed=False,
    )
    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: True)
    out_ds = gdn_attention._causal_conv1d_fwd_cpu(
        x=x,
        weight=weight,
        bias=bias,
        conv_states=state_ds,
        query_start_loc=query_start_loc,
        cache_indices=state_indices,
        has_initial_state=has_initial_state,
        silu_activation=True,
        is_weight_packed=False,
    )

    torch.testing.assert_close(out_ds, out_sd)
    torch.testing.assert_close(state_ds, state_sd)
    assert recorded[0][2].equal(state_indices)
    assert recorded[1][0] == (2, dim, state_len)
    assert recorded[1][1] == (dim * state_len, 1, dim)
    assert recorded[1][2].equal(torch.arange(2, dtype=torch.int32))


@torch.inference_mode()
def test_causal_conv1d_update_cpu_ds_adapter_wide_multi_token_copyback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dim = 8
    seq_len = 4
    state_len = seq_len + 5
    state = _conv_states(4, state_len, dim, "DS")
    state.copy_(
        torch.arange(state.numel(), dtype=torch.float32).view_as(state).to(state.dtype)
    )
    original_state = state.clone()
    state_indices = torch.tensor([3, 1, 0], dtype=torch.int32)
    num_accepted_tokens = torch.tensor([1, 4, 2], dtype=torch.int32)
    mutated_scratch = torch.arange(
        state_indices.numel() * dim * state_len, dtype=torch.float32
    ).view(state_indices.numel(), dim, state_len)
    mutated_scratch = (mutated_scratch + 200).to(state.dtype)
    recorded = {}

    def mutate_update(**kwargs):
        recorded.update(kwargs)
        kwargs["conv_states"].copy_(mutated_scratch)
        return torch.zeros_like(kwargs["x"])

    monkeypatch.setattr(gdn_attention, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(gdn_attention.ops, "causal_conv1d_update_cpu", mutate_update)
    gdn_attention._causal_conv1d_update_cpu(
        x=torch.zeros(state_indices.numel(), seq_len, dim, dtype=state.dtype),
        conv_states=state,
        weight=torch.zeros(dim, CONV_KERNEL, dtype=state.dtype),
        bias=None,
        silu_activation=False,
        conv_state_indices=state_indices,
        is_weight_packed=False,
        num_accepted_tokens=num_accepted_tokens,
    )

    expected_state = original_state.clone()
    expected_state.index_copy_(0, state_indices.to(torch.long), mutated_scratch)
    torch.testing.assert_close(state, expected_state)
    torch.testing.assert_close(
        state.index_select(0, state_indices)[:, :, _STATE_LEN:],
        mutated_scratch[:, :, _STATE_LEN:],
    )
    torch.testing.assert_close(
        recorded["conv_state_indices"],
        torch.arange(state_indices.numel(), dtype=torch.int32),
    )
    torch.testing.assert_close(recorded["num_accepted_tokens"], num_accepted_tokens)


@pytest.mark.skipif(
    not (_HAS_AVX512_BF16 or gdn_attention.is_arm_bf16()),
    reason="C++ causal_conv1d requires AVX-512BF16 or Arm BF16 support",
)
@pytest.mark.parametrize("seq_lens", CONV_EQUIV_SEQ_LENS)
@torch.inference_mode()
def test_conv_cpp_matches_torch(seq_lens):
    """C++ causal_conv1d_fwd_cpu matches the torch fallback within bf16 tol."""
    x, weight, bias = _conv_inputs(sum(seq_lens))
    out_torch, state_torch = _run_prefill_torch(x, weight, bias, seq_lens)
    out_cpp, state_cpp = _run_prefill_cpp(x, weight, bias, seq_lens)
    torch.testing.assert_close(out_cpp, out_torch, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(state_cpp, state_torch, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (_HAS_AVX512_BF16 or gdn_attention.is_arm_bf16()),
    reason="C++ causal_conv1d requires AVX-512BF16 or Arm BF16 support",
)
@pytest.mark.parametrize("seq_lens", CONV_EQUIV_SEQ_LENS)
@torch.inference_mode()
def test_conv_cpp_no_worse_than_torch_vs_fp32(seq_lens):
    """Swapping torch -> C++ conv must not increase error vs an fp32 oracle."""
    x, weight, bias = _conv_inputs(sum(seq_lens))
    oracle = _conv_fp32_oracle(x, weight, bias, seq_lens)
    out_torch, _ = _run_prefill_torch(x, weight, bias, seq_lens)
    out_cpp, _ = _run_prefill_cpp(x, weight, bias, seq_lens)
    err_torch = (out_torch.float() - oracle).abs().mean().item()
    err_cpp = (out_cpp.float() - oracle).abs().mean().item()
    assert err_cpp <= err_torch + 1e-3, (
        f"C++ conv less accurate than torch: "
        f"err_cpp={err_cpp:.2e} err_torch={err_torch:.2e}"
    )


@pytest.mark.skipif(
    not (_HAS_AVX512_BF16 or gdn_attention.is_arm_bf16()),
    reason="C++ causal_conv1d requires AVX-512BF16 or Arm BF16 support",
)
@pytest.mark.parametrize("seq_lens", CONV_EQUIV_SEQ_LENS)
@torch.inference_mode()
def test_conv_cpp_weight_packed_matches_torch(seq_lens):
    """The exact runtime prefill sequence (packed weight + SD-layout
    conv_state view + is_weight_packed=True) must match the torch fallback. Validates
    the native packing + layout handoff."""
    x, weight, bias = _conv_inputs(sum(seq_lens))
    out_torch, _ = _run_prefill_torch(x, weight, bias, seq_lens)
    out_weight_packed, _ = _run_prefill_cpp(
        x, weight, bias, seq_lens, is_weight_packed=True
    )
    torch.testing.assert_close(out_weight_packed, out_torch, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(
    not (_HAS_AVX512_BF16 or gdn_attention.is_arm_bf16()),
    reason="C++ causal_conv1d requires AVX-512BF16 or Arm BF16 support",
)
@pytest.mark.parametrize("batch", DECODE_BATCH_SIZES)
@pytest.mark.parametrize(
    ("dim", "has_bias", "silu_activation", "is_weight_packed"),
    [
        (32, False, False, False),
        (32, True, True, True),
        (96, False, True, True),
        (96, True, False, False),
        (8192, False, True, False),
        (8192, True, True, True),
    ],
)
@torch.inference_mode()
def test_conv_update_cpp_matches_torch(
    batch, dim, has_bias, silu_activation, is_weight_packed
):
    """Decode preserves indexed, padded state across successive signed inputs."""
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_update_torch,
    )

    torch.manual_seed(0)
    weight = torch.randn(dim, CONV_KERNEL, dtype=torch.bfloat16)
    bias = torch.randn(dim, dtype=torch.bfloat16) if has_bias else None
    conv_weight = _maybe_pack_conv_weight(weight, is_weight_packed)
    indices = torch.arange(batch, 0, -1, dtype=torch.int32)
    storage_ref = torch.randn(batch + 2, _STATE_LEN + 2, dim, dtype=torch.bfloat16)
    storage_cpp = storage_ref.clone()
    cs_cpp = storage_cpp[:, :_STATE_LEN].transpose(1, 2)

    for _ in range(3):
        x = torch.randn(batch, dim, dtype=torch.bfloat16)
        cs_torch = storage_ref[indices, :_STATE_LEN].transpose(1, 2).contiguous()
        out_torch = causal_conv1d_update_torch(
            x=x.unsqueeze(-1),
            conv_state=cs_torch,
            weight=weight,
            bias=bias,
            activation="silu" if silu_activation else None,
        ).squeeze(-1)
        storage_ref[indices, :_STATE_LEN] = cs_torch.transpose(1, 2)
        out_cpp = ops.causal_conv1d_update_cpu(
            x=x,
            conv_states=cs_cpp,
            weight=conv_weight,
            bias=bias,
            silu_activation=silu_activation,
            conv_state_indices=indices,
            is_weight_packed=is_weight_packed,
        )
        torch.testing.assert_close(out_cpp, out_torch, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(storage_cpp, storage_ref, atol=0, rtol=0)


@pytest.mark.skipif(
    not (_HAS_AVX512_BF16 or gdn_attention.is_arm_bf16()),
    reason="C++ causal_conv1d requires AVX-512BF16 or Arm BF16 support",
)
@torch.inference_mode()
def test_conv_weight_pack_roundtrip_unpacked_matches():
    """`causal_conv1d_weight_pack` repacks the (dim, width) weight, so the C++ conv op
    with packed weight + is_weight_packed=True must equal unpacked weight
    + is_weight_packed=False. Guards the spec-decode contract: the runtime packs
    `layer.conv1d.weight` in place and stashes the original as
    `_cpu_unpacked_conv_weight` for the torch spec-decode path, so both must produce
    identical math.
    """
    seq_lens = [7, 64, 65]
    x, weight, bias = _conv_inputs(sum(seq_lens))
    out_unpacked, state_unpacked = _run_prefill_cpp(
        x, weight, bias, seq_lens, is_weight_packed=False
    )
    out_packed, state_packed = _run_prefill_cpp(
        x, weight, bias, seq_lens, is_weight_packed=True
    )
    torch.testing.assert_close(out_packed, out_unpacked, atol=0, rtol=0)
    torch.testing.assert_close(state_packed, state_unpacked, atol=0, rtol=0)


@pytest.mark.skipif(
    not (_HAS_AVX512_BF16 or gdn_attention.is_arm_bf16()),
    reason="C++ causal_conv1d requires AVX-512BF16 or AArch64 BF16",
)
@torch.inference_mode()
def test_spec_decode_unpacked_conv_weight_stash():
    """Spec-decode correctness: AVX-512BF16 and AArch64 BF16 CPUs pack `conv1d.weight`
    in place at load time and stash the original `(dim, width)` tensor as
    `_cpu_unpacked_conv_weight`; the spec-decode path must use that stash since
    reading the packed weight directly produces garbage. Verifies the recovered
    weight equals the original and that torch F.conv1d agrees with the C++ conv
    fed the packed weight.
    """
    from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm

    torch.manual_seed(0)
    # conv1d weight is stored [dim, 1, width]; bias [dim].
    orig_2d = torch.rand(CONV_DIM, CONV_KERNEL, dtype=torch.bfloat16)
    bias = torch.rand(CONV_DIM, dtype=torch.bfloat16)

    conv = torch.nn.Module()
    conv.weight = torch.nn.Parameter(
        orig_2d.view(CONV_DIM, 1, CONV_KERNEL).clone(), requires_grad=False
    )

    # Load-time dispatch: packs weight in place + stashes the unpacked copy.
    dispatch_cpu_unquantized_gemm(conv, remove_weight=False)

    # 1. The stash must exist and equal the original (dim, width) weight.
    assert hasattr(conv, "_cpu_unpacked_conv_weight"), (
        "dispatch_cpu_unquantized_gemm did not stash _cpu_unpacked_conv_weight "
        "on an AArch64-BF16 or AVX-512BF16 CPU"
    )
    stash = conv._cpu_unpacked_conv_weight
    torch.testing.assert_close(stash, orig_2d, atol=0, rtol=0)

    # 2. Mirror _unpacked_conv_weight()'s lookup: stash wins over conv.weight.
    recovered = getattr(conv, "_cpu_unpacked_conv_weight", None)
    assert recovered is not None
    # conv.weight is now packed; using it directly (the bug) would differ.
    packed_weight = conv.weight  # [dim, 1, width], packed contents

    # 3. Spec-path torch conv with the recovered unpacked weight must match the
    #    nonspec C++ conv with the packed weight (is_weight_packed=True).
    seq_lens = [7, 65]
    total = sum(seq_lens)
    x = tensor_cache(total * CONV_DIM, torch.bfloat16).view(total, CONV_DIM)

    out_torch, _ = _run_prefill_torch(x, recovered, bias, seq_lens)

    num_seqs = len(seq_lens)
    cs = torch.zeros(num_seqs, _STATE_LEN, CONV_DIM, dtype=x.dtype).transpose(1, 2)
    qsl = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32
    )
    out_cpp = (
        ops.causal_conv1d_fwd_cpu(
            x=x.transpose(0, 1),
            weight=packed_weight.view(CONV_DIM, CONV_KERNEL),
            bias=bias,
            conv_states=cs,
            query_start_loc=qsl,
            cache_indices=torch.arange(num_seqs, dtype=torch.int32),
            has_initial_state=torch.zeros(num_seqs, dtype=torch.bool),
            silu_activation=True,
            is_weight_packed=True,
        )
        .transpose(0, 1)
        .contiguous()
    )

    torch.testing.assert_close(out_cpp, out_torch, atol=1e-2, rtol=1e-2)
