# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import (
    fused_recurrent_gated_delta_rule,
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.third_party.flash_linear_attention.ops.kda import fused_recurrent_kda_fwd
from vllm.utils.torch_utils import set_random_seed

DEVICE = current_platform.device_type


def glm5next_fused_recurrent_gated_delta_rule():
    """Return the GLM-5-next gated delta-rule copy that this platform uses."""
    if current_platform.is_rocm():
        from vllm.models.glm5next.amd.ops.third_party.kda.fused_recurrent import (
            fused_recurrent_gated_delta_rule,
        )
    else:
        from vllm.models.glm5next.nvidia.ops.third_party.kda.fused_recurrent import (
            fused_recurrent_gated_delta_rule,
        )
    return fused_recurrent_gated_delta_rule


@pytest.mark.parametrize("tp_size", [1])
@pytest.mark.parametrize("num_reqs", [1, 2, 4])
@pytest.mark.parametrize("num_k_heads", [16])
@pytest.mark.parametrize("num_v_heads", [32])
@pytest.mark.parametrize(
    "head_k_dim,head_v_dim,beta_scale", [(128, 128, 1.0), (96, 192, 2.0)]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_sigmoid_gating_delta_rule_update_non_spec(
    tp_size: int,
    num_reqs: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    beta_scale: float,
    dtype: torch.dtype,
) -> None:
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    mixed_qkv_dim = (key_dim * 2 + value_dim) // tp_size
    seq_len = 1  # seq_len is 1 for decode
    num_tokens = num_reqs * seq_len
    total_entries = num_tokens * 2

    mixed_qkv = torch.rand(num_tokens, mixed_qkv_dim, dtype=dtype)
    query, key, value = torch.split(
        mixed_qkv,
        [
            key_dim // tp_size,
            key_dim // tp_size,
            value_dim // tp_size,
        ],
        dim=-1,
    )
    query = query.view(1, num_tokens, num_k_heads, head_k_dim)
    key = key.view(1, num_tokens, num_k_heads, head_k_dim)
    value = value.view(1, num_tokens, num_v_heads, head_v_dim)

    A_log = torch.rand(num_v_heads // tp_size, dtype=dtype)
    dt_bias = torch.rand(num_v_heads // tp_size, dtype=dtype)
    a = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    b = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    # Entry 0 is reserved as NULL_BLOCK_ID (CUDA graph padding), so valid
    # state indices start at 1.
    ssm_state = torch.rand(
        total_entries + 1, num_v_heads, head_v_dim, head_k_dim, dtype=dtype
    )
    state_indices = (torch.randperm(total_entries, dtype=torch.int32) + 1)[:num_tokens]
    cu_seqlens = torch.arange(0, num_tokens + 1, dtype=torch.int32)

    beta = b.float().sigmoid() * beta_scale
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    core_attn_out_ref, last_recurrent_state_ref = fused_recurrent_gated_delta_rule(
        q=query,
        k=key,
        v=value,
        g=g.unsqueeze(0),
        beta=beta.unsqueeze(0),
        initial_state=ssm_state.clone(),
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out, last_recurrent_state = fused_sigmoid_gating_delta_rule_update(
        beta_scale=beta_scale,
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=query,
        k=key,
        v=value,
        initial_state=ssm_state,
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(core_attn_out, core_attn_out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        last_recurrent_state, last_recurrent_state_ref, atol=1e-2, rtol=1e-2
    )


@pytest.mark.parametrize("tp_size", [1])
@pytest.mark.parametrize("num_reqs", [1, 2, 4])
@pytest.mark.parametrize("num_k_heads", [16])
@pytest.mark.parametrize("num_v_heads", [32])
@pytest.mark.parametrize(
    "head_k_dim,head_v_dim,beta_scale", [(128, 128, 1.0), (96, 192, 2.0)]
)
@pytest.mark.parametrize("num_speculative_tokens", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_sigmoid_gating_delta_rule_update_spec(
    tp_size: int,
    num_reqs: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    beta_scale: float,
    num_speculative_tokens: int,
    dtype: torch.dtype,
) -> None:
    torch.set_default_device(DEVICE)
    set_random_seed(0)
    key_dim = head_k_dim * num_k_heads
    value_dim = head_v_dim * num_v_heads
    mixed_qkv_dim = (key_dim * 2 + value_dim) // tp_size
    num_tokens = num_reqs * (num_speculative_tokens + 1)
    total_entries = num_tokens * 2

    mixed_qkv = torch.rand(num_tokens, mixed_qkv_dim, dtype=dtype)
    query, key, value = torch.split(
        mixed_qkv,
        [
            key_dim // tp_size,
            key_dim // tp_size,
            value_dim // tp_size,
        ],
        dim=-1,
    )
    query = query.view(1, num_tokens, num_k_heads, head_k_dim)
    key = key.view(1, num_tokens, num_k_heads, head_k_dim)
    value = value.view(1, num_tokens, num_v_heads, head_v_dim)

    A_log = torch.rand(num_v_heads // tp_size, dtype=dtype)
    dt_bias = torch.rand(num_v_heads // tp_size, dtype=dtype)
    a = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    b = torch.rand(num_tokens, num_v_heads, dtype=dtype)
    # Entry 0 is reserved as NULL_BLOCK_ID (CUDA graph padding), so valid
    # state indices start at 1.
    ssm_state = torch.rand(
        total_entries + 1, num_v_heads, head_v_dim, head_k_dim, dtype=dtype
    )
    state_indices = (torch.randperm(total_entries, dtype=torch.int32) + 1)[
        :num_tokens
    ].view(num_reqs, num_speculative_tokens + 1)
    num_accepted_tokens = torch.randint(
        1, num_speculative_tokens + 1, (num_reqs,), dtype=torch.int32
    )
    cu_seqlens = torch.arange(
        0, num_tokens + 1, num_speculative_tokens + 1, dtype=torch.int32
    )

    beta = b.float().sigmoid() * beta_scale
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    core_attn_out_ref, last_recurrent_state_ref = fused_recurrent_gated_delta_rule(
        q=query,
        k=key,
        v=value,
        g=g.unsqueeze(0),
        beta=beta.unsqueeze(0),
        initial_state=ssm_state.clone(),
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
    )

    core_attn_out, last_recurrent_state = fused_sigmoid_gating_delta_rule_update(
        beta_scale=beta_scale,
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=query,
        k=key,
        v=value,
        initial_state=ssm_state,
        inplace_final_state=True,
        ssm_state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
    )

    torch.testing.assert_close(core_attn_out, core_attn_out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        last_recurrent_state, last_recurrent_state_ref, atol=1e-2, rtol=1e-2
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="needs a GPU")
@pytest.mark.parametrize(
    "kernel",
    [
        "recurrent",
        "sigmoid_gating",
        "kda",
        "glm5next_kda",
        "glm5next_recurrent",
    ],
)
@pytest.mark.parametrize("null_slots", [False, True], ids=["valid", "null"])
def test_state_index_table_stride_does_not_change_results(
    kernel: str, null_slots: bool
):
    """Equal index values must select the same states whatever the table's strides.
    The kernels must step through a 2D table with stride_indices_tok (#68416).
    A column-major copy of the table makes that stride differ from one.
    The second sequence accepts its second token.
    So its selected slot is not the first one in its row.
    With null slots, that slot is 0, so the second sequence must return early.
    The first sequence then must not write a state for its 0 at token 1."""
    set_random_seed(0)
    q, k = (torch.randn(1, 6, 1, 64, device=DEVICE).half() for _ in range(2))
    v = torch.randn(1, 6, 2, 64, device=DEVICE).half()
    a, b = (torch.randn(6, 2, device=DEVICE).half() for _ in range(2))
    A_log = torch.log(torch.empty(2, device=DEVICE).uniform_(1, 16))
    dt_bias = torch.randn(2, device=DEVICE)
    cu_seqlens = torch.tensor([0, 3, 6], dtype=torch.int32, device=DEVICE)
    accepted = torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
    table = [[1, 0, 3], [4, 0, 6]] if null_slots else [[1, 2, 3], [4, 5, 6]]
    row_major = torch.tensor(table, dtype=torch.int32, device=DEVICE)
    column_major = row_major.T.contiguous().T
    assert column_major.stride() != row_major.stride()
    initial = 0.5 * torch.randn(8, 2, 64, 64, device=DEVICE)
    gk = F.logsigmoid(torch.randn(1, 6, 2, 64, device=DEVICE))

    results = []
    for indices in (row_major, column_major):
        state = initial.clone()
        if kernel == "glm5next_kda":
            if current_platform.is_rocm():
                from vllm.models.glm5next.amd.ops.third_party.kda import (
                    fused_recurrent_kda as glm5next_kda,
                )
            else:
                from vllm.models.glm5next.nvidia.ops.third_party.kda import (
                    fused_recurrent_kda as glm5next_kda,
                )
            out, _ = glm5next_kda(
                q=q,
                k=k,
                v=v,
                g=gk,
                beta=b.float().sigmoid()[None],
                scale=64**-0.5,
                initial_state=state,
                inplace_final_state=True,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=indices,
                num_accepted_tokens=accepted,
                use_qk_l2norm_in_kernel=True,
            )
        elif kernel == "kda":
            out, _ = fused_recurrent_kda_fwd(
                q=q,
                k=k,
                v=v,
                g=gk,
                beta=b.float().sigmoid()[None],
                scale=64**-0.5,
                initial_state=state,
                inplace_final_state=True,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=indices,
                num_accepted_tokens=accepted,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            common = dict(
                q=q,
                k=k,
                v=v,
                initial_state=state,
                cu_seqlens=cu_seqlens,
                inplace_final_state=True,
                ssm_state_indices=indices,
                num_accepted_tokens=accepted,
                use_qk_l2norm_in_kernel=True,
            )
            if kernel in ("recurrent", "glm5next_recurrent"):
                recurrent = fused_recurrent_gated_delta_rule
                if kernel == "glm5next_recurrent":
                    recurrent = glm5next_fused_recurrent_gated_delta_rule()
                g = (-A_log.exp() * F.softplus(a.float() + dt_bias))[None]
                out, _ = recurrent(g=g, beta=b.float().sigmoid()[None], **common)
            else:
                out, _ = fused_sigmoid_gating_delta_rule_update(
                    A_log=A_log, a=a, b=b, dt_bias=dt_bias, **common
                )
        results.append((out.clone(), state))

    # The second sequence returns early with null slots, so its output is unwritten.
    compared = slice(0, 3) if null_slots else slice(0, 6)
    torch.testing.assert_close(
        results[0][0][..., compared, :, :],
        results[1][0][..., compared, :, :],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    if null_slots:
        # Only slots 1 and 3 are written; the null slot and the skipped rows are not.
        untouched = [0, 2, 4, 5, 6, 7]
        torch.testing.assert_close(
            results[1][1][untouched], initial[untouched], rtol=0, atol=0
        )
        assert not torch.equal(results[1][1][[1, 3]], initial[[1, 3]])
