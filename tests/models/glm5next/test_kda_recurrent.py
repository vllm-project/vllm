# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash KDA recurrent (decode) kernel.

The decode path hands the kernel column slices of the merged `q|k|v` conv
output and of the fused `qkvbfg_a` projection (beta), so q/k/v/beta are
token-strided rather than contiguous. Both backends must match a pure-PyTorch
recurrence, read these slices in place and reject unsupported layouts.
"""

import pytest
import torch

from vllm.platforms import current_platform

if current_platform.is_rocm():
    from vllm.models.glm5next.amd.ops.third_party.kda import fused_recurrent_kda
else:
    from vllm.models.glm5next.nvidia.ops.third_party.kda import fused_recurrent_kda

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires CUDA or ROCm"
)

H, D = 16, 128
LOWER_BOUND = -5.0


def naive_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    g_bias: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 reference for one sequence: `[T, H, D]` inputs, `[H, D, D]`
    (v-major) state; mirrors the kernel's in-kernel gate, beta sigmoid and
    q/k l2norm.
    """
    q, k, v, raw_g, raw_beta = (x.float() for x in (q, k, v, raw_g, raw_beta))
    q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6) * D**-0.5
    k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    gate = LOWER_BOUND * torch.sigmoid(a_log.exp()[:, None] * (raw_g + g_bias))
    beta = torch.sigmoid(raw_beta)
    s = state.clone()
    out = torch.empty_like(v)
    for t in range(q.shape[0]):
        s = s * gate[t].exp()[:, None, :]
        u = beta[t][:, None] * (v[t] - torch.einsum("hvk,hk->hv", s, k[t]))
        s = s + u[:, :, None] * k[t][:, None, :]
        out[t] = torch.einsum("hvk,hk->hv", s, q[t])
    return out, s


def make_inputs(num_seqs: int, query_len: int, device: torch.device):
    """Token-strided q/k/v/beta as the decode path produces them: column
    slices of a merged `[T, q|k|v]` conv output and of the fused
    `[T, qkv|beta|f_a|g_a]` projection.
    """
    T, proj = num_seqs * query_len, H * D
    qkv = torch.randn(T, 3 * proj, dtype=torch.bfloat16, device=device)
    projected = torch.randn(
        T, 3 * proj + H + 2 * D, dtype=torch.bfloat16, device=device
    )
    q, k, v = (x.view(1, T, H, D) for x in qkv.split(proj, dim=-1))
    beta = projected[:, 3 * proj : 3 * proj + H].unsqueeze(0)
    # (A size-1 token dim gets an arbitrary stride from `view`.)
    assert T == 1 or (q.stride(1) == 3 * proj and beta.stride(1) == projected.stride(0))
    inputs = dict(
        q=q,
        k=k,
        v=v,
        g=torch.randn(1, T, H, D, dtype=torch.bfloat16, device=device),
        beta=beta,
        a_log=0.5 * torch.randn(H, dtype=torch.float32, device=device),
        g_bias=0.1 * torch.randn(H * D, dtype=torch.float32, device=device),
        cu_seqlens=torch.arange(0, T + 1, query_len, dtype=torch.int32, device=device),
    )
    # Slot 0 is NULL_BLOCK_ID; sequences own random distinct slots (one per
    # token in the spec-decode layout).
    slots = torch.randperm(T, device=device).to(torch.int32) + 1
    if query_len == 1:
        inputs["ssm_state_indices"] = slots
    else:
        inputs["ssm_state_indices"] = slots.view(num_seqs, query_len)
        inputs["num_accepted_tokens"] = torch.randint(
            1, query_len + 1, (num_seqs,), dtype=torch.int32, device=device
        )
    state = torch.randn(T + 1, H, D, D, dtype=torch.float32, device=device)
    return inputs, state


def run_kernel(inputs: dict, state: torch.Tensor) -> torch.Tensor:
    out, _ = fused_recurrent_kda(
        **inputs,
        initial_state=state,
        use_qk_l2norm_in_kernel=True,
        sigmoid_beta=True,
        compute_gate=True,
        lower_bound=LOWER_BOUND,
    )
    return out


@pytest.mark.parametrize(
    ("num_seqs", "query_len"), [(1, 1), (7, 1), (3, 3)], ids=["1x1", "7x1", "3x3"]
)
@torch.inference_mode()
def test_fused_recurrent_kda_matches_reference(num_seqs: int, query_len: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    inputs, state = make_inputs(num_seqs, query_len, device)
    expected_state = state.clone()
    out = run_kernel(inputs, state)

    indices = inputs["ssm_state_indices"].view(num_seqs, query_len)
    accepted = inputs.get("num_accepted_tokens")
    expected = torch.empty_like(out[0], dtype=torch.float32)
    for n in range(num_seqs):
        first = indices[n, 0 if accepted is None else accepted[n] - 1]
        s = expected_state[first]
        for t in range(query_len):
            tok = slice(n * query_len + t, n * query_len + t + 1)
            expected[tok], s = naive_recurrent_kda(
                inputs["q"][0, tok],
                inputs["k"][0, tok],
                inputs["v"][0, tok],
                inputs["g"][0, tok],
                inputs["beta"][0, tok],
                inputs["a_log"],
                inputs["g_bias"].view(H, D),
                s,
            )
            expected_state[indices[n, t]] = s

    torch.testing.assert_close(out[0].float(), expected, rtol=1e-2, atol=1e-3)
    used = indices.flatten().long()
    torch.testing.assert_close(state[used], expected_state[used], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("num_seqs", "query_len"), [(7, 1), (3, 3)], ids=["7x1", "3x3"]
)
@torch.inference_mode()
def test_fused_recurrent_kda_strided_inputs_bit_identical_to_contiguous(
    num_seqs: int, query_len: int
):
    torch.manual_seed(0)
    device = torch.device("cuda")
    inputs, state = make_inputs(num_seqs, query_len, device)
    for name in ("q", "k", "v", "beta"):
        assert not inputs[name].is_contiguous()
    contiguous = {
        name: x.contiguous() if name in ("q", "k", "v", "beta") else x
        for name, x in inputs.items()
    }
    state_ref = state.clone()
    out_ref = run_kernel(contiguous, state_ref)
    out = run_kernel(inputs, state)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(state, state_ref, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="Both implementations require zero-copy token-strided layouts",
)
@torch.inference_mode()
def test_fused_recurrent_kda_rejects_unaddressable_layouts():
    """Layouts the token-stride addressing cannot express must fail loudly
    rather than read the wrong tokens: a batch slice of a wider buffer
    (`stride(0) != T * stride(1)`), overlapping tokens, and a head-strided
    (transposed) block.
    """
    torch.manual_seed(0)
    device = torch.device("cuda")
    inputs, state = make_inputs(1, 1, device)
    T = 4
    base = torch.randn(4, T, 2 * H * D, dtype=torch.bfloat16, device=device)
    bad_q = {
        "batch slice": base[::2, :, : H * D].view(2, T, H, D),
        "overlapping tokens": base[:1, :, : H * D].as_strided(
            (1, T, H, D), (0, D, D, 1)
        ),
        "head-strided": base[:1, :, : H * D].view(1, T, D, H).transpose(2, 3),
    }
    for q in bad_q.values():
        broken = dict(inputs, q=q, k=q, v=q)
        broken["cu_seqlens"] = None if q.shape[0] > 1 else inputs["cu_seqlens"]
        with pytest.raises(AssertionError, match=r"torch.Size"):
            run_kernel(broken, state)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="The large-grid fix is NVIDIA-only"
)
@pytest.mark.parametrize("num_seqs,num_heads", [(1024, 64), (2048, 48)])
def test_fused_recurrent_kda_more_than_65535_programs(num_seqs: int, num_heads: int):
    """Regression test for the launch grid.

    GLM-5.3-Flash has 64 KDA value heads; at TP=1 (every DP rank) a decode
    batch of 1024 sequences needs 1024 * 64 = 65536 (sequence, head)
    programs. The kernel used to put that product into gridDim.z, whose CUDA
    limit is 65535, so the launch failed with `Triton Error [CUDA]: invalid
    argument` at CUDA-graph capture and DP deployments could not start. The
    grid now carries the product in gridDim.x. Small head dims keep the test
    cheap; the shape that matters is the number of programs. Every (sequence,
    head) pair is independent, so the full batch must be bitwise identical to
    the same batch run in two halves.
    """
    torch.manual_seed(0)
    dev = torch.device("cuda")
    head_dim = 16
    pool = num_seqs + 8
    q = torch.randn(1, num_seqs, num_heads, head_dim, device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    g = torch.randn_like(q)
    beta = torch.randn(1, num_seqs, num_heads, device=dev, dtype=torch.bfloat16)
    state = torch.randn(
        pool, num_heads, head_dim, head_dim, device=dev, dtype=torch.float32
    )
    cu = torch.arange(0, num_seqs + 1, device=dev, dtype=torch.int32)
    # slot 0 is NULL_BLOCK_ID and is skipped by the kernel: use slots 1..
    idx = (torch.randperm(pool - 1, device=dev)[:num_seqs] + 1).to(torch.int32)
    a_log = torch.randn(num_heads, device=dev, dtype=torch.float32)
    g_bias = torch.randn(num_heads, head_dim, device=dev, dtype=torch.float32)

    def run(sl: slice, cu_: torch.Tensor, st: torch.Tensor, out: torch.Tensor):
        fused_recurrent_kda(
            q=q[:, sl],
            k=k[:, sl],
            v=v[:, sl],
            g=g[:, sl],
            beta=beta[:, sl],
            initial_state=st,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_,
            ssm_state_indices=idx[sl],
            sigmoid_beta=True,
            a_log=a_log,
            g_bias=g_bias,
            compute_gate=True,
            lower_bound=-5.0,
            out=out,
        )

    full_state = state.clone()
    full_out = torch.zeros_like(k)
    run(slice(0, num_seqs), cu, full_state, full_out)

    half = num_seqs // 2
    ref_state = state.clone()
    ref_out = torch.zeros_like(k)
    for s, e in ((0, half), (half, num_seqs)):
        cu_h = torch.arange(0, e - s + 1, device=dev, dtype=torch.int32)
        part = torch.zeros_like(k[:, s:e])
        run(slice(s, e), cu_h, ref_state, part)
        ref_out[:, s:e] = part
    torch.accelerator.synchronize()
    assert torch.equal(full_out, ref_out)
    assert torch.equal(full_state, ref_state)


@pytest.mark.parametrize(
    ("backend", "offset"),
    [
        ("flashkda", 16),
        ("flashkda", 144),
        ("flashkda", 256),
        # FlashInfer CuTe DSL KDA checkpoints on 32-token boundaries.
        ("flashinfer", 32),
        ("flashinfer", 256),
        # The Triton path checkpoints on its 64-token chunk boundaries.
        ("triton", 64),
        ("triton", 256),
        # AITER FlashKDA splits each row at its checkpoint.
        ("aiter_flashkda", 64),
        ("aiter_flashkda", 256),
    ],
)
@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("num_spec", [0, 3])
@torch.inference_mode()
def test_prefill_checkpoint_resumes_suffix(
    monkeypatch, dim_first, num_spec, backend, offset
):
    """Restoring both cached states must reproduce an uninterrupted prefill."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.mamba import kda_checkpoint
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.model_executor.layers.mamba.kda_checkpoint import (
        FlashKDAPrefillCheckpointExporter,
    )
    from vllm.models.glm5next.common import kda
    from vllm.v1.attention.backends.gdn_attn import (
        GDNAttentionMetadata,
        build_flashinfer_kda_checkpoint_plan,
    )
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
    from vllm.v1.worker.workspace import WorkspaceManager

    if backend == "flashkda":
        if (
            kda._resolve_kda_prefill_backend(
                "auto", D, torch.bfloat16, -5, torch.float32
            )
            != backend
        ):
            pytest.skip("requires FlashKDA")
        import vllm._flashkda_C  # noqa: F401
    elif backend == "flashinfer" and not kda._is_flashinfer_kda_prefill_supported(
        D, torch.bfloat16, torch.float32, -5.0
    ):
        pytest.skip("requires FlashInfer KDA prefill")
    elif backend == "aiter_flashkda":
        from vllm._aiter_ops import rocm_aiter_ops

        monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
        if not rocm_aiter_ops.is_kda_flashkda_prefill_available():
            pytest.skip("requires AITER FlashKDA with paged state")

    torch.manual_seed(42)
    device = torch.device("cuda")
    length, heads = 273, 2
    width, state_len = 3 * heads * D, 3 + num_spec
    layer = object.__new__(kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.local_num_heads = heads
    layer.head_dim = D
    layer.conv_size = 4
    layer.local_projection_size = heads * D
    layer.kda_safe_gate = True
    layer.kda_lower_bound = -5.0
    layer.kda_prefill_backend = backend
    layer.kda_decode_backend = "triton"
    layer.kda_prefill_conv = "causal_conv1d"
    layer._conv_state_dim_first = dim_first
    layer.conv1d = SimpleNamespace(
        weight=torch.randn(width, 1, 4, device=device) * 0.1, bias=None
    )
    layer.A_log = torch.randn(1, 1, heads, 1, device=device) * 0.1
    layer.dt_bias = torch.randn(heads * D, device=device) * 0.1
    state_shape = (2, heads, D, D)
    if backend == "flashkda":
        layer._flashkda_buffer_specs = (
            (state_shape, torch.float32),
            (state_shape, torch.float32),
            (
                (torch.ops._flashkda_C.get_workspace_size(2 * length, heads, 2),),
                torch.uint8,
            ),
            ((1, 2 * length, heads, D), torch.bfloat16),
        )
    elif backend == "flashinfer":
        layer._flashinfer_checkpoint_spec = (state_shape, torch.float32)
    else:
        layer._triton_checkpoint_spec = (state_shape, torch.float32)
    layer._checkpoint_exporter = FlashKDAPrefillCheckpointExporter(state_len=3)
    workspace = WorkspaceManager(device)
    monkeypatch.setattr(kda, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(kda_checkpoint, "current_workspace_manager", lambda: workspace)
    conv_shape = (width, state_len) if dim_first else (state_len, width)
    num_slots = 5 + (num_spec + 1 if num_spec else 0)
    conv_storage = torch.zeros(
        num_slots, width * state_len + 8, device=device, dtype=torch.bfloat16
    )
    conv = conv_storage[:, : width * state_len].view(num_slots, *conv_shape)
    recurrent_storage = torch.zeros(
        num_slots, heads * D * D + 8, device=device, dtype=torch.float32
    )
    recurrent = recurrent_storage[:, : heads * D * D].view(num_slots, heads, D, D)
    layer.kv_cache = (conv, recurrent)
    projected = torch.randn(
        2 * length, width + heads, device=device, dtype=torch.bfloat16
    )
    raw_qkv, beta = projected[:, :width], projected[:, width:].unsqueeze(0)
    raw_before = raw_qkv.clone()
    gate = torch.randn(1, 2 * length, heads, D, device=device, dtype=torch.bfloat16)

    def run(qkv, g, b, slots, has_initial, checkpoint=None):
        n = qkv.shape[0] // 2
        cu_cpu = torch.tensor([0, n, 2 * n], dtype=torch.int32)
        nums, batch_ptr, chunk_offsets = compute_causal_conv1d_metadata(
            cu_cpu, device=device
        )
        metadata = GDNAttentionMetadata(
            num_prefills=2,
            num_prefill_tokens=2 * n,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=2 * n,
            has_initial_state=torch.tensor(has_initial, device=device),
            non_spec_query_start_loc=cu_cpu.to(device),
            non_spec_state_indices_tensor=torch.tensor(
                slots, dtype=torch.int32, device=device
            ),
            checkpoint=checkpoint,
            flashinfer_checkpoint_plan=(
                build_flashinfer_kda_checkpoint_plan(checkpoint, device)
                if backend == "flashinfer" and checkpoint is not None
                else None
            ),
            nums_dict=nums,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=chunk_offsets,
        )
        monkeypatch.setattr(
            kda,
            "get_forward_context",
            lambda: SimpleNamespace(attn_metadata={layer.prefix: metadata}),
        )
        spec_tokens = num_spec + 1 if num_spec else 0
        if spec_tokens:
            qkv = torch.cat([qkv[:spec_tokens], qkv])
            g = torch.cat([g[:, :spec_tokens], g], dim=1)
            b = torch.cat([b[:, :spec_tokens], b], dim=1)
            metadata.num_spec_decodes = 1
            metadata.num_spec_decode_tokens = spec_tokens
            metadata.num_actual_tokens += spec_tokens
            metadata.spec_sequence_masks = torch.tensor(
                [True, False, False], device=device
            )
            metadata.spec_query_start_loc = torch.tensor(
                [0, spec_tokens], dtype=torch.int32, device=device
            )
            metadata.spec_state_indices_tensor = torch.arange(
                5, num_slots, dtype=torch.int32, device=device
            ).unsqueeze(0)
            metadata.spec_token_indx = torch.arange(spec_tokens, device=device)
            metadata.non_spec_token_indx = torch.arange(
                spec_tokens, qkv.shape[0], device=device
            )
            metadata.num_accepted_tokens = torch.ones(
                1, dtype=torch.int32, device=device
            )
        out = torch.empty(
            1, qkv.shape[0], heads, D, device=device, dtype=torch.bfloat16
        )
        layer._forward(qkv, g, b, out, g[0])
        return out[:, spec_tokens:]

    checkpoint = MambaPrefillCheckpointMetadata(
        torch.tensor([offset, 0], dtype=torch.int32, device=device),
        torch.tensor([3, 0], dtype=torch.int32, device=device),
        offsets=[offset, 0],
        query_lens=[length, length],
    )
    expected = run(raw_qkv, gate, beta, [1, 2], [False, False], checkpoint)
    expected_state = recurrent[1].clone()
    saved_conv, saved_recurrent = conv[3].clone(), recurrent[3].clone()
    torch.testing.assert_close(raw_qkv, raw_before)
    conv_view = conv if dim_first else conv.transpose(-1, -2)
    torch.testing.assert_close(conv_view[3, :, :3], raw_qkv[offset - 3 : offset].T)
    assert torch.count_nonzero(conv_view[3, :, 3:]) == 0
    assert torch.count_nonzero(conv[0]) == torch.count_nonzero(recurrent[0]) == 0

    run(
        torch.cat([raw_qkv[:offset], raw_qkv[length : length + offset]]),
        torch.cat([gate[:, :offset], gate[:, length : length + offset]], dim=1),
        torch.cat([beta[:, :offset], beta[:, length : length + offset]], dim=1),
        [1, 2],
        [False, False],
    )
    torch.testing.assert_close(saved_recurrent, recurrent[1], atol=0.003, rtol=0.03)

    suffix = slice(offset, length)
    qkv = torch.cat([raw_qkv[suffix], raw_qkv[length + offset :]])
    g = torch.cat([gate[:, suffix], gate[:, length + offset :]], dim=1)
    b = torch.cat([beta[:, suffix], beta[:, length + offset :]], dim=1)
    conv[4].copy_(saved_conv)
    recurrent[4].copy_(saved_recurrent)
    actual = run(qkv, g, b, [3, 4], [True, True])
    torch.testing.assert_close(
        actual[:, : length - offset], expected[:, suffix], atol=0.003, rtol=0.03
    )
    torch.testing.assert_close(recurrent[3], expected_state, atol=0.003, rtol=0.03)


@pytest.mark.parametrize(
    "heads,lengths,has_initial",
    [
        # 32 local heads: the default 64 KDA heads at tensor parallel size 2.
        (32, [37, 100], [True, False]),
        # Tensor parallel size 4, and a 4096-token sequence that starts from a
        # cached state: long enough, with few enough heads, that AITER splits
        # its recurrence into segments on gfx950.
        (16, [37, 4096], [False, True]),
    ],
)
@pytest.mark.parametrize("with_checkpoint", [False, True])
@torch.inference_mode()
def test_aiter_flashkda_prefill_matches_triton(
    monkeypatch, heads, lengths, has_initial, with_checkpoint
):
    """With `flashkda` on ROCm the layer's prefill runs AITER FlashKDA on
    the paged state and output in place, and matches the Triton chunk path
    to bf16 precision (chunk size 32 vs 64), checkpoint included."""
    from types import SimpleNamespace

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.mamba import kda_checkpoint
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )
    from vllm.model_executor.layers.mamba.kda_checkpoint import (
        FlashKDAPrefillCheckpointExporter,
    )
    from vllm.models.glm5next.common import kda
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
    from vllm.v1.worker.workspace import WorkspaceManager

    # VLLM_ROCM_USE_AITER is read at import, and CI does not set it.
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if not rocm_aiter_ops.is_kda_flashkda_prefill_available():
        pytest.skip("requires gfx942/gfx950 and AITER FlashKDA with paged state")

    torch.manual_seed(7)
    device = torch.device("cuda")
    num_tokens, num_slots = sum(lengths), 4
    width, state_len, slot_size = 3 * heads * D, 3, heads * D * D
    layer = object.__new__(kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.local_num_heads = heads
    layer.head_dim = D
    layer.local_projection_size = heads * D
    layer.conv_size = 4
    layer.kda_safe_gate = True
    layer.kda_lower_bound = LOWER_BOUND
    layer.kda_decode_backend = "triton"
    layer.kda_prefill_conv = "causal_conv1d"
    layer._conv_state_dim_first = False
    layer._triton_checkpoint_spec = ((len(lengths), heads, D, D), torch.float32)
    layer._checkpoint_exporter = (
        FlashKDAPrefillCheckpointExporter(state_len=state_len)
        if with_checkpoint
        else None
    )
    workspace = WorkspaceManager(device)
    monkeypatch.setattr(kda, "current_workspace_manager", lambda: workspace)
    monkeypatch.setattr(kda_checkpoint, "current_workspace_manager", lambda: workspace)
    layer.conv1d = SimpleNamespace(
        weight=0.5 * torch.randn(width, 1, 4, device=device), bias=None
    )
    layer.A_log = 0.5 * torch.randn(1, 1, heads, 1, device=device)
    layer.dt_bias = 0.1 * torch.randn(heads * D, device=device)

    # Padded slot strides, as in the hybrid KV cache.
    conv_storage = torch.randn(
        num_slots, width * state_len + 8, device=device, dtype=torch.bfloat16
    )
    recurrent_storage = 0.5 * torch.randn(num_slots, slot_size + 8, device=device)
    projected = torch.randn(
        num_tokens, width + heads, device=device, dtype=torch.bfloat16
    )
    raw_qkv, beta = projected[:, :width], projected[:, width:].unsqueeze(0)
    gate = torch.randn(1, num_tokens, heads, D, device=device, dtype=torch.bfloat16)

    cu_cpu = torch.tensor([0, lengths[0], num_tokens], dtype=torch.int32)
    nums, batch_ptr, chunk_offsets = compute_causal_conv1d_metadata(
        cu_cpu, device=device
    )
    checkpoint = None
    if with_checkpoint:
        # Only the second row has a checkpoint, mid-row, into slot 3.
        offsets = [0, 64 * max(1, lengths[1] // 128)]
        checkpoint = MambaPrefillCheckpointMetadata(
            torch.tensor(offsets, dtype=torch.int32, device=device),
            torch.tensor([0, 3], dtype=torch.int32, device=device),
            offsets=offsets,
            query_lens=list(lengths),
        )
    metadata = GDNAttentionMetadata(
        num_prefills=len(lengths),
        num_prefill_tokens=num_tokens,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=num_tokens,
        has_initial_state=torch.tensor(has_initial, device=device),
        non_spec_query_start_loc=cu_cpu.to(device),
        non_spec_state_indices_tensor=torch.tensor(
            [1, 2], dtype=torch.int32, device=device
        ),
        checkpoint=checkpoint,
        nums_dict=nums,
        batch_ptr=batch_ptr,
        token_chunk_offset_ptr=chunk_offsets,
    )
    monkeypatch.setattr(
        kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={layer.prefix: metadata}),
    )

    prefill_calls = []
    kda_flashkda_prefill = rocm_aiter_ops.kda_flashkda_prefill

    def spy(**kwargs):
        prefill_calls.append(kwargs)
        return kda_flashkda_prefill(**kwargs)

    monkeypatch.setattr(rocm_aiter_ops, "kda_flashkda_prefill", staticmethod(spy))

    def run(backend: str):
        conv_pool, recurrent_pool = conv_storage.clone(), recurrent_storage.clone()
        conv = conv_pool[:, : width * state_len].view(num_slots, state_len, width)
        recurrent = recurrent_pool[:, :slot_size].view(num_slots, heads, D, D)
        layer.kv_cache = (conv, recurrent)
        layer.kda_prefill_backend = backend
        out = torch.full(
            (1, num_tokens, heads, D), float("nan"), device=device, dtype=torch.bfloat16
        )
        layer._forward(raw_qkv, gate, beta, out, gate[0])
        return out, recurrent, conv

    triton_out, triton_recurrent, triton_conv = run("triton")
    assert not prefill_calls
    out, recurrent, conv = run("aiter_flashkda")
    assert len(prefill_calls) == (2 if with_checkpoint else 1)

    torch.testing.assert_close(out, triton_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(recurrent, triton_recurrent, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(conv, triton_conv, rtol=0, atol=0)
    written = slice(1, 4 if with_checkpoint else 3)
    for actual, expected in (
        (out, triton_out),
        (recurrent[written], triton_recurrent[written]),
    ):
        actual, expected = actual.float(), expected.float()
        error = (actual - expected).norm() / expected.norm()
        assert error < 2e-2, f"relative L2 error {error:.2e}"


@torch.inference_mode()
def test_aiter_flashkda_long_prefill_keeps_slow_channels(monkeypatch):
    """Over the chunks of a long prefill the recurrent state stays with the
    Triton chunk path when half the channels barely decay. There AITER's
    segmented scan drifts on gfx942, and did on gfx950 before v0.1.34."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.glm5next.common import kda

    # VLLM_ROCM_USE_AITER is read at import, and CI does not set it.
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if not rocm_aiter_ops.is_kda_flashkda_prefill_available():
        pytest.skip("requires gfx942/gfx950 and AITER FlashKDA with paged state")
    # setenv first, so that the test's end restores what the prefill sets.
    monkeypatch.setenv("CHUNK_DELTA_ATTN_FLASH_KDA_SEG", "")
    monkeypatch.delenv("CHUNK_DELTA_ATTN_FLASH_KDA_SEG")

    torch.manual_seed(0)
    device, heads, length, calls = torch.device("cuda"), 8, 4096, 4
    slow = torch.rand(heads, D, device=device) < 0.5
    # lower_bound * sigmoid(x) decays by 0.99999 per token at x = -13.1 and by
    # 0.999999 at x = -15.4. Weak keys leave these channels to the decay.
    noise = torch.rand(heads, D, device=device)
    dt_bias = torch.where(slow, -13.1 - 2.3 * noise, -6.0 + 7.0 * noise).flatten()
    key_scale = torch.where(slow, 0.03, 1.0).to(torch.bfloat16)
    a_log = torch.zeros(heads, device=device)
    cu_seqlens = torch.tensor([0, length], dtype=torch.int32, device=device)
    state = torch.randn(1, heads, D, D, device=device)
    triton_state = state.clone()
    for _ in range(calls):
        q, k, v, g = torch.randn(
            4, 1, length, heads, D, device=device, dtype=torch.bfloat16
        )
        k, g = k * key_scale, g * 0.3
        beta = torch.randn(1, length, heads, device=device, dtype=torch.bfloat16)
        _, triton_state = kda.chunk_kda_with_fused_gate(
            q=q,
            k=k,
            v=v.clone(),  # the Triton path writes into v
            raw_g=g,
            beta=kda._cast_sigmoid(beta.squeeze(0)).unsqueeze(0),
            A_log=a_log,
            g_bias=dt_bias,
            initial_state=triton_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
            safe_gate=True,
            lower_bound=LOWER_BOUND,
        )
        rocm_aiter_ops.kda_flashkda_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=a_log,
            dt_bias=dt_bias,
            lower_bound=LOWER_BOUND,
            cu_seqlens=cu_seqlens,
            state_cache=state,
            state_indices=torch.zeros(1, dtype=torch.int32, device=device),
            has_initial_state=torch.ones(1, dtype=torch.bool, device=device),
            out=torch.empty_like(v),
            query_lens_cpu=[length],
        )
    error = (state - triton_state).norm() / triton_state.norm()
    assert error < 1e-2, f"recurrent state off by {error:.2e}"
