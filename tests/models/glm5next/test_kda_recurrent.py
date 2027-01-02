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


@pytest.mark.skipif(not current_platform.is_rocm(), reason="Requires ROCm")
# Local heads of GLM-5.3-Flash's 64 at tensor parallel 1, 2, 4 and 8.
@pytest.mark.parametrize("heads", [64, 32, 16, 8])
@pytest.mark.parametrize("dim_first", [False, True])
@torch.inference_mode()
def test_aiter_decode_route_follows_replayed_step(
    dist_init, monkeypatch, dim_first, heads
):
    """AITER's single-launch decode kernel runs on plain decode steps only.

    Breakable PIECEWISE graphs replay `_forward` against each step's metadata,
    so the route is chosen there. Capture on an all-decode batch, then replay a
    mixed step (Triton kernels) and a decode step (one AITER launch); a route
    fixed in `forward` fails one of the two. The reference is a layer built
    without AITER, with the same weights and caches, in the same conv-state
    layout.
    """
    from transformers import Glm5NextTextConfig

    from tests.v1.attention.utils import create_vllm_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config import CUDAGraphMode, set_current_vllm_config
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
    from vllm.utils.torch_utils import set_default_torch_dtype, set_random_seed
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata

    set_random_seed(0)
    device = torch.device("cuda")
    # With hidden_size = heads * D, o_proj can be the identity, so the layer
    # output is the normed core output the tolerances below are set for.
    max_tokens, num_slots = 64, 80
    hidden_size = heads * D
    config = Glm5NextTextConfig(
        hidden_size=hidden_size,
        linear_num_heads=heads,
        linear_head_dim=D,
        linear_lower_bound=LOWER_BOUND,
    )
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16
    )
    layers: dict[str, Glm5NextLinearAttention] = {}
    try:
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(torch.bfloat16),
            torch.device(device),
        ):
            for index, (name, use_aiter) in enumerate(
                (("triton", "0"), ("aiter", "1"))
            ):
                with monkeypatch.context() as env:
                    env.setenv("VLLM_ROCM_USE_AITER", use_aiter)
                    rocm_aiter_ops.refresh_env_variables()
                    if use_aiter == "1" and not (
                        rocm_aiter_ops.is_kda_gluon_decode_available()
                    ):
                        pytest.skip("Needs AITER's Gluon KDA decode kernel (CDNA4+)")
                    layers[name] = Glm5NextLinearAttention(
                        config, vllm_config, prefix=f"model.layers.{index}.linear_attn"
                    )
    finally:
        rocm_aiter_ops.refresh_env_variables()

    triton_layer = layers["triton"]
    for name, param in triton_layer.named_parameters():
        if name.endswith("conv1d.weight"):
            param.normal_(0, 0.5)
        elif name == "A_log":
            param.copy_(torch.log(15 * torch.rand_like(param) + 1))
        elif name == "dt_bias":
            param.normal_(0, 0.1)
        elif name == "o_norm.weight":
            param.normal_(1, 0.1)
        elif name == "o_proj.weight":
            param.copy_(torch.eye(hidden_size))
        else:  # Input projections.
            param.normal_(0, param.shape[1] ** -0.5)
    layers["aiter"].load_state_dict(triton_layer.state_dict())
    # load_state_dict skips the weight loaders and the non-persistent decode
    # conv weight; vLLM's loaders end with this hook.
    # The AITER layer runs f_b and g_b as one batched GEMM, which can round an
    # element one bf16 ulp from the two calls. The reference runs them the same
    # way, so the steps below differ only in the decode kernels.
    triton_layer._batch_gate_b = layers["aiter"]._batch_gate_b
    for layer in layers.values():
        layer.process_weights_after_loading()
    # get_state_shape orients the conv state by the process-wide layout: (dim,
    # state_len) per slot when dim-first (DS), else (state_len, dim) (SD).
    conv_shape, state_shape = triton_layer.get_state_shape()
    if triton_layer._conv_state_dim_first != dim_first:
        conv_shape = conv_shape[::-1]
    for layer in layers.values():
        layer._conv_state_dim_first = dim_first
    saved_caches = (
        (0.5 * torch.randn(num_slots, *conv_shape, device=device)).bfloat16(),
        0.1 * torch.randn(num_slots, *state_shape, device=device),
    )
    for layer in layers.values():
        layer.kv_cache = tuple(cache.clone() for cache in saved_caches)

    def metadata(query_lens: list[int]) -> GDNAttentionMetadata:
        """One request per entry on slots 1, 2, ..., one-token requests first
        (the builder counts them as decodes). The state indices are a strided
        column of the block table, as outside FULL graphs."""
        num_requests, num_decodes = len(query_lens), query_lens.count(1)
        block_table = torch.zeros(num_requests, 8, dtype=torch.int32, device=device)
        block_table[:, 0] = torch.arange(1, num_requests + 1, device=device)
        cu_seqlens = torch.tensor([0, *query_lens]).cumsum(0, dtype=torch.int32)
        nums_dict, batch_ptr, token_chunk_offset_ptr = compute_causal_conv1d_metadata(
            cu_seqlens, device=device
        )
        return GDNAttentionMetadata(
            num_prefills=num_requests - num_decodes,
            num_prefill_tokens=sum(query_lens) - num_decodes,
            num_decodes=num_decodes,
            num_decode_tokens=num_decodes,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=sum(query_lens),
            has_initial_state=torch.arange(num_requests, device=device) < num_decodes,
            non_spec_query_start_loc=cu_seqlens.to(device),
            non_spec_state_indices_tensor=block_table[:, 0],
            nums_dict=nums_dict,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
        )

    def forward_context(step_metadata: GDNAttentionMetadata):
        # GDNAttentionMetadata does not subclass ForwardContext's AttentionMetadata.
        return override_forward_context(
            ForwardContext(
                {},
                {layer.prefix: step_metadata for layer in layers.values()},  # type: ignore[misc]
                {},
                cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE,
            )
        )

    launches: list[int] = []
    launch = rocm_aiter_ops.kda_fused_recurrent_packed_decode

    def record_launch(**kwargs):
        launches.append(kwargs["mixed_qkv"].shape[0])
        return launch(**kwargs)

    monkeypatch.setattr(
        rocm_aiter_ops, "kda_fused_recurrent_packed_decode", record_launch
    )

    stream = torch.cuda.Stream()
    positions = torch.zeros(max_tokens, dtype=torch.int64, device=device)
    graphs = {}
    for name, layer in layers.items():
        static_hidden = torch.zeros(
            max_tokens, hidden_size, dtype=torch.bfloat16, device=device
        )
        torch.accelerator.synchronize()
        with torch.cuda.stream(stream), forward_context(metadata([1] * max_tokens)):
            layer(static_hidden, positions)  # Warm-up, as before every capture.
            with BreakableCUDAGraphCapture() as capture:
                output = layer(static_hidden, positions)
        stream.synchronize()
        assert capture.num_eager_breaks == 1  # ``_forward`` alone.
        graphs[name] = (capture, static_hidden, output)

    def replay(name: str, step_metadata: GDNAttentionMetadata, hidden: torch.Tensor):
        """The outputs, caches and AITER launches of one replay of graph `name`
        from the saved caches."""
        capture, static_hidden, output = graphs[name]
        launches.clear()
        with torch.cuda.stream(stream), forward_context(step_metadata):
            for cache, saved in zip(layers[name].kv_cache, saved_caches):
                cache.copy_(saved)
            static_hidden.copy_(hidden)
            capture.replay()
        stream.synchronize()
        num_tokens = step_metadata.num_actual_tokens
        conv, recurrent = (cache.clone() for cache in layers[name].kv_cache)
        return output[:num_tokens].clone(), conv, recurrent, launches[:]

    # AITER's kernel keeps outputs in fp32 where the Triton kernels round to bf16:
    # 2 bf16 ulp of the largest value. State rtol is Kimi-K3's spec-decode one, as
    # at 32 heads one of the 41.9M state elements reaches 3.8e-3, past its
    # packed-decode 2e-3.
    aiter_rtol = 2 * torch.finfo(torch.bfloat16).eps
    aiter_state_tol = {"atol": 2e-3, "rtol": 3e-2}
    # (query lengths, expected AITER launches (rows each), output rtol, state tol)
    steps: list[tuple[list[int], list[int], float, dict[str, float]]] = [
        ([1, 1, 50], [], 0, {"atol": 0, "rtol": 0}),  # Mixed: Triton, bit for bit.
        ([1, 1, 1], [3], aiter_rtol, aiter_state_tol),  # Decode: one AITER launch.
    ]
    for query_lens, expected_launches, rtol, state_tol in steps:
        step_metadata = metadata(query_lens)
        hidden = torch.randn(max_tokens, hidden_size, device=device).bfloat16()
        torch.accelerator.synchronize()
        triton_out, triton_conv, triton_state, triton_launches = replay(
            "triton", step_metadata, hidden
        )
        aiter_out, aiter_conv, aiter_state, aiter_launches = replay(
            "aiter", step_metadata, hidden
        )

        assert triton_launches == []
        assert aiter_launches == expected_launches, (
            f"{query_lens}: AITER launches (rows each) {aiter_launches}"
        )
        # The requests own slots 1..len(query_lens); every other slot is as saved.
        untouched = torch.ones(num_slots, dtype=torch.bool, device=device)
        untouched[1 : len(query_lens) + 1] = False
        for cache, saved in zip((aiter_conv, aiter_state), saved_caches):
            assert torch.equal(cache[untouched], saved[untouched])
        torch.testing.assert_close(
            aiter_out, triton_out, rtol=rtol, atol=rtol * triton_out.abs().max().item()
        )
        torch.testing.assert_close(aiter_state, triton_state, **state_tol)
        torch.testing.assert_close(aiter_conv, triton_conv, rtol=0, atol=0)


@torch.inference_mode()
def test_batched_gate_gemm_reads_installed_and_refitted_weights(dist_init, monkeypatch):
    """The batched f_b/g_b GEMM reads the weights that the weight cache IPC
    loader installs on a model built on meta, and a refit's weights at the
    address cudagraphs captured."""
    from transformers import Glm5NextTextConfig

    from tests.v1.attention.utils import create_vllm_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import _register_processed_tensors
    from vllm.model_executor.model_loader.weight_utils import (
        default_weight_loader,
        finalize_model_weights,
    )
    from vllm.model_executor.utils import weights_already_processed
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
    from vllm.preload.utils import collect_tensors
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.manual_seed(0)
    device = torch.device("cuda")
    heads, num_tokens = 16, 5
    config = Glm5NextTextConfig(
        hidden_size=heads * D,
        linear_num_heads=heads,
        linear_head_dim=D,
        linear_lower_bound=LOWER_BOUND,
    )
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16
    )
    layers = {}
    try:
        with monkeypatch.context() as env:
            env.setenv("VLLM_ROCM_USE_AITER", "1")
            rocm_aiter_ops.refresh_env_variables()
            if not rocm_aiter_ops.is_tgemm_enabled():
                pytest.skip("requires AITER's GEMM (VLLM_ROCM_USE_AITER=1, gfx950)")
            # The IPC loader builds the model on meta.
            for index, target in enumerate((device, torch.device("meta"))):
                with (
                    set_current_vllm_config(vllm_config),
                    set_default_torch_dtype(torch.bfloat16),
                    torch.device(target),
                ):
                    layers[target.type] = Glm5NextLinearAttention(
                        config, vllm_config, prefix=f"model.layers.{index}.linear_attn"
                    )
    finally:
        rocm_aiter_ops.refresh_env_variables()
    loaded, mapped = layers["cuda"], layers["meta"]

    def load(seed: int) -> None:
        """New weights through the weight loaders, then every module's post-load
        hook, as each load and reload path ends."""
        generator = torch.Generator(device=device).manual_seed(seed)
        for param in loaded.parameters():
            weight = torch.randn(param.shape, device=device, generator=generator)
            default_weight_loader(param, weight * param.shape[-1] ** -0.5)
        finalize_model_weights(loaded)

    hidden = torch.randn(num_tokens, heads * D, device=device).bfloat16()
    positions = torch.zeros(num_tokens, dtype=torch.int64, device=device)

    def gates(layer: Glm5NextLinearAttention) -> tuple[torch.Tensor, torch.Tensor]:
        """The f_b and g_b outputs that `forward` hands to `_forward`."""
        seen: dict[str, torch.Tensor] = {}
        monkeypatch.setattr(layer, "_forward", lambda **kwargs: seen.update(kwargs))
        layer(hidden, positions)
        return seen["g1"], seen["g2"]

    load(seed=1)
    tensors, kinds, aliases = collect_tensors(loaded)
    manifest = {
        "tensors": {name: {"is_param": kind == "param"} for name, kind in kinds.items()}
    }
    _register_processed_tensors(mapped, tensors, manifest, aliases)
    with weights_already_processed():
        finalize_model_weights(mapped)
    for actual, expected in zip(gates(mapped), gates(loaded), strict=True):
        assert torch.equal(actual, expected)

    assert loaded._gate_b_weight is not None
    address, before = loaded._gate_b_weight.data_ptr(), gates(loaded)
    load(seed=2)
    assert loaded._gate_b_weight.data_ptr() == address
    f_a, g_a = loaded.in_proj_qkvbfg_a(hidden)[0][:, -2 * D :].split(D, dim=-1)
    refitted = (loaded.f_b_proj(f_a)[0], loaded.g_b_proj(g_a)[0])
    one_ulp = torch.finfo(torch.bfloat16).eps
    for actual, stale, expected in zip(gates(loaded), before, refitted, strict=True):
        assert not torch.equal(actual, stale)
        # The batched GEMM can round an element one bf16 ulp from the two calls.
        torch.testing.assert_close(
            actual.reshape(num_tokens, -1).float(),
            expected.float(),
            rtol=one_ulp,
            atol=1e-5,
        )


@torch.inference_mode()
def test_batched_gate_gemm_keeps_two_calls_with_lora(dist_init, monkeypatch):
    """LoRA wraps f_b_proj and g_b_proj, so the layer calls both instead of
    batching them into one GEMM that would drop the LoRA delta."""
    from transformers import Glm5NextTextConfig

    from tests.v1.attention.utils import create_vllm_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import LoRAConfig, set_current_vllm_config
    from vllm.model_executor.model_loader.weight_utils import finalize_model_weights
    from vllm.models.glm5next.common.kda import Glm5NextLinearAttention
    from vllm.utils.torch_utils import set_default_torch_dtype

    device = torch.device("cuda")
    heads, num_tokens = 16, 5
    config = Glm5NextTextConfig(
        hidden_size=heads * D,
        linear_num_heads=heads,
        linear_head_dim=D,
        linear_lower_bound=LOWER_BOUND,
    )
    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen3.5-0.8B", dtype=torch.bfloat16
    )
    vllm_config.lora_config = LoRAConfig(max_lora_rank=8)
    try:
        with monkeypatch.context() as env:
            env.setenv("VLLM_ROCM_USE_AITER", "1")
            rocm_aiter_ops.refresh_env_variables()
            if not rocm_aiter_ops.is_tgemm_enabled():
                pytest.skip("requires AITER's GEMM (VLLM_ROCM_USE_AITER=1, gfx950)")
            with (
                set_current_vllm_config(vllm_config),
                set_default_torch_dtype(torch.bfloat16),
                torch.device(device),
            ):
                layer = Glm5NextLinearAttention(
                    config, vllm_config, prefix="model.layers.0.linear_attn"
                )
    finally:
        rocm_aiter_ops.refresh_env_variables()
    finalize_model_weights(layer)

    calls: list[str] = []
    for name in ("f_b_proj", "g_b_proj"):
        proj = getattr(layer, name)
        monkeypatch.setattr(
            proj,
            "forward",
            lambda *args, _forward=proj.forward, _name=name, **kwargs: (
                calls.append(_name),
                _forward(*args, **kwargs),
            )[1],
        )
    monkeypatch.setattr(layer, "_forward", lambda **kwargs: None)
    hidden = torch.randn(num_tokens, heads * D, device=device).bfloat16()
    positions = torch.zeros(num_tokens, dtype=torch.int64, device=device)
    layer(hidden, positions)

    assert layer._gate_b_weight is None
    assert sorted(calls) == ["f_b_proj", "g_b_proj"]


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
    layer._use_aiter_decode = False
    layer._conv_state_dim_first = dim_first
    layer.conv1d = SimpleNamespace(
        weight=torch.randn(width, 1, 4, device=device) * 0.1, bias=None
    )
    layer._aiter_conv1d_exact = False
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
        # its recurrence into segments.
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
    layer._use_aiter_decode = False
    layer._aiter_conv1d_exact = False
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


@pytest.mark.parametrize(
    "conv", ["vllm", "aiter", "fp32 weights", "short step", "no schedule"]
)
@pytest.mark.parametrize("num_decodes", [0, 3])
@torch.inference_mode()
def test_aiter_flashkda_prefill_with_decodes_matches_triton(
    monkeypatch, num_decodes, conv
):
    """With `flashkda` on ROCm the layer's prefill runs AITER FlashKDA on
    the paged state and output in place, and matches the Triton chunk path
    to bf16 precision (chunk size 32 vs 64). Decodes in the same step take
    the recurrent kernel, so FlashKDA sees the prefills only. Both paths run
    with either prefill conv; AITER's takes only conv weights with bf16
    values, in a step of its minimum size or more."""
    from types import SimpleNamespace

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.glm5next.common import kda
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.attention.backends.utils import (
        build_conv1d_chunk_schedule,
        compute_causal_conv1d_metadata,
    )

    # VLLM_ROCM_USE_AITER is read at import, and CI does not set it.
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if not rocm_aiter_ops.is_kda_flashkda_prefill_available():
        pytest.skip("requires gfx950 and AITER FlashKDA with paged state")
    if conv != "vllm" and not rocm_aiter_ops.is_causal_conv1d_prefill_available():
        pytest.skip("requires AITER's HIP prefill conv")

    torch.manual_seed(7)
    device = torch.device("cuda")
    # 32 local heads: the default 64 KDA heads at tensor parallel size 2.
    heads, prefill_lengths = 32, [37, 100]
    lengths = [1] * num_decodes + prefill_lengths
    num_tokens, num_slots = sum(lengths), 4 + num_decodes
    width, state_len, slot_size = 3 * heads * D, 3, heads * D * D
    layer = object.__new__(kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer.0"
    layer.local_num_heads = heads
    layer.head_dim = D
    layer.local_projection_size = heads * D
    layer.kda_safe_gate = True
    layer.kda_lower_bound = LOWER_BOUND
    layer.kda_decode_backend = "triton"
    layer.kda_prefill_conv = "causal_conv1d" if conv == "vllm" else "aiter"
    layer._use_aiter_decode = False
    layer._conv_state_dim_first = False
    layer._triton_checkpoint_spec = None
    layer._checkpoint_exporter = None
    # The fp32 conv parameter holds bf16 values when it comes from a bf16
    # checkpoint.
    conv_weight = 0.5 * torch.randn(width, 1, 4, device=device)
    if conv != "fp32 weights":
        conv_weight = conv_weight.bfloat16().float()
    layer.conv1d = SimpleNamespace(weight=conv_weight, bias=None)
    layer.aiter_conv1d_weight = None
    if conv != "vllm":
        layer.aiter_conv1d_weight = torch.empty(
            width, 4, device=device, dtype=torch.bfloat16
        )
    layer._aiter_conv1d_exact = False
    layer._copy_aiter_conv1d_weight()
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

    cu_cpu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    nums, batch_ptr, chunk_offsets = compute_causal_conv1d_metadata(
        cu_cpu, device=device
    )
    # The metadata builder prebuilds AITER's conv schedule for large steps.
    nums[kda.AITER_CONV1D_BLOCK_M] = build_conv1d_chunk_schedule(
        cu_cpu, kda.AITER_CONV1D_BLOCK_M, device
    )
    if conv == "no schedule":
        # A step the builder gave no schedule (below its minimum size).
        del nums[kda.AITER_CONV1D_BLOCK_M]
    # Decode-first, with the prefill-only views the metadata builder adds.
    slots = torch.tensor(
        [*range(3, 3 + num_decodes), 1, 2], dtype=torch.int32, device=device
    )
    has_initial_state = torch.arange(num_decodes + 2, device=device) <= num_decodes
    metadata = GDNAttentionMetadata(
        num_prefills=len(prefill_lengths),
        num_prefill_tokens=sum(prefill_lengths),
        num_decodes=num_decodes,
        num_decode_tokens=num_decodes,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=num_tokens,
        has_initial_state=has_initial_state,
        non_spec_query_start_loc=cu_cpu.to(device),
        non_spec_query_lens_cpu=cu_cpu.diff().tolist(),
        non_spec_state_indices_tensor=slots,
        prefill_query_start_loc=(cu_cpu[num_decodes:] - num_decodes).to(device),
        prefill_state_indices=slots[num_decodes:],
        prefill_has_initial_state=has_initial_state[num_decodes:],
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
    conv_weight_dtypes = []
    conv_prefill = rocm_aiter_ops.causal_conv1d_prefill_split_qkv

    def conv_spy(*args, **kwargs):
        conv_weight_dtypes.append(args[1].dtype)
        return conv_prefill(*args, **kwargs)

    monkeypatch.setattr(
        rocm_aiter_ops, "causal_conv1d_prefill_split_qkv", staticmethod(conv_spy)
    )
    # The step here is far below the size from which the layer takes AITER's
    # conv, so that size moves to this step's, or to one token more.
    min_tokens = num_tokens + (conv == "short step")
    monkeypatch.setattr(kda, "AITER_CONV1D_MIN_TOKENS", min_tokens)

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
        return out, recurrent

    triton_out, triton_recurrent = run("triton")
    assert not prefill_calls
    out, recurrent = run("aiter_flashkda")
    assert len(prefill_calls) == 1
    assert prefill_calls[0]["q"].shape[1] == sum(prefill_lengths)
    assert prefill_calls[0]["cu_seqlens"].tolist() == [0, 37, 137]
    # The host lengths cover the prefills only, as the wrapper requires.
    assert list(prefill_calls[0]["query_lens_cpu"]) == prefill_lengths
    # Both runs' convs, or none: fp32 weight values, a step below the minimum
    # size and a step without the builder's schedule keep vLLM's kernel.
    expected_convs = [torch.bfloat16] * 2 if conv == "aiter" else []
    assert conv_weight_dtypes == expected_convs

    torch.testing.assert_close(out, triton_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(recurrent, triton_recurrent, rtol=2e-2, atol=2e-2)
    written = slots.tolist()
    for actual, expected in (
        (out, triton_out),
        (recurrent[written], triton_recurrent[written]),
    ):
        actual, expected = actual.float(), expected.float()
        error = (actual - expected).norm() / expected.norm()
        assert error < 2e-2, f"relative L2 error {error:.2e}"


def test_resolve_kda_prefill_conv_aiter(monkeypatch):
    """The `kda_prefill_conv` value `aiter`: `auto` takes it where AITER's HIP
    conv can run, `causal_conv1d` pins vLLM's kernel, and `aiter` raises where
    it cannot run."""
    from types import SimpleNamespace

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.glm5next.common import kda

    bf16, resolve = torch.bfloat16, kda._resolve_kda_prefill_conv
    # Whatever the platform, so that `auto` reaches the AITER branch.
    monkeypatch.setattr(kda, "current_platform", SimpleNamespace(is_cuda=lambda: False))
    monkeypatch.setattr(
        rocm_aiter_ops, "is_causal_conv1d_prefill_available", lambda: True
    )
    assert resolve("aiter", 4, bf16, bf16) == "aiter"
    assert resolve("auto", 4, bf16, bf16) == "aiter"
    assert resolve("causal_conv1d", 4, bf16, bf16) == "causal_conv1d"
    # "auto" falls back, "aiter" raises, for width, activation and state dtypes
    # the kernel does not take.
    for args in (
        (3, bf16, bf16),
        (4, torch.float16, torch.float16),
        (4, bf16, torch.float32),
    ):
        assert resolve("auto", *args) == "causal_conv1d"
        with pytest.raises(ValueError, match="kda_prefill_conv=aiter"):
            resolve("aiter", *args)
    monkeypatch.setattr(
        rocm_aiter_ops, "is_causal_conv1d_prefill_available", lambda: False
    )
    assert resolve("auto", 4, bf16, bf16) == "causal_conv1d"
    with pytest.raises(ValueError, match="kda_prefill_conv=aiter"):
        resolve("aiter", 4, bf16, bf16)


@pytest.mark.parametrize("prefill_len", [700, 5000, 65536])
@pytest.mark.parametrize("dim_first", [False, True])
@torch.inference_mode()
def test_aiter_conv1d_prefill_matches_vllm(monkeypatch, dim_first, prefill_len):
    """AITER's HIP prefill conv, called as the layer calls it, matches
    `causal_conv1d_fn` on the layer's fp32 weights holding bf16 values: the
    conv state exactly and q|k|v to one bf16 ulp, as it truncates to bf16
    where `causal_conv1d_fn` rounds to nearest. Its 32-token tiles follow the
    metadata builder's schedule."""
    from types import SimpleNamespace

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
    from vllm.v1.attention.backends.utils import (
        build_conv1d_chunk_schedule,
        compute_causal_conv1d_metadata,
    )

    # VLLM_ROCM_USE_AITER is read at import, and CI does not set it.
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if not rocm_aiter_ops.is_causal_conv1d_prefill_available():
        pytest.skip("requires gfx950 and AITER's HIP prefill conv")

    torch.manual_seed(3)
    device = torch.device("cuda")
    proj = 16 * D
    width = 3 * proj
    # Decodes lead the batch; the last prefill starts without a state.
    lengths = [1, 1, 1, prefill_len, 37]
    has_initial_state = torch.tensor([True] * 4 + [False], device=device)
    num_tokens, num_lines = sum(lengths), len(lengths) + 3
    # q|k|v is a column block of the wider in_proj output, as in the layer.
    projected = torch.randn(
        num_tokens, width + 272, device=device, dtype=torch.bfloat16
    )
    x = projected[:, :width].transpose(0, 1)
    weight = (0.5 * torch.randn(width, 4, device=device)).bfloat16()
    shape = (num_lines, width, 3) if dim_first else (num_lines, 3, width)
    pool = torch.randn(shape, device=device, dtype=torch.bfloat16)
    state = pool if dim_first else pool.transpose(-1, -2)
    cache_indices = (torch.randperm(num_lines - 1, device=device)[:5] + 1).int()
    cu_cpu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cu = cu_cpu.to(device)

    def metadata():
        nums, batch_ptr, offsets = compute_causal_conv1d_metadata(cu_cpu, device=device)
        nums[32] = build_conv1d_chunk_schedule(cu_cpu, 32, device)
        return SimpleNamespace(
            nums_dict=nums, batch_ptr=batch_ptr, token_chunk_offset_ptr=offsets
        )

    initial = pool.clone()
    expected = causal_conv1d_fn(
        x,
        weight.float(),
        None,
        activation="silu",
        conv_states=state,
        has_initial_state=has_initial_state,
        cache_indices=cache_indices,
        query_start_loc=cu,
        metadata=metadata(),
    ).transpose(0, 1)
    expected_pool = pool.clone()
    pool.copy_(initial)
    step = metadata()
    q, k, v = rocm_aiter_ops.causal_conv1d_prefill_split_qkv(
        x,
        weight,
        None,
        state,
        cu,
        proj,
        proj,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        metadata=step,
    )
    assert all(t.is_contiguous() for t in (q, k, v))
    torch.testing.assert_close(
        torch.cat([q, k, v], dim=-1).float(),
        expected.float(),
        rtol=torch.finfo(torch.bfloat16).eps,
        atol=1e-5,
    )
    assert torch.equal(pool, expected_pool)

    schedule = step.nums_dict[32]
    chunks = [
        (seq, chunk)
        for seq, length in enumerate(lengths)
        for chunk in range(-(-length // 32))
    ]
    assert schedule["tot"] == len(chunks)
    assert chunks == list(
        zip(
            schedule["batch_ptr"].tolist(),
            schedule["token_chunk_offset_ptr"].tolist(),
        )
    )
